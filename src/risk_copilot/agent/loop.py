"""The agent loop: model <-> read-only tools, under budget and guardrails.

    task prompt -> model turn -> tool calls (validated, audited) -> results -> model turn -> ...
                                     |
                         submit_diagnosis / final answer
                                     |
               guardrails: schema, number grounding, evidence verifier
                     | ok                                  | problems
                  accepted              sent back to the model (repair), at most N times,
                                        then the answer is flagged for human review

The loop is identical for every backend (Claude, a local model, the deterministic playbook),
so they are evaluated on exactly the same footing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..config import AgentLimits
from ..guardrails.audit import AuditLog
from ..guardrails.evidence import EvidenceReport, verify_diagnosis
from ..guardrails.numbers import GroundingReport, check_grounding
from ..tools.registry import Toolbox, ToolResult
from .backends import Backend, cost_usd
from .prompts import ASK_SYSTEM, INVESTIGATE_SYSTEM
from .types import Task, ToolMessage, Usage


@dataclass
class AgentRun:
    task: Task
    status: str  # accepted | flagged | no_answer | budget_exceeded | error
    answer: dict | str | None
    steps: int
    n_tool_calls: int
    repairs: int
    usage: Usage
    cost_usd: float | None
    latency_s: float
    grounding: GroundingReport | None = None
    evidence: EvidenceReport | None = None
    rejections: list[str] = field(default_factory=list)
    first_answer_ok: bool | None = None
    error: str = ""
    history: list[ToolResult] = field(default_factory=list, repr=False)
    transcript: list = field(default_factory=list, repr=False)


def _sources(toolbox: Toolbox) -> list[tuple[str, dict]]:
    return [(r.ref, r.content) for r in toolbox.history if r.ok]


def check_diagnosis(
    diag: dict, toolbox: Toolbox, materiality: float, small_int: int
) -> tuple[GroundingReport, EvidenceReport]:
    text = f"{diag.get('narrative', '')}\n{diag.get('recommended_action', '')}"
    grounding = check_grounding(text, _sources(toolbox), small_int)
    evidence = verify_diagnosis(diag, toolbox.history, materiality)
    if diag["root_cause"] == "no_operational_issue" and abs(float(diag.get("pnl_impact_eur", 0))) > 0:
        evidence.problems.append("pnl_impact_eur must be 0 when there is no operational issue")
    return grounding, evidence


def run_task(
    backend: Backend,
    toolbox: Toolbox,
    task: Task,
    limits: AgentLimits | None = None,
    audit: AuditLog | None = None,
    materiality_eur: float = 100_000.0,
) -> AgentRun:
    limits = limits or AgentLimits()
    audit = audit or AuditLog()
    toolbox.audit = audit
    system = INVESTIGATE_SYSTEM if task.kind == "investigate" else ASK_SYSTEM
    tools = toolbox.specs(include_terminal=task.kind == "investigate")
    transcript: list = [{"role": "user", "text": task.prompt}]
    usage = Usage()
    t0 = time.perf_counter()
    repairs = nudges = n_calls = 0
    rejections: list[str] = []
    first_ok: bool | None = None
    answer, status, error = None, "budget_exceeded", ""
    grounding: GroundingReport | None = None
    evidence: EvidenceReport | None = None
    audit.record("task_start", task_kind=task.kind, prompt=task.prompt, backend=backend.name, model=backend.model)
    backend.start(task)

    steps = 0
    for steps in range(1, limits.max_steps + 1):  # noqa: B007
        try:
            turn = backend.step(system, transcript, tools, limits.max_output_tokens)
        except Exception as exc:  # API / network errors end the task, they are logged
            status, error = "error", f"{type(exc).__name__}: {exc}"
            audit.record("backend_error", error=error)
            break
        usage += turn.usage
        audit.record(
            "model_turn",
            step=steps,
            text=turn.text,
            stop_reason=turn.stop_reason,
            tool_calls=[{"id": c.id, "name": c.name, "args": c.args} for c in turn.tool_calls],
            usage=vars(turn.usage),
        )
        transcript.append({"role": "assistant", "turn": turn})

        if not turn.tool_calls:
            if task.kind == "ask":
                grounding = check_grounding(turn.text, _sources(toolbox), limits.small_int_whitelist)
                first_ok = grounding.ok if first_ok is None else first_ok
                audit.record("guardrail", check="number_grounding", ok=grounding.ok, ungrounded=grounding.ungrounded)
                if grounding.ok or repairs >= limits.max_repairs:
                    answer, status = turn.text, "accepted" if grounding.ok else "flagged"
                    break
                repairs += 1
                rejections.append(grounding.message())
                transcript.append({"role": "user", "text": "Your answer was rejected. " + grounding.message()})
                continue
            nudges += 1
            if nudges > 2:
                status = "no_answer"
                break
            transcript.append(
                {
                    "role": "user",
                    "text": "Continue the investigation with the tools, then finish by calling submit_diagnosis.",
                }
            )
            continue

        results: list[ToolMessage] = []
        for call in turn.tool_calls:
            if toolbox.is_terminal(call.name):
                try:
                    diag = toolbox.validate(call.name, call.args)
                except Exception as exc:  # schema errors are repairable
                    msg = f"submission rejected: {exc}"
                    results.append(ToolMessage(call.id, call.name, msg, True))
                    rejections.append(msg)
                    first_ok = False if first_ok is None else first_ok
                    repairs += 1
                    audit.record("submission", ok=False, problems=[str(exc)], answer=call.args)
                    continue
                grounding, evidence = check_diagnosis(diag, toolbox, materiality_eur, limits.small_int_whitelist)
                ok = grounding.ok and evidence.ok
                first_ok = ok if first_ok is None else first_ok
                problems = ([] if grounding.ok else [grounding.message()]) + (
                    [] if evidence.ok else [evidence.message()]
                )
                audit.record(
                    "submission",
                    ok=ok,
                    problems=problems,
                    answer=diag,
                    grounded=grounding.grounded,
                    ungrounded=grounding.ungrounded,
                )
                if ok or repairs >= limits.max_repairs:
                    answer, status = diag, "accepted" if ok else "flagged"
                    results.append(
                        ToolMessage(
                            call.id, call.name, "diagnosis recorded" + ("" if ok else " (flagged for human review)")
                        )
                    )
                else:
                    repairs += 1
                    rejections.append("\n".join(problems))
                    results.append(
                        ToolMessage(
                            call.id,
                            call.name,
                            "Diagnosis rejected.\n"
                            + "\n".join(problems)
                            + "\nFix these points (run the missing tool calls if needed) and resubmit.",
                            True,
                        )
                    )
                continue
            if n_calls >= limits.max_tool_calls:
                results.append(
                    ToolMessage(call.id, call.name, "tool-call budget exhausted: submit your diagnosis now", True)
                )
                continue
            n_calls += 1
            if "__malformed_json__" in call.args:
                res_text, is_err = "invalid JSON in tool arguments; resend a valid JSON object", True
                audit.record("tool_call", tool=call.name, ok=False, error=res_text)
            else:
                r = toolbox.call(call.name, call.args, call.id)
                res_text, is_err = r.text, not r.ok
            results.append(ToolMessage(call.id, call.name, res_text, is_err))
        transcript.append({"role": "tool", "results": results})
        if answer is not None:
            break

    latency = time.perf_counter() - t0
    run = AgentRun(
        task=task,
        status=status,
        answer=answer,
        steps=steps,
        n_tool_calls=n_calls,
        repairs=repairs,
        usage=usage,
        cost_usd=cost_usd(backend.model, usage),
        latency_s=latency,
        grounding=grounding,
        evidence=evidence,
        rejections=rejections,
        first_answer_ok=first_ok,
        error=error,
        history=list(toolbox.history),
        transcript=transcript,
    )
    audit.record(
        "task_end",
        status=status,
        steps=steps,
        tool_calls=n_calls,
        repairs=repairs,
        usage=vars(usage),
        cost_usd=run.cost_usd,
        latency_s=round(latency, 3),
        answer=answer,
    )
    return run
