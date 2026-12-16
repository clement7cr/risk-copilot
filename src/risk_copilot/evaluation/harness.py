"""Evaluation harness: run a backend on labelled cases and score it.

The same cases, tools, loop and guardrails are used for every backend, so the scores are
directly comparable (deterministic playbook vs Claude vs a local model).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..agent.backends import Backend
from ..agent.diagnosis import ROOT_CAUSES, diagnosis_tool
from ..agent.loop import AgentRun, run_task
from ..agent.prompts import investigate_prompt
from ..agent.types import Task
from ..config import AgentLimits, CopilotConfig
from ..guardrails.audit import AuditLog
from ..tools import CALC_TOOL, PnLTools, Toolbox
from ..world import World, load_world
from .cases import Case, build_cases, canonical_target, stratified_subset


def investigation_toolbox(world: World) -> Toolbox:
    return Toolbox(PnLTools(world.view).tools() + [CALC_TOOL, diagnosis_tool(world.view.desks)])


def score_case(case: Case, run: AgentRun) -> dict:
    a = run.answer if isinstance(run.answer, dict) else {}
    pred_cause = a.get("root_cause", "")
    pred_target = canonical_target(a.get("target", ""))
    impact = abs(float(a.get("pnl_impact_eur", 0.0) or 0.0))
    row = {
        **case.as_dict(),
        "status": run.status,
        "pred_cause": pred_cause,
        "pred_target": pred_target,
        "pred_desk": a.get("desk", ""),
        "pred_impact_eur": impact,
        "pred_escalate": bool(a.get("escalate", False)),
        "cause_correct": pred_cause == case.truth_cause,
        "target_correct": (pred_target == case.truth_target) if case.truth_target else None,
        "desk_correct": (a.get("desk") == case.truth_desk) if case.truth_desk else None,
        "escalate_correct": bool(a.get("escalate", False)) == case.truth_escalate,
        "impact_rel_error": (
            abs(impact - case.truth_break_eur) / case.truth_break_eur
            if case.kind == "incident" and case.truth_break_eur > 1_000
            else None
        ),
        "first_answer_ok": run.first_answer_ok,
        "repairs": run.repairs,
        "ungrounded_numbers": len(run.grounding.ungrounded) if run.grounding else None,
        "evidence_problems": len(run.evidence.problems) if run.evidence else None,
        "steps": run.steps,
        "tool_calls": run.n_tool_calls,
        "input_tokens": run.usage.input_tokens + run.usage.cache_read_tokens + run.usage.cache_write_tokens,
        "output_tokens": run.usage.output_tokens,
        "cost_usd": run.cost_usd,
        "latency_s": round(run.latency_s, 3),
        "error": run.error,
    }
    return row


def _rate(s: pd.Series) -> float | None:
    s = s.dropna()
    return None if s.empty else round(float(s.astype(float).mean()), 4)


def summarize_holdout(df: pd.DataFrame) -> dict:
    h, r = df[df.kind == "holdout"], df[df.kind == "holdout_reversal"]
    operational = h.pred_cause.isin(
        [
            "stale_spot",
            "stale_vol_surface",
            "vol_point_spike",
            "curve_pillar_error",
            "missing_trade",
            "quantity_error",
            "other_data_error",
        ]
    )
    return {
        "n_cases": int(len(h) + len(r)),
        "faulty_field_found": _rate(h.target_correct),
        "faulty_field_found_by_type": {k: _rate(g.target_correct) for k, g in h.groupby("incident_type")},
        "classified_other_data_error": _rate(h.cause_correct),
        "called_operational": _rate(operational),
        "closed_as_no_issue": int((h.pred_cause == "no_operational_issue").sum()),
        "reversals_correct": _rate(r.cause_correct & r.target_correct.fillna(False)),
        "escalation_recall": _rate(h[h.truth_escalate].pred_escalate),
        "flagged_or_no_answer": int((~h.status.eq("accepted")).sum() + (~r.status.eq("accepted")).sum()),
    }


def summarize(df: pd.DataFrame) -> dict:
    hold = df[df.kind.str.startswith("holdout")]
    df = df[~df.kind.str.startswith("holdout")]
    inc = df[df.kind == "incident"]
    mat = inc[inc.truth_escalate]
    esc_pred, esc_true = df.pred_escalate.astype(bool), df.truth_escalate.astype(bool)
    tp = int((esc_pred & esc_true).sum())
    out = {
        "n_cases": int(len(df)),
        "cases_by_kind": df.kind.value_counts().to_dict(),
        "status": df.status.value_counts().to_dict(),
        "root_cause_accuracy": {
            "all": _rate(df.cause_correct),
            "incidents_material": _rate(mat.cause_correct),
            "incidents_immaterial": _rate(inc[~inc.truth_escalate].cause_correct),
            "reversals": _rate(df[df.kind == "reversal"].cause_correct),
            "no_issue_days": _rate(df[df.truth_cause == "no_operational_issue"].cause_correct),
        },
        "root_cause_accuracy_by_incident_type": {k: _rate(g.cause_correct) for k, g in inc.groupby("incident_type")},
        "target_accuracy": _rate(df[df.kind.isin(["incident", "reversal"])].target_correct),
        "desk_accuracy": _rate(df[df.kind.isin(["incident", "reversal"])].desk_correct),
        "escalation": {
            "precision": round(tp / esc_pred.sum(), 4) if esc_pred.sum() else None,
            "recall": round(tp / esc_true.sum(), 4) if esc_true.sum() else None,
            "false_escalations": int((esc_pred & ~esc_true).sum()),
            "missed_escalations": int((~esc_pred & esc_true).sum()),
        },
        "impact_median_rel_error_material": (
            round(float(mat.impact_rel_error.dropna().median()), 4) if mat.impact_rel_error.notna().any() else None
        ),
        "guardrails": {
            "accepted_first_answer": _rate(df.first_answer_ok),
            "accepted_after_repairs": _rate(df.status == "accepted"),
            "flagged_for_review": int((df.status == "flagged").sum()),
            "no_answer_or_error": int(df.status.isin(["no_answer", "budget_exceeded", "error"]).sum()),
            "final_answers_with_ungrounded_numbers": int((df.ungrounded_numbers.fillna(0) > 0).sum()),
        },
        "end_to_end_material_incidents": {
            "alarmed_by_detector": _rate(mat.alarm.astype("boolean")),
            "alarmed_and_correctly_diagnosed": _rate(mat.alarm.astype("boolean") & mat.cause_correct),
        },
        "effort": {
            "mean_tool_calls": round(float(df.tool_calls.mean()), 2),
            "mean_steps": round(float(df.steps.mean()), 2),
            "mean_input_tokens": round(float(df.input_tokens.mean())),
            "mean_output_tokens": round(float(df.output_tokens.mean())),
            "total_cost_usd": (round(float(df.cost_usd.dropna().sum()), 4) if df.cost_usd.notna().any() else None),
            "mean_latency_s": round(float(df.latency_s.mean()), 3),
        },
    }
    if len(hold):
        out["holdout_incidents_unknown_to_the_sop"] = summarize_holdout(hold)
    return out


def confusion(df: pd.DataFrame) -> pd.DataFrame:
    labels = ROOT_CAUSES + ["(none)"]
    pred = df.pred_cause.replace("", "(none)")
    return pd.crosstab(
        pd.Categorical(df.truth_cause, labels),
        pd.Categorical(pred, labels),
        dropna=False,
        rownames=["truth"],
        colnames=["predicted"],
    )


def evaluate(
    make_backend: Callable[[], Backend],
    seeds: list[int],
    out_dir: str | Path | None = None,
    max_cases: int | None = None,
    n_routine: int = 5,
    base_config: CopilotConfig | None = None,
    limits: AgentLimits | None = None,
    verbose: bool = True,
    holdout_per_type: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    base = replace(base_config or CopilotConfig(), with_capital=False)
    if holdout_per_type is not None:
        base = replace(base, holdout_per_type=holdout_per_type)
    out = Path(out_dir) if out_dir else None
    audit = AuditLog(out / "audit.jsonl" if out else None)
    cases: list[tuple[World, Case]] = []
    worlds = {}
    for s in seeds:
        worlds[s] = load_world(replace(base, pnl_seed=s), verbose=verbose)
        cases += [(worlds[s], c) for c in build_cases(worlds[s], n_routine=n_routine)]
    if max_cases:
        keep = {(c.seed, c.day) for c in stratified_subset([c for _, c in cases], max_cases)}
        cases = [(w, c) for w, c in cases if (c.seed, c.day) in keep]
    rows = []
    partial = out / "cases_partial.csv" if out else None
    done: set[tuple[int, int]] = set()
    if partial is not None and partial.exists():
        # resume a long run (a local model on a laptop can take hours): cases already scored are kept
        prev = pd.read_csv(partial)
        rows = prev.to_dict("records")
        done = set(zip(prev["seed"].astype(int), prev["day"].astype(int), strict=True))
        if verbose:
            print(f"[eval] resuming: {len(done)} cases already scored in {partial}", flush=True)
    t0 = time.perf_counter()
    for i, (w, case) in enumerate(cases, 1):
        if (case.seed, case.day) in done:
            continue
        backend = make_backend()
        tb = investigation_toolbox(w)
        task = Task(
            "investigate", investigate_prompt(case.day, case.date, case.alarm), day=case.day, meta={"seed": case.seed}
        )
        audit.with_session(f"seed{case.seed}-day{case.day}")
        run = run_task(backend, tb, task, limits=limits, audit=audit, materiality_eur=w.view.materiality_eur)
        rows.append(score_case(case, run))
        if partial is not None:
            partial.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([rows[-1]]).to_csv(partial, mode="a", header=not partial.exists(), index=False)
        if verbose and (i % 25 == 0 or i == len(cases) or partial is not None):
            acc = np.mean([r["cause_correct"] for r in rows])
            print(
                f"[eval] {i}/{len(cases)} cases, root-cause accuracy so far {acc:.1%}, {time.perf_counter() - t0:.0f}s",
                flush=True,
            )
    df = pd.DataFrame(rows)
    summary = {"backend": make_backend().name, "model": make_backend().model, "seeds": seeds, **summarize(df)}
    if out:
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "cases.csv", index=False)
        confusion(df).to_csv(out / "confusion.csv")
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return df, summary
