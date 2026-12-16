"""Command-line interface: `risk-copilot <command>`."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

from .config import AgentLimits, CopilotConfig


def _config(a) -> CopilotConfig:
    return CopilotConfig(
        pnl_seed=a.seed,
        market_data=a.market_data,
        market_start=a.start,
        capital_seed=a.capital_seed,
        cache_dir=a.cache_dir,
    )


def make_backend_factory(a):
    from .agent import AnthropicBackend, OpenAICompatBackend, PlaybookBackend

    if a.backend == "playbook":
        return PlaybookBackend
    if a.backend == "anthropic":
        model = a.model or "claude-sonnet-5-5"
        try:
            AnthropicBackend(model)  # fail fast: missing key or package
        except RuntimeError as exc:
            sys.exit(str(exc))
        return lambda: AnthropicBackend(model)
    if a.backend == "openai":
        if not a.model:
            sys.exit("--model is required with --backend openai (e.g. qwen2.5:14b for Ollama)")
        return lambda: OpenAICompatBackend(a.model, base_url=a.base_url)
    sys.exit(f"unknown backend {a.backend}")


def _common(p: argparse.ArgumentParser, backend: bool = True) -> None:
    p.add_argument("--seed", type=int, default=100, help="seed of the PnL engine run (book, market, incidents)")
    p.add_argument("--capital-seed", type=int, default=7)
    p.add_argument("--market-data", default=None, help="LSEG export for real-market mode (see pnl-explain-engine)")
    p.add_argument("--start", default=None, help="first date of the real-market window")
    p.add_argument("--cache-dir", default=".cache/risk-copilot")
    p.add_argument("--out", default="outputs")
    if backend:
        p.add_argument("--backend", choices=["playbook", "anthropic", "openai"], default="playbook")
        p.add_argument("--model", default=None, help="model id (anthropic default: claude-sonnet-5-5)")
        p.add_argument(
            "--base-url", default=None, help="OpenAI-compatible endpoint, e.g. http://localhost:11434/v1 (Ollama)"
        )


def cmd_investigate(a) -> None:
    from .agent import Task, run_task
    from .agent.prompts import investigate_prompt
    from .evaluation.harness import investigation_toolbox
    from .guardrails import AuditLog
    from .world import load_world

    world = load_world(_config(a), verbose=True)
    v = world.view
    day = v.check_day(a.day)
    r = float(v.alarm_ratio.iloc[day])
    audit = AuditLog(Path(a.out) / "audit" / f"investigate-{a.seed}-{day}.jsonl", session=f"investigate-{day}")
    run = run_task(
        make_backend_factory(a)(),
        investigation_toolbox(world),
        Task("investigate", investigate_prompt(day, v.date(day), None if r != r else r > 1), day=day),
        limits=AgentLimits(),
        audit=audit,
        materiality_eur=v.materiality_eur,
    )
    out = {
        "status": run.status,
        "diagnosis": run.answer,
        "tool_calls": run.n_tool_calls,
        "repairs": run.repairs,
        "rejections": run.rejections,
        "cost_usd": run.cost_usd,
        "latency_s": round(run.latency_s, 2),
        "audit_log": str(audit.path),
    }
    if a.show_truth:
        lab = world.truth.labels.iloc[day]
        out["ground_truth"] = {k: (v.item() if hasattr(v, "item") else v) for k, v in lab.to_dict().items()}
    print(json.dumps(out, indent=2, default=str))


def cmd_ask(a) -> None:
    from .agent import Task, run_task
    from .guardrails import AuditLog
    from .tools import Toolbox, build_tools
    from .world import load_world

    if a.backend == "playbook":
        sys.exit("free-form questions need a language model: use --backend anthropic or --backend openai")
    world = load_world(_config(a), verbose=True)
    audit = AuditLog(Path(a.out) / "audit" / "ask.jsonl", session="ask")
    v = world.view
    context = (
        f"(Context: business days run from 1 to {v.n_days - 1}; the latest is day {v.n_days - 1} "
        f"({v.date(v.n_days - 1)}). Desks: {', '.join(v.desks)}.)"
    )
    run = run_task(
        make_backend_factory(a)(),
        Toolbox(build_tools(world)),
        Task("ask", f"{a.question}\n\n{context}"),
        audit=audit,
        materiality_eur=v.materiality_eur,
    )
    print(run.answer if isinstance(run.answer, str) else "(no answer)")
    g = run.grounding
    print(
        f"\n[status={run.status} | tool calls={run.n_tool_calls} | numbers grounded={len(g.grounded) if g else 0}, "
        f"ungrounded={g.ungrounded if g else []} | cost=${run.cost_usd or 0:.4f} | audit={audit.path}]"
    )


def cmd_morning(a) -> None:
    from .guardrails import AuditLog
    from .report.morning import build_morning_report
    from .report.outbox import Outbox
    from .world import load_world

    world = load_world(_config(a), verbose=True)
    make = make_backend_factory(a)
    summary_backend = make() if (a.llm_summary and a.backend != "playbook") else None
    day = world.view.n_days - 1 if a.day is None else a.day
    audit = AuditLog(Path(a.out) / "audit" / f"morning-{a.seed}-{day}.jsonl")
    rep = build_morning_report(world, day, make, summary_backend, audit=audit, outbox=Outbox(Path(a.out) / "outbox"))
    path = Path(a.out) / f"morning_report_{rep.date}.md"
    path.write_text(rep.markdown, encoding="utf-8")
    print(rep.markdown)
    print(f"\n[saved {path}; draft and escalations in {Path(a.out) / 'outbox'} pending approval]")


def cmd_eval(a) -> None:
    from .evaluation.harness import evaluate

    # model ids such as "qwen2.5:7b" are not valid folder names on Windows
    model = re.sub(r"[^A-Za-z0-9._-]+", "-", a.model or "")
    out = Path(a.out) / f"eval_{a.backend}" if a.backend == "playbook" else Path(a.out) / f"eval_{a.backend}_{model}"
    _, summary = evaluate(
        make_backend_factory(a),
        a.seeds,
        out_dir=out,
        max_cases=a.max_cases,
        base_config=replace(_config(a), pnl_seed=a.seeds[0]),
        holdout_per_type=a.holdout,
    )
    print(json.dumps(summary, indent=2, default=str))
    print(f"\n[cases, confusion matrix and audit log in {out}]")


def cmd_mcp(a) -> None:
    from .mcp_server import serve

    serve(_config(a), audit_path=Path(a.out) / "audit" / "mcp.jsonl")


def cmd_outbox(a) -> None:
    from .report.outbox import Outbox

    box = Outbox(Path(a.out) / "outbox")
    if a.action == "list":
        for i in box.list():
            print(f"{i['id']:40s} {i['status']:18s} {i['title']}")
    elif a.action == "show":
        print(json.dumps(box.get(a.id), indent=2))
    else:
        if not a.by:
            sys.exit("--by <your name> is required to approve or reject")
        item = box.decide(a.id, a.action == "approve", a.by, a.note or "")
        print(f"{item['id']} -> {item['status']} by {item['decided_by']}")


def cmd_audit_verify(a) -> None:
    from .guardrails import verify_chain

    ok, bad = verify_chain(a.path)
    print("audit chain intact" if ok else f"audit chain BROKEN at record seq={bad}")
    sys.exit(0 if ok else 1)


def cmd_build(a) -> None:
    from .world import load_world

    w = load_world(_config(a), verbose=True)
    msg = f"world ready: {w.view.n_days} PnL days, desks {w.view.desks}"
    if w.capital is not None:
        msg += f", capital history on days {w.capital.offset}-{w.capital.offset + w.capital.n_days - 1}"
    print(msg)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="risk-copilot", description="AI copilot for the market-risk / PnL analyst")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("investigate", help="investigate the PnL break of one business day")
    _common(p)
    p.add_argument("--day", type=int, required=True)
    p.add_argument("--show-truth", action="store_true", help="also print the simulation's ground truth")
    p.set_defaults(fn=cmd_investigate)

    p = sub.add_parser("ask", help="ask a free-form question (needs a language model)")
    _common(p)
    p.add_argument("question")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("morning", help="write the morning risk report of a day (draft, pending approval)")
    _common(p)
    p.add_argument("--day", type=int, default=None, help="default: last day")
    p.add_argument("--llm-summary", action="store_true", help="executive summary written by the model")
    p.set_defaults(fn=cmd_morning)

    p = sub.add_parser("eval", help="evaluate a backend on labelled incidents")
    _common(p)
    p.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    p.add_argument("--max-cases", type=int, default=None, help="stratified subset (to cap LLM cost)")
    p.add_argument(
        "--holdout", type=int, default=3, help="incidents per hold-out type unknown to the SOP, per seed (0 to disable)"
    )
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("mcp", help="serve the read-only tools over MCP (stdio), e.g. for Claude Desktop")
    _common(p, backend=False)
    p.set_defaults(fn=cmd_mcp)

    p = sub.add_parser("outbox", help="human approval of drafts")
    p.add_argument("action", choices=["list", "show", "approve", "reject"])
    p.add_argument("id", nargs="?")
    p.add_argument("--by", default=None)
    p.add_argument("--note", default=None)
    p.add_argument("--out", default="outputs")
    p.set_defaults(fn=cmd_outbox)

    p = sub.add_parser("audit-verify", help="check the hash chain of an audit log")
    p.add_argument("path")
    p.set_defaults(fn=cmd_audit_verify)

    p = sub.add_parser("build-world", help="run both engines once and cache the results")
    _common(p, backend=False)
    p.set_defaults(fn=cmd_build)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
