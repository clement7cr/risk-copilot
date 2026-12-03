"""MCP server: the copilot's read-only tools for any MCP client (Claude Desktop, Claude Code, IDEs).

    risk-copilot mcp --seed 100

The client's model calls the same tools as the built-in agent, through the same `Toolbox`
(validation, injection screening, audit log). One extra tool, `verify_numbers`, runs the
number-grounding guardrail on a draft written by the client's model against every tool output
of the session, so an MCP user gets the "no invented numbers" check too.
"""

from __future__ import annotations

from pathlib import Path

from .config import CopilotConfig
from .guardrails import AuditLog, check_grounding
from .tools import Toolbox, build_tools
from .world import load_world

INSTRUCTIONS = (
    "Read-only tools on a bank's PnL-explain and FRTB-SA capital engines. Investigate PnL breaks with "
    "get_pnl_report, check_market_data, reconcile_positions and what_if_pnl; explain capital moves with "
    "get_capital, explain_capital_change and top_capital_contributors. Use calculate for any derived number, "
    "and call verify_numbers on your final text: every number must come from a tool output."
)


def build_server(cfg: CopilotConfig | None = None, audit_path: str | Path | None = "outputs/audit/mcp.jsonl"):
    from mcp.server.mcpserver import MCPServer

    world = load_world(cfg or CopilotConfig())
    tb = Toolbox(build_tools(world), AuditLog(audit_path, session="mcp"))
    desc = {t.name: t.description for t in tb.tools.values()}
    server = MCPServer(name="risk-copilot", instructions=INSTRUCTIONS)

    def call(name: str, **args) -> dict:
        args = {k: v for k, v in args.items() if v is not None}
        return tb.call(name, args, call_id="mcp").content

    def get_pnl_report(day: int) -> dict:
        return call("get_pnl_report", day=day)

    def list_alarms(start_day: int, end_day: int) -> dict:
        return call("list_alarms", start_day=start_day, end_day=end_day)

    def drilldown_trades(day: int, desk: str, n: int = 5) -> dict:
        return call("drilldown_trades", day=day, desk=desk, n=n)

    def check_market_data(day: int) -> dict:
        return call("check_market_data", day=day)

    def reconcile_positions(day: int, desk: str | None = None) -> dict:
        return call("reconcile_positions", day=day, desk=desk)

    def what_if_pnl(day: int, fixes: list[str], desk: str | None = None) -> dict:
        return call("what_if_pnl", day=day, fixes=fixes, desk=desk)

    def get_market_moves(day: int) -> dict:
        return call("get_market_moves", day=day)

    def get_explain_quality(desk: str | None = None) -> dict:
        return call("get_explain_quality", desk=desk)

    def calculate(expression: str) -> dict:
        return call("calculate", expression=expression)

    fns = [
        get_pnl_report,
        list_alarms,
        drilldown_trades,
        check_market_data,
        reconcile_positions,
        what_if_pnl,
        get_market_moves,
        get_explain_quality,
        calculate,
    ]

    if world.capital is not None:

        def get_capital(day: int) -> dict:
            return call("get_capital", day=day)

        def explain_capital_change(day: int, top_n: int = 5) -> dict:
            return call("explain_capital_change", day=day, top_n=top_n)

        def top_capital_contributors(day: int, n: int = 10, by: str = "trade") -> dict:
            return call("top_capital_contributors", day=day, n=n, by=by)

        def get_capital_hedge_proposal() -> dict:
            return call("get_capital_hedge_proposal")

        fns += [get_capital, explain_capital_change, top_capital_contributors, get_capital_hedge_proposal]

    for fn in fns:
        server.add_tool(fn, name=fn.__name__, description=desc[fn.__name__])

    def verify_numbers(text: str) -> dict:
        rep = check_grounding(text, [(r.ref, r.content) for r in tb.history if r.ok])
        tb.audit.record("guardrail", check="number_grounding", ok=rep.ok, ungrounded=rep.ungrounded)
        return {
            "ok": rep.ok,
            "grounded": [{"number": n, "source": s} for n, s in rep.grounded],
            "ungrounded": rep.ungrounded,
            "advice": "" if rep.ok else rep.message(),
        }

    server.add_tool(
        verify_numbers,
        name="verify_numbers",
        description="Check that every number in a draft answer appears in a tool output of this session. "
        "Call it on your final text before answering.",
    )
    return server, tb


def serve(cfg: CopilotConfig | None = None, audit_path: str | Path | None = "outputs/audit/mcp.jsonl") -> None:
    server, _ = build_server(cfg, audit_path)
    server.run("stdio")
