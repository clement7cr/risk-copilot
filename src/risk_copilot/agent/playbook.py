"""The deterministic standard operating procedure (SOP), packaged as a backend.

It plays the same game as the language models: it receives tool results through the agent
loop, decides the next tool call, and submits a diagnosis checked by the same guardrails.
It is the reference the LLM agent is evaluated against, and the fallback when no model is
available (offline, CI, or an LLM answer flagged for review).

The procedure is the one written in the system prompt (prompts.py), coded as a generator:
each `yield` is a tool call, and the value sent back is the tool's output.
"""

from __future__ import annotations

import json
from collections.abc import Generator

from .backends import Backend, last_tool_messages
from .types import AssistantTurn, Task, ToolCall, Usage

CLEAR_X_TOL = 4.0

Call = tuple[str, dict]


def fmt_eur(x: float) -> str:
    a = abs(x)
    if a >= 1e6:
        return f"EUR {x / 1e6:,.2f}m"
    if a >= 1e4:
        return f"EUR {x / 1e3:,.0f}k"
    return f"EUR {x:,.0f}"


def _cause_of(field: str, check: dict | None, recon_break: dict | None) -> str | None:
    kind = field.split(":")[0]
    if kind == "trade":
        return "missing_trade" if recon_break and recon_break["kind"] == "missing_in_fo" else "quantity_error"
    return {
        "spot": "stale_spot",
        "vol_surface": "stale_vol_surface",
        "vol_node": "vol_point_spike",
        "curve_pillar": "curve_pillar_error",
    }.get(kind)


def candidates(check: dict, recon: dict) -> list[tuple[str, str, str]]:
    """Clear breaks of a day: (field id, root cause, evidence sentence)."""
    out: list[tuple[str, str, str]] = []
    stale = set(check.get("unchanged_vs_previous_day", []))
    for f in sorted(stale):
        if f.startswith(("spot:", "vol_surface:")):
            out.append((f, _cause_of(f, check, None), f"{f} is unchanged since the previous day (stale data)"))
    stale_und = {f.split(":")[1] for f in stale if f.startswith("vol_surface:")}
    for b in check.get("breaks", []):
        f = b["field"]
        if b["x_tolerance"] < CLEAR_X_TOL or f in stale or _cause_of(f, check, None) is None:
            continue  # the SOP only looks for the incident types it was written for
        if f.startswith("vol_node:") and f.split(":")[1] in stale_und:
            continue
        out.append(
            (f, _cause_of(f, check, None), f"{f} differs from the vendor snapshot ({b['x_tolerance']} x tolerance)")
        )
    for b in recon.get("breaks", []):
        out.append(
            (
                b["field"],
                _cause_of(b["field"], None, b),
                f"{b['trade_id']} has FO quantity {b['fo_quantity']:,.0f} vs {b['risk_quantity']:,.0f} in the risk system",
            )
        )
    return out


def _best_row(what_if: dict, desk: str | None = None) -> dict:
    rows = what_if["desks"] if desk is None else [r for r in what_if["desks"] if r["desk"] == desk]
    return max(rows, key=lambda r: abs(r["pnl_change_eur"]))


def investigate(day: int) -> Generator[Call, dict, None]:
    rep = yield ("get_pnl_report", {"day": day})
    materiality = rep["materiality_eur"]
    main = max(rep["desks"], key=lambda r: abs(r["unexplained_eur"]))
    md = yield ("check_market_data", {"day": day})
    pos = yield ("reconcile_positions", {"day": day})
    evidence = [rep["call_ref"], md["call_ref"], pos["call_ref"]]

    # 1. clear breaks on the day: test each with a what-if, keep the one that explains most
    best = None
    for field, cause, why in candidates(md, pos)[:6]:
        wi = yield ("what_if_pnl", {"day": day, "fixes": [field]})
        row = _best_row(wi)
        if best is None or abs(row["pnl_change_eur"]) > abs(best[3]["pnl_change_eur"]):
            best = (field, cause, why, row, wi["call_ref"])
    if best is not None:
        field, cause, why, row, ref = best
        impact = row["pnl_change_eur"]
        escalate = abs(impact) >= materiality
        narrative = (
            f"{row['desk']} shows an unexplained PnL of {fmt_eur(row['unexplained_before_eur'])} on {rep['date']}. "
            f"Root cause: {why}. Re-running the desk PnL with {field} corrected changes the HPL by {fmt_eur(impact)} and "
            f"brings the unexplained to {fmt_eur(row['unexplained_after_eur'])} "
            f"({row['unexplained_reduction_pct']}% of it explained by the fix)."
        )
        action = (
            "Correct the FO " + ("position" if field.startswith("trade:") else "market data") + f" ({field}), "
            "re-run the official PnL and expect a reversal tomorrow"
            + (
                "; escalate to the desk head and product control."
                if escalate
                else "; below materiality, no escalation."
            )
        )
        yield (
            "submit_diagnosis",
            {
                "day": day,
                "desk": row["desk"],
                "root_cause": cause,
                "target": field,
                "pnl_impact_eur": impact,
                "escalate": escalate,
                "confidence": "high" if abs(row["unexplained_reduction_pct"]) >= 50 else "medium",
                "recommended_action": action,
                "evidence": evidence + [ref],
                "narrative": narrative,
            },
        )
        return

    # 2. clean day: is it the reversal of yesterday's break?
    md_prev = yield ("check_market_data", {"day": day - 1})
    pos_prev = yield ("reconcile_positions", {"day": day - 1})
    evidence += [md_prev["call_ref"], pos_prev["call_ref"]]
    prev_cands = candidates(md_prev, pos_prev)
    if prev_cands:
        # name yesterday's faulty input: the candidate whose correction moved yesterday's PnL most
        target, best_change = prev_cands[0][0], -1.0
        for field, _, _ in prev_cands[:4]:
            wp = yield ("what_if_pnl", {"day": day - 1, "fixes": [field]})
            change = abs(_best_row(wp)["pnl_change_eur"])
            if change > best_change:
                target, best_change = field, change
        wi = yield ("what_if_pnl", {"day": day, "fixes": [f"previous_day:{target}"]})
        row = _best_row(wi)
        narrative = (
            f"{row['desk']} shows an unexplained PnL of {fmt_eur(row['unexplained_before_eur'])} on {rep['date']}, "
            f"with clean market data and positions today. Yesterday's official close was computed with a faulty input "
            f"({target}); restating it changes today's HPL by {fmt_eur(row['pnl_change_eur'])} and leaves "
            f"{fmt_eur(row['unexplained_after_eur'])} unexplained. Today's break is the reversal of yesterday's."
        )
        yield (
            "submit_diagnosis",
            {
                "day": day,
                "desk": row["desk"],
                "root_cause": "reversal_of_previous_day",
                "target": target,
                "pnl_impact_eur": row["pnl_change_eur"],
                "escalate": False,
                "confidence": "high",
                "recommended_action": "No new action: link to yesterday's incident and check that the correction was booked.",
                "evidence": evidence + [wi["call_ref"]],
                "narrative": narrative,
            },
        )
        return

    # 3. nothing operational: market context
    mv = yield ("get_market_moves", {"day": day})
    biggest = max(mv["spots"], key=lambda s: abs(s["return_pct"]))
    context = (
        f"It is a stress day ({biggest['underlying']} {biggest['return_pct']}%, z-score {biggest['z_score_250d']}): "
        "the unexplained is likely higher-order PnL missing from the Greeks explain."
        if mv["stress_day"]
        else "Market moves are ordinary: the unexplained is within model noise."
    )
    narrative = (
        f"{main['desk']} shows an unexplained PnL of {fmt_eur(main['unexplained_eur'])} on {rep['date']}. Market data "
        f"and positions reconcile for the day and the previous day, so there is no operational issue. {context}"
    )
    yield (
        "submit_diagnosis",
        {
            "day": day,
            "desk": main["desk"],
            "root_cause": "no_operational_issue",
            "target": "",
            "pnl_impact_eur": 0,
            "escalate": False,
            "confidence": "medium",
            "recommended_action": "Close the alarm; if it recurs on stress days, review the explain (higher-order terms).",
            "evidence": evidence + [mv["call_ref"]],
            "narrative": narrative,
        },
    )


class PlaybookBackend(Backend):
    name = "playbook"
    model = "sop-v1"

    def start(self, task: Task) -> None:
        if task.day is None:
            raise ValueError("the playbook only runs PnL break investigations (task.day required)")
        self.gen = investigate(int(task.day))
        self.started = False
        self.n = 0

    def step(self, system, transcript, tools, max_tokens) -> AssistantTurn:
        try:
            if not self.started:
                self.started = True
                name, args = next(self.gen)
            else:
                msgs = last_tool_messages(transcript)
                if not msgs or msgs[-1].is_error:
                    raise StopIteration
                name, args = self.gen.send(json.loads(msgs[-1].text))
        except StopIteration:
            return AssistantTurn("Investigation finished.", [], Usage(), "end_turn")
        self.n += 1
        return AssistantTurn("", [ToolCall(f"pb_{self.n:02d}", name, args)], Usage(), "tool_use")
