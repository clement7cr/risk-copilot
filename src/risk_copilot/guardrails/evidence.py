"""Evidence verifier: a diagnosis must be backed by the tool calls actually made.

The model's answer is not trusted. The verifier re-reads the session's tool history (what was
really called and really returned) and checks that the diagnosis follows the standard
operating procedure (SOP) of a PnL break investigation:

* a market-data root cause needs a market-data check of that day flagging the claimed field,
  and a what-if re-run with that field corrected;
* a position root cause needs a position reconciliation of that day showing the claimed
  trade, and a what-if re-run with the position corrected;
* a reversal needs a break on the previous day and a what-if restating the previous close;
* "no operational issue" needs both controls run on the day, no clear break left unexplained,
  and the previous day ruled out;
* the PnL impact must be the impact measured by the what-if, not a number from elsewhere;
* escalation follows the policy: operational root cause and impact above materiality.

Problems are sent back to the model (repair loop); if they persist the answer is flagged for
human review instead of being accepted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

MARKET_CAUSES = {
    "stale_spot": "spot",
    "stale_vol_surface": "vol_surface",
    "vol_point_spike": "vol_node",
    "curve_pillar_error": "curve_pillar",
}
POSITION_CAUSES = {"missing_trade", "quantity_error"}
OPERATIONAL = set(MARKET_CAUSES) | POSITION_CAUSES | {"other_data_error"}
CLEAR_BREAK_X_TOL = 4.0
IMPACT_REL_TOL = 0.05
IMPACT_ABS_TOL = 1_000.0


@dataclass
class EvidenceReport:
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def message(self) -> str:
        return "The diagnosis is not supported by the tool calls made:\n- " + "\n- ".join(self.problems)


def normalize_target(target: str) -> str:
    t = (target or "").strip()
    if t and ":" not in t and "-" in t:  # bare trade id
        return f"trade:{t}"
    return t


def _calls(history, name: str, day: int | None = None):
    return [r for r in history if r.ok and r.name == name and (day is None or r.content.get("day") == day)]


def _flagged_fields(check: dict) -> set[str]:
    fields = {b["field"] for b in check.get("breaks", [])}
    fields |= set(check.get("unchanged_vs_previous_day", []))
    fields |= {s["surface"] for s in check.get("surfaces", []) if s.get("n_flagged", 0) > 0}
    return fields


def _clear_breaks(check: dict) -> list[str]:
    out = [b["field"] for b in check.get("breaks", []) if b.get("x_tolerance", 0) >= CLEAR_BREAK_X_TOL]
    return out + list(check.get("unchanged_vs_previous_day", []))


def _what_if_rows(history, day: int, predicate) -> list[dict]:
    rows = []
    for r in _calls(history, "what_if_pnl", day):
        if predicate([f.strip() for f in r.content.get("fixes", [])]):
            rows.extend({**row, "_ref": r.ref} for row in r.content.get("desks", []))
    return rows


def _impact_consistent(impact: float, rows: list[dict], desk: str) -> bool:
    for row in rows:
        if row["desk"] != desk:
            continue
        ref = abs(row["pnl_change_eur"])
        if abs(abs(impact) - ref) <= max(IMPACT_ABS_TOL, IMPACT_REL_TOL * ref):
            return True
    return False


def verify_diagnosis(diag: dict, history, materiality_eur: float) -> EvidenceReport:
    rep = EvidenceReport()
    p = rep.problems
    day, desk, cause = int(diag["day"]), diag["desk"], diag["root_cause"]
    target = normalize_target(diag.get("target", ""))
    impact = float(diag.get("pnl_impact_eur", 0.0))
    refs = {r.ref for r in history if r.ok}

    missing_refs = [e for e in diag.get("evidence", []) if e not in refs]
    if missing_refs:
        p.append(
            f"evidence refers to unknown or failed calls {missing_refs}; cite call_ref values of successful tool calls"
        )
    if not diag.get("evidence"):
        p.append("no evidence cited: list the call_ref of the tool calls supporting the diagnosis")

    checks_today = _calls(history, "check_market_data", day)
    recon_today = [r for r in _calls(history, "reconcile_positions", day) if r.content.get("desk") in ("ALL", desk)]

    if cause in MARKET_CAUSES:
        kind = MARKET_CAUSES[cause]
        if not target.startswith(kind + ":"):
            p.append(f"root cause {cause} needs a target field id of the form {kind}:..., got {target!r}")
        if not checks_today:
            p.append(f"no check_market_data call for day {day}")
        elif not any(target in _flagged_fields(c.content) for c in checks_today):
            p.append(f"{target!r} is not flagged by check_market_data on day {day}")
        rows = _what_if_rows(history, day, lambda fx: target in fx)
        if not rows:
            p.append(f"no what_if_pnl call on day {day} with fixes containing {target!r}")
        elif not _impact_consistent(impact, rows, desk):
            p.append(
                f"pnl_impact_eur={impact:,.0f} does not match the pnl_change_eur of the what_if_pnl run "
                f"fixing {target!r} for desk {desk}"
            )
    elif cause == "other_data_error":
        if ":" not in target:
            p.append(f"other_data_error needs the field id of the faulty input as target, got {target!r}")
        flagged = set()
        for c in checks_today:
            flagged |= _flagged_fields(c.content)
        for r in recon_today:
            flagged |= {b["field"] for b in r.content.get("breaks", [])}
        if not (checks_today or recon_today):
            p.append(f"no check_market_data / reconcile_positions call for day {day}")
        elif target not in flagged:
            p.append(f"{target!r} is not flagged by the controls of day {day}")
        rows = _what_if_rows(history, day, lambda fx: target in fx)
        if not rows:
            p.append(f"no what_if_pnl call on day {day} with fixes containing {target!r}")
        elif not _impact_consistent(impact, rows, desk):
            p.append(
                f"pnl_impact_eur={impact:,.0f} does not match the pnl_change_eur of the what_if_pnl run "
                f"fixing {target!r} for desk {desk}"
            )
    elif cause in POSITION_CAUSES:
        tid = target.removeprefix("trade:")
        if not target.startswith("trade:"):
            p.append(f"root cause {cause} needs a target of the form trade:<ID>, got {target!r}")
        if not recon_today:
            p.append(f"no reconcile_positions call for day {day} covering desk {desk}")
        else:
            breaks = [b for r in recon_today for b in r.content.get("breaks", []) if b["trade_id"] == tid]
            if not breaks:
                p.append(f"trade {tid!r} has no position break on day {day}")
            elif cause == "missing_trade" and breaks[0]["kind"] != "missing_in_fo":
                p.append(f"trade {tid} is not missing in FO (break kind {breaks[0]['kind']}); use quantity_error")
            elif cause == "quantity_error" and breaks[0]["kind"] == "missing_in_fo":
                p.append(f"trade {tid} is missing in FO; use missing_trade")
        rows = _what_if_rows(history, day, lambda fx: target in fx or "positions" in fx)
        if not rows:
            p.append(f"no what_if_pnl call on day {day} correcting {target!r} (or 'positions')")
        elif not _impact_consistent(impact, rows, desk):
            p.append(f"pnl_impact_eur={impact:,.0f} does not match the what_if_pnl pnl_change_eur for desk {desk}")
    elif cause == "reversal_of_previous_day":
        prev = _calls(history, "check_market_data", day - 1) + _calls(history, "reconcile_positions", day - 1)
        prev_breaks = [
            c for c in prev if c.content.get("n_breaks", 0) > 0 or c.content.get("unchanged_vs_previous_day")
        ]
        if not prev_breaks:
            p.append(
                f"a reversal needs a break on day {day - 1}: run check_market_data / reconcile_positions on day {day - 1}"
            )
        rows = _what_if_rows(history, day, lambda fx: any(f.startswith("previous_day") for f in fx))
        if not rows:
            p.append(
                f"no what_if_pnl call on day {day} restating the previous day (fixes ['previous_day:<field>'] "
                "or ['previous_day'])"
            )
        elif not _impact_consistent(impact, rows, desk):
            p.append(
                f"pnl_impact_eur={impact:,.0f} does not match the pnl_change_eur of the what_if_pnl run restating "
                f"the previous day, for desk {desk}"
            )
        if diag.get("escalate"):
            p.append("a reversal of an already identified break is not escalated (policy)")
    elif cause == "no_operational_issue":
        if not checks_today:
            p.append(f"cannot conclude 'no operational issue' without check_market_data on day {day}")
        if not recon_today:
            p.append(f"cannot conclude 'no operational issue' without reconcile_positions on day {day}")
        clear = sorted({f for c in checks_today for f in _clear_breaks(c.content)})
        clear += [f"trade:{b['trade_id']}" for r in recon_today for b in r.content.get("breaks", [])]
        if clear:
            p.append(
                f"clear breaks left unexplained on day {day}: {clear[:6]}; test them with what_if_pnl and diagnose"
            )
        prev_checked = (
            _calls(history, "check_market_data", day - 1)
            or _calls(history, "reconcile_positions", day - 1)
            or _what_if_rows(history, day, lambda fx: any(f.startswith("previous_day") for f in fx))
        )
        if not prev_checked:
            p.append(f"rule out a reversal first: run check_market_data / reconcile_positions on day {day - 1}")
        if diag.get("escalate"):
            p.append("nothing to escalate when there is no operational issue (policy)")

    if cause in OPERATIONAL:
        should = abs(impact) >= materiality_eur
        if bool(diag.get("escalate")) != should:
            p.append(
                f"escalation policy: escalate operational breaks with |impact| >= {materiality_eur:,.0f} EUR only "
                f"(impact {impact:,.0f}); set escalate={str(should).lower()}"
            )
    return rep
