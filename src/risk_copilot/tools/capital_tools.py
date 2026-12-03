"""Read-only tools on the regulatory-capital side (FRTB standardised approach, SBM)."""

from __future__ import annotations

import pandas as pd

from ..world.capital_world import CapitalView
from .registry import Tool, ToolError


def _eur(x: float) -> float:
    return float(round(float(x)))


class CapitalTools:
    def __init__(self, cap: CapitalView, dates: pd.DatetimeIndex):
        self.c = cap
        self.dates = dates

    def _date(self, day: int) -> str:
        return str(self.dates[day].date())

    def get_capital(self, day: int) -> dict:
        k = self.c.to_capital_day(day)
        row = self.c.daily.iloc[k]
        out = {
            "day": int(day),
            "date": self._date(day),
            "capital_eur": _eur(row["capital"]),
            "binding_correlation_scenario": row["binding_scenario"],
            "n_trades": int(row["n_trades"]),
            "charge_by_risk_type_eur": {rt: _eur(row[rt]) for rt in self.c.risk_types},
            "note": "FRTB-SA sensitivities-based method; charges by risk type are stand-alone (before diversification).",
        }
        if k > 0:
            prev = float(self.c.daily.iloc[k - 1]["capital"])
            out["change_vs_previous_day_eur"] = _eur(row["capital"] - prev)
        if "capital_fo_positions" in row.index and abs(row["capital_fo_positions"] - row["capital"]) >= 1.0:
            out["capital_with_fo_positions_eur"] = _eur(row["capital_fo_positions"])
            out["fo_position_break_capital_impact_eur"] = _eur(row["capital_fo_positions"] - row["capital"])
            out["note"] += (
                " The FO position feed differs from the risk system today: capital_with_fo_positions_eur is "
                "the capital of the book as booked in FO."
            )
        return out

    def explain_capital_change(self, day: int, top_n: int = 5) -> dict:
        k = self.c.to_capital_day(day)
        if k == 0:
            raise ToolError("no previous day in the capital history for this day")
        ex = self.c.explains[k]
        by_type = ex["by_risk_type"]
        new_ids = sorted(set(self.c.book_ids[k]) - set(self.c.book_ids[k - 1]))
        closed_ids = sorted(set(self.c.book_ids[k - 1]) - set(self.c.book_ids[k]))
        bt = ex["by_trade"]
        top = bt.reindex(bt.abs().sort_values(ascending=False).index).head(top_n)
        info = self.c.trade_info
        return {
            "day": int(day),
            "date": self._date(day),
            "capital_before_eur": _eur(ex["capital_before"]),
            "capital_after_eur": _eur(ex["capital_after"]),
            "change_eur": _eur(ex["capital_after"] - ex["capital_before"]),
            "position_effect_eur": _eur(ex["position_effect"]),
            "market_effect_eur": _eur(ex["market_effect"]),
            "formula_jump_eur": _eur(ex["formula_jump"]),
            "by_risk_type_eur": [
                {"risk_type": rt, "position_eur": _eur(r["position"]), "market_eur": _eur(r["market"])}
                for rt, r in by_type.iterrows()
            ],
            "top_trades_position_effect": [
                {
                    "trade_id": t,
                    "description": info.loc[t, "description"] if t in info.index else "",
                    "contribution_eur": _eur(v),
                }
                for t, v in top.items()
            ],
            "new_trades": [{"trade_id": t, "description": info.loc[t, "description"]} for t in new_ids[:15]],
            "n_new_trades": len(new_ids),
            "n_closed_trades": len(closed_ids),
            "method": "position effect = new book on yesterday's market minus old book; market effect = new book, "
            "market move; both split by integrated gradients (Aumann-Shapley). formula_jump = part due to "
            "discontinuities of the regulatory formula (curvature side selection, scenario switch).",
        }

    def top_capital_contributors(self, day: int, n: int = 10, by: str = "trade") -> dict:
        k = self.c.to_capital_day(day)
        total = float(self.c.daily.iloc[k]["capital"])
        if by == "trade":
            s = self.c.euler_trades[k]
            top = s.reindex(s.abs().sort_values(ascending=False).index).head(n)
            info = self.c.trade_info
            rows = [
                {
                    "trade_id": t,
                    "description": info.loc[t, "description"] if t in info.index else "",
                    "contribution_eur": _eur(v),
                    "share_pct": round(100 * float(v) / total, 2),
                }
                for t, v in top.items()
            ]
        else:
            s = self.c.euler_types[k]
            rows = [
                {"risk_type": t, "contribution_eur": _eur(v), "share_pct": round(100 * float(v) / total, 2)}
                for t, v in s.sort_values(ascending=False).items()
            ]
        return {
            "day": int(day),
            "date": self._date(day),
            "capital_eur": _eur(total),
            "by": by,
            "contributors": rows,
            "method": "Euler allocation: contribution_i = x_i . dC/dx (sums to the capital since C is homogeneous "
            "of degree 1); gradients by automatic differentiation (JAX).",
        }

    def get_capital_hedge_proposal(self) -> dict:
        h = self.c.hedges
        h = h[h["optimal_amount"].abs() > 1e-6]
        last = self.c.offset + self.c.n_days - 1
        s = self.c.hedge_summary
        return {
            "day": last,
            "date": self._date(last),
            "capital_before_eur": _eur(s["capital_before"]),
            "capital_after_optimal_eur": _eur(s["capital_after_optimal"]),
            "capital_after_naive_hedges_eur": _eur(s["capital_after_naive"]),
            "transaction_cost_eur": _eur(s["transaction_cost"]),
            "objective": f"minimise {s['hurdle_rate']:.0%} x capital + transaction costs",
            "hedges": [
                {"instrument": r.instrument, "unit": r.unit, "amount": round(float(r.optimal_amount), 2)}
                for r in h.itertuples()
            ],
            "status": "proposal only - hedges are never executed by the copilot",
        }

    def tools(self) -> list[Tool]:
        day = {"type": "integer", "minimum": 0, "description": "Business-day index (same calendar as the PnL tools)."}
        obj = lambda props, req: {"type": "object", "properties": props, "required": req, "additionalProperties": False}  # noqa: E731
        lo, hi = self.c.offset, self.c.offset + self.c.n_days - 1
        rng = f" Capital history covers days {lo} to {hi}."
        return [
            Tool(
                "get_capital",
                "FRTB-SA market-risk capital of a day: total, binding correlation scenario, stand-alone "
                "charge by risk type, change vs the previous day." + rng,
                obj({"day": day}, ["day"]),
                self.get_capital,
            ),
            Tool(
                "explain_capital_change",
                "Explain the capital change from the previous day: position effect (new or "
                "closed trades), market effect, formula jump, split by risk type and by trade." + rng,
                obj({"day": day, "top_n": {"type": "integer", "minimum": 1, "maximum": 20}}, ["day"]),
                self.explain_capital_change,
            ),
            Tool(
                "top_capital_contributors",
                "Euler allocation of the capital of a day, by trade or by risk type." + rng,
                obj(
                    {
                        "day": day,
                        "n": {"type": "integer", "minimum": 1, "maximum": 30},
                        "by": {"type": "string", "enum": ["trade", "risk_type"]},
                    },
                    ["day"],
                ),
                self.top_capital_contributors,
            ),
            Tool(
                "get_capital_hedge_proposal",
                "Capital-optimal hedge proposal on the last day of the capital history "
                "(proposal only, never executed).",
                obj({}, []),
                self.get_capital_hedge_proposal,
            ),
        ]
