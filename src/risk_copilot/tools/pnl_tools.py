"""Read-only tools on the PnL side: the controls a PnL / product-control analyst runs.

Each tool mirrors a real control:

=========================  ==================================================================
get_pnl_report             the morning PnL report: HPL, explain by Greek, unexplained, alarm
list_alarms                alarms of the anomaly detector over a window
drilldown_trades           trades driving a desk's unexplained PnL
check_market_data          FO market data vs an independent vendor snapshot (IPV), plus the
                           classic "unchanged since yesterday" stale-data check
reconcile_positions        FO positions vs risk-system positions
what_if_pnl                re-run the desk PnL with a corrected input (hypothesis test)
get_market_moves           the day's market moves and how unusual they are
get_explain_quality        FRTB PLA test and explain quality of a desk
=========================  ==================================================================

Units: EUR amounts are rounded to the euro; vols in % and vol points; rates in % and bp.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..world.pnl_world import EXPIRIES, MONEYNESS, PILLARS, AnalystView, node_id, pillar_id
from .registry import Tool, ToolError

COMPONENTS = ("theta", "delta", "gamma", "vega", "vanna", "volga", "rates_delta", "rates_convexity")
Z_WINDOW = 60


def _eur(x: float) -> float:
    return float(round(float(x)))


def _robust_z(series: np.ndarray, day: int, window: int = Z_WINDOW) -> float | None:
    hist = series[max(1, day - window) : day]
    if len(hist) < 20:
        return None
    mad = np.median(np.abs(hist - np.median(hist)))
    scale = 1.4826 * mad
    if scale <= 0:
        return None
    return round(float((series[day] - np.median(hist)) / scale), 2)


def _day_arg(desc: str = "Business-day index (see the date in tool outputs).") -> dict:
    return {"type": "integer", "minimum": 0, "description": desc}


class PnLTools:
    def __init__(self, view: AnalystView):
        self.v = view

    # ------------------------------------------------------------------ PnL report
    def get_pnl_report(self, day: int) -> dict:
        v = self.v
        d = v.check_day(day)
        desks = []
        for desk in v.desks:
            comp = {c: _eur(v.components[(desk, c)].iloc[d]) for c in COMPONENTS if (desk, c) in v.components}
            desks.append(
                {
                    "desk": desk,
                    "hpl_eur": _eur(v.hpl[desk].iloc[d]),
                    "explained_eur": _eur(v.rtpl[desk].iloc[d]),
                    "unexplained_eur": _eur(v.unexplained[desk].iloc[d]),
                    "unexplained_robust_z_60d": _robust_z(v.unexplained[desk].to_numpy(), d),
                    "explain_by_greek_eur": comp,
                }
            )
        ratio = float(v.alarm_ratio.iloc[d])
        return {
            "day": d,
            "date": v.date(d),
            "materiality_eur": _eur(v.materiality_eur),
            "detector": {
                "name": v.detector_name,
                "alarm_ratio": None if np.isnan(ratio) else round(ratio, 3),
                "alarm": bool(ratio > 1.0) if not np.isnan(ratio) else None,
                "rule": "alarm when alarm_ratio > 1 (score above its walk-forward 99% quantile)",
            },
            "desks": desks,
            "definitions": "unexplained = hpl (official FO full revaluation) - explained (risk-system Greeks)",
        }

    def list_alarms(self, start_day: int, end_day: int) -> dict:
        v = self.v
        a, b = v.check_day(start_day), v.check_day(end_day)
        if b < a:
            raise ToolError("end_day must be >= start_day")
        if b - a > 120:
            raise ToolError("window too long: at most 120 days per call")
        rows = []
        for d in range(a, b + 1):
            r = float(v.alarm_ratio.iloc[d])
            if np.isfinite(r) and r > 1.0:
                un = v.unexplained.iloc[d]
                top = str(un.abs().idxmax())
                rows.append(
                    {
                        "day": d,
                        "date": v.date(d),
                        "alarm_ratio": round(r, 3),
                        "top_desk": top,
                        "top_desk_unexplained_eur": _eur(un[top]),
                    }
                )
        return {"start_day": a, "end_day": b, "n_alarms": len(rows), "alarms": rows}

    def drilldown_trades(self, day: int, desk: str, n: int = 5) -> dict:
        v = self.v
        d = v.check_day(day)
        idx = v.desk_index(desk)
        row = v.per_trade_unexplained.iloc[d].iloc[idx]
        top = row.abs().sort_values(ascending=False).head(n).index
        total = float(v.unexplained[desk].iloc[d])
        now = v.risk_states[d].time
        trades = []
        for tid in top:
            info = v.trades.loc[tid]
            pos = v.trades.index.get_loc(tid)
            trades.append(
                {
                    "trade_id": tid,
                    "instrument": info["instrument"],
                    "years_to_maturity": round(float(info["maturity_time"] - now), 2),
                    "fo_quantity": float(v.fo_quantities[d, pos]),
                    "unexplained_eur": _eur(row[tid]),
                }
            )
        return {"day": d, "date": v.date(d), "desk": desk, "desk_unexplained_eur": _eur(total), "top_trades": trades}

    # ------------------------------------------------------------------ market data control
    def check_market_data(self, day: int) -> dict:
        v, cfg = self.v, self.v.ipv_cfg
        d = v.check_day(day)
        fo, prev, ipv = v.fo_states[d], v.fo_states[d - 1], v.ipv_state(d)
        breaks, unchanged, surfaces = [], [], []
        for und in v.underlyings:
            rel_bp = (fo.spots[und] / ipv.spots[und] - 1.0) * 1e4
            if abs(rel_bp) > cfg.spot_tol_bp:
                breaks.append(
                    {
                        "field": f"spot:{und}",
                        "fo": round(fo.spots[und], 2),
                        "ipv": round(ipv.spots[und], 2),
                        "diff_bp": round(rel_bp, 2),
                        "x_tolerance": round(abs(rel_bp) / cfg.spot_tol_bp, 1),
                    }
                )
            if fo.spots[und] == prev.spots[und]:
                unchanged.append(f"spot:{und}")
            fs, ps, isurf = fo.surfaces[und], prev.surfaces[und], ipv.surfaces[und]
            if np.array_equal(fs.vols, ps.vols):
                unchanged.append(f"vol_surface:{und}")
            diff = (fs.vols - isurf.vols) * 100.0
            flagged = np.abs(diff) > cfg.vol_tol_pts
            surfaces.append(
                {
                    "surface": f"vol_surface:{und}",
                    "n_nodes": int(diff.size),
                    "n_flagged": int(flagged.sum()),
                    "mean_diff_vol_pts": round(float(diff.mean()), 3),
                    "max_abs_diff_vol_pts": round(float(np.abs(diff).max()), 2),
                }
            )
            for j, k in zip(*np.nonzero(flagged), strict=True):
                breaks.append(
                    {
                        "field": node_id(und, j, k),
                        "fo_vol_pct": round(fs.vols[j, k] * 100, 2),
                        "ipv_vol_pct": round(isurf.vols[j, k] * 100, 2),
                        "diff_vol_pts": round(float(diff[j, k]), 2),
                        "x_tolerance": round(abs(float(diff[j, k])) / cfg.vol_tol_pts, 1),
                    }
                )
        for und in v.underlyings:
            dq = (fo.dividend_yields[und] - ipv.dividend_yields[und]) * 1e4
            if abs(dq) > cfg.div_tol_bp:
                breaks.append(
                    {
                        "field": f"div_yield:{und}",
                        "fo_pct": round(fo.dividend_yields[und] * 100, 4),
                        "ipv_pct": round(ipv.dividend_yields[und] * 100, 4),
                        "diff_bp": round(float(dq), 2),
                        "x_tolerance": round(abs(float(dq)) / cfg.div_tol_bp, 1),
                    }
                )
        diff_bp = (fo.curve.zero_rates - ipv.curve.zero_rates) * 1e4
        if np.array_equal(fo.curve.zero_rates, prev.curve.zero_rates):
            unchanged.append("curve:EUR")
        for k, x in enumerate(diff_bp):
            if abs(x) > cfg.rate_tol_bp:
                breaks.append(
                    {
                        "field": pillar_id(k),
                        "fo_zero_pct": round(fo.curve.zero_rates[k] * 100, 4),
                        "ipv_zero_pct": round(ipv.curve.zero_rates[k] * 100, 4),
                        "diff_bp": round(float(x), 2),
                        "x_tolerance": round(abs(float(x)) / cfg.rate_tol_bp, 1),
                    }
                )
        breaks.sort(key=lambda b: -b["x_tolerance"])
        kinds = {"spot": 0, "vol_node": 0, "curve_pillar": 0, "div_yield": 0}
        for b in breaks:
            kinds[b["field"].split(":")[0]] += 1
        return {
            "day": d,
            "date": v.date(d),
            "compared": "front-office feed vs independent vendor snapshot (IPV)",
            "tolerances": {
                "spot_bp": cfg.spot_tol_bp,
                "vol_pts": cfg.vol_tol_pts,
                "rate_bp": cfg.rate_tol_bp,
                "div_yield_bp": cfg.div_tol_bp,
            },
            "n_breaks": len(breaks),
            "n_breaks_by_kind": kinds,
            "breaks": breaks[: cfg.max_breaks_listed],
            "breaks_truncated": max(0, len(breaks) - cfg.max_breaks_listed),
            "surfaces": surfaces,
            "unchanged_vs_previous_day": unchanged,
            "note": (
                "Small breaks (x_tolerance below ~3) are usual vendor/snapshot differences. "
                "'unchanged_vs_previous_day' lists FO data identical to yesterday's (stale-data check). "
                "Field ids can be passed to what_if_pnl."
            ),
        }

    def reconcile_positions(self, day: int, desk: str | None = None) -> dict:
        v = self.v
        d = v.check_day(day)
        idx = np.arange(len(v.trades)) if desk is None else v.desk_index(desk)
        fo_q, risk_q = v.fo_quantities[d, idx], v.risk_quantities[idx]
        breaks = []
        for i, a, b in zip(idx, fo_q, risk_q, strict=True):
            if not np.isclose(a, b, rtol=1e-9, atol=1e-9):
                kind = "missing_in_fo" if a == 0 else ("sign_flip" if np.isclose(a, -b) else "quantity_mismatch")
                tid = v.trades.index[i]
                breaks.append(
                    {
                        "trade_id": tid,
                        "desk": v.trades.loc[tid, "desk"],
                        "instrument": v.trades.loc[tid, "instrument"],
                        "fo_quantity": float(a),
                        "risk_quantity": float(b),
                        "fo_over_risk": None if b == 0 else round(float(a / b), 4),
                        "kind": kind,
                        "field": f"trade:{tid}",
                    }
                )
        return {
            "day": d,
            "date": v.date(d),
            "desk": desk or "ALL",
            "n_trades_compared": len(idx),
            "n_breaks": len(breaks),
            "breaks": breaks,
        }

    # ------------------------------------------------------------------ hypothesis test
    def _apply_fix(self, d: int, fix: str, desk: str, ctx: dict) -> None:
        """Apply one correction to the inputs of day `d` (ctx: {"state", "q"} of that day)."""
        v = self.v
        kind, _, rest = fix.partition(":")
        ipv = v.ipv_state(d)
        if kind == "spot":
            if rest not in v.underlyings:
                raise ToolError(f"unknown underlying {rest!r}; underlyings are {v.underlyings}")
            ctx["state"] = ctx["state"].with_spot(rest, ipv.spots[rest])
        elif kind == "vol_surface":
            if rest not in v.underlyings:
                raise ToolError(f"unknown underlying {rest!r}; underlyings are {v.underlyings}")
            ctx["state"] = ctx["state"].with_surface(rest, ipv.surfaces[rest])
        elif kind == "vol_node":
            try:
                und, t, m = rest.split(":")
                j = next(i for i, e in enumerate(EXPIRIES) if abs(e - float(t)) < 1e-9)
                k = next(i for i, x in enumerate(MONEYNESS) if abs(x - float(m)) < 1e-9)
                surf = ctx["state"].surfaces[und]
            except (ValueError, StopIteration, KeyError):
                raise ToolError(
                    f"bad vol node {fix!r}: use vol_node:<UND>:<expiry years>:<moneyness>, "
                    f"expiries {list(EXPIRIES)}, moneyness {list(MONEYNESS)}"
                ) from None
            ctx["state"] = ctx["state"].with_surface(und, surf.with_node(j, k, float(ipv.surfaces[und].vols[j, k])))
        elif kind == "curve_pillar":
            try:
                k = next(i for i, p in enumerate(PILLARS) if abs(p - float(rest.rstrip("yY"))) < 1e-9)
            except (ValueError, StopIteration):
                raise ToolError(f"bad pillar {fix!r}: pillars are {list(PILLARS)}") from None
            curve = ctx["state"].curve
            ctx["state"] = ctx["state"].with_curve(
                curve.bumped_pillar(k, float(ipv.curve.zero_rates[k] - curve.zero_rates[k]))
            )
        elif kind == "curve":
            ctx["state"] = ctx["state"].with_curve(ipv.curve)
        elif kind == "div_yield":
            if rest not in v.underlyings:
                raise ToolError(f"unknown underlying {rest!r}; underlyings are {v.underlyings}")
            divs = dict(ctx["state"].dividend_yields)
            divs[rest] = ipv.dividend_yields[rest]
            ctx["state"] = replace(ctx["state"], dividend_yields=divs)
        elif kind == "all_market_data":
            ctx["state"] = ipv
        elif kind == "trade":
            if rest not in v.trades.index:
                raise ToolError(f"unknown trade {rest!r}")
            if v.trades.loc[rest, "desk"] != desk:
                return
            pos = list(v.desk_index(desk)).index(v.trades.index.get_loc(rest))
            ctx["q"][pos] = v.risk_quantities[v.trades.index.get_loc(rest)]
        elif kind == "positions":
            ctx["q"][:] = v.risk_quantities[v.desk_index(desk)]
        else:
            raise ToolError(
                f"unknown fix {fix!r}. Use field ids from check_market_data / reconcile_positions "
                "(spot:<UND>, vol_surface:<UND>, vol_node:<UND>:<T>:<M>, curve_pillar:<T>, curve:EUR, div_yield:<UND>, "
                "trade:<ID>), 'positions', 'all_market_data', 'previous_day' or 'previous_day:<field id>'"
            )

    def what_if_pnl(self, day: int, fixes: list[str], desk: str | None = None) -> dict:
        v = self.v
        d = v.check_day(day, min_day=2)
        desks = v.desks if desk is None else [desk]
        rows = []
        for dk in desks:
            idx = v.desk_index(dk)
            today = {"state": v.fo_states[d], "q": v.fo_quantities[d, idx].copy()}
            prev = {"state": v.fo_states[d - 1], "q": v.fo_quantities[d - 1, idx].copy()}
            touched_prev = False
            for raw in fixes:
                fix = raw.strip()
                if fix == "previous_day":
                    self._apply_fix(d - 1, "all_market_data", dk, prev)
                    self._apply_fix(d - 1, "positions", dk, prev)
                    touched_prev = True
                elif fix.startswith("previous_day:"):
                    self._apply_fix(d - 1, fix.removeprefix("previous_day:"), dk, prev)
                    touched_prev = True
                else:
                    self._apply_fix(d, fix, dk, today)
            official = float(v.hpl[dk].iloc[d])
            corrected = v.desk_hpl(
                d,
                dk,
                today["state"],
                today["q"],
                prev["state"] if touched_prev else None,
                prev["q"] if touched_prev else None,
            )
            explained = float(v.rtpl[dk].iloc[d])
            before, after = official - explained, corrected - explained
            red = 100.0 * (1.0 - abs(after) / abs(before)) if abs(before) > 1.0 else 0.0
            rows.append(
                {
                    "desk": dk,
                    "official_hpl_eur": _eur(official),
                    "corrected_hpl_eur": _eur(corrected),
                    "pnl_change_eur": _eur(corrected - official),
                    "explained_eur": _eur(explained),
                    "unexplained_before_eur": _eur(before),
                    "unexplained_after_eur": _eur(after),
                    "unexplained_reduction_pct": round(red, 1),
                }
            )
        return {
            "day": d,
            "date": v.date(d),
            "fixes": fixes,
            "desks": rows,
            "note": "corrected = desk HPL re-run with the fixed inputs (vendor-snapshot market data, risk-system "
            "positions). 'previous_day:<field>' restates yesterday's official close with that field "
            "corrected; 'previous_day' restates all of yesterday's market data and positions.",
        }

    # ------------------------------------------------------------------ context
    def get_market_moves(self, day: int) -> dict:
        v = self.v
        d = v.check_day(day)
        states = v.risk_states
        lo = max(1, d - 250)
        out_spots, out_vols = [], []
        stress = False
        for und in v.underlyings:
            series = np.array([s.spots[und] for s in states[lo - 1 : d + 1]])
            r = np.diff(np.log(series))
            sd = float(np.std(r[:-1])) if len(r) > 20 else float("nan")
            ret = float(series[-1] / series[-2] - 1.0)
            z = ret / sd if sd > 0 else None
            stress |= abs(ret) >= 0.04 or (z is not None and abs(z) >= 4)
            out_spots.append(
                {
                    "underlying": und,
                    "return_pct": round(ret * 100, 2),
                    "z_score_250d": None if z is None else round(z, 2),
                }
            )
            atm = np.array([s.surfaces[und].vol(1.0, 1.0) for s in states[lo - 1 : d + 1]]) * 100
            dv = np.diff(atm)
            sdv = float(np.std(dv[:-1])) if len(dv) > 20 else float("nan")
            zv = dv[-1] / sdv if sdv > 0 else None
            stress |= zv is not None and abs(zv) >= 4
            out_vols.append(
                {
                    "underlying": und,
                    "atm_1y_vol_pct": round(float(atm[-1]), 2),
                    "change_vol_pts": round(float(dv[-1]), 2),
                    "z_score_250d": None if zv is None else round(float(zv), 2),
                }
            )
        rates = []
        for t in (2.0, 10.0):
            z_series = np.array([s.curve.zero_rate(t) for s in states[lo - 1 : d + 1]]) * 1e4
            dz = np.diff(z_series)
            sdz = float(np.std(dz[:-1])) if len(dz) > 20 else float("nan")
            zz = dz[-1] / sdz if sdz > 0 else None
            stress |= zz is not None and abs(zz) >= 4
            rates.append(
                {
                    "tenor_years": t,
                    "zero_rate_pct": round(float(z_series[-1]) / 100, 4),
                    "change_bp": round(float(dz[-1]), 2),
                    "z_score_250d": None if zz is None else round(float(zz), 2),
                }
            )
        return {
            "day": d,
            "date": v.date(d),
            "source": "risk-system golden-source market data",
            "spots": out_spots,
            "atm_vols": out_vols,
            "rates": rates,
            "stress_day": bool(stress),
            "stress_rule": "any |z| >= 4 or an index move of 4% or more",
        }

    def get_explain_quality(self, desk: str | None = None) -> dict:
        v = self.v
        desks = v.desks if desk is None else [desk]
        for dk in desks:
            v.desk_index(dk)
        pla = v.pla[(v.pla.level == "L5_cross") & (v.pla.desk.astype(str).isin(desks))]
        lv = v.explain_levels[v.explain_levels.desk.astype(str).isin(desks)]
        return {
            "pla_test_L5_cross": [
                {
                    "desk": str(r.desk),
                    "hpl_source": r.hpl_source,
                    "spearman": round(float(r.spearman), 4),
                    "ks": round(float(r.ks), 4),
                    "zone": r.zone,
                }
                for r in pla.itertuples()
            ],
            "explain_levels": [
                {"desk": str(r.desk), "level": r.level, "unexplained_ratio": round(float(r.unexplained_ratio), 4)}
                for r in lv.itertuples()
            ],
            "note": "PLA on the last 250 days. Zones: green (spearman >= 0.80 and KS <= 0.09), red (spearman < 0.70 or KS > 0.12).",
        }

    # ------------------------------------------------------------------ registry
    def tools(self) -> list[Tool]:
        desk_enum = {"type": "string", "enum": list(self.v.desks)}
        obj = lambda props, req: {"type": "object", "properties": props, "required": req, "additionalProperties": False}  # noqa: E731
        return [
            Tool(
                "get_pnl_report",
                "Morning PnL report for one business day: per desk the official HPL, the risk-based explain by "
                "Greek, the unexplained PnL with a robust z-score, and the anomaly detector's alarm.",
                obj({"day": _day_arg()}, ["day"]),
                self.get_pnl_report,
            ),
            Tool(
                "list_alarms",
                "Days on which the PnL anomaly detector raised an alarm, over a window of at most 120 days.",
                obj({"start_day": _day_arg(), "end_day": _day_arg()}, ["start_day", "end_day"]),
                self.list_alarms,
            ),
            Tool(
                "drilldown_trades",
                "Trades contributing most to a desk's unexplained PnL on a day.",
                obj(
                    {"day": _day_arg(), "desk": desk_enum, "n": {"type": "integer", "minimum": 1, "maximum": 20}},
                    ["day", "desk"],
                ),
                self.drilldown_trades,
            ),
            Tool(
                "check_market_data",
                "Market-data control: compare the front-office market data of a day with an independent vendor "
                "snapshot (spots, every vol-surface node, every zero-curve pillar, dividend yields) and run the stale-data check "
                "(FO data unchanged since the previous day). Returns breaks ranked by size vs tolerance.",
                obj({"day": _day_arg()}, ["day"]),
                self.check_market_data,
            ),
            Tool(
                "reconcile_positions",
                "Position reconciliation: FO positions vs risk-system positions, trade by trade.",
                obj({"day": _day_arg(), "desk": desk_enum}, ["day"]),
                self.reconcile_positions,
            ),
            Tool(
                "what_if_pnl",
                "Hypothesis test: re-run the desk HPL of a day with corrected inputs and see how much of the "
                "unexplained PnL disappears. fixes: field ids from check_market_data / reconcile_positions "
                "(spot:<UND>, vol_surface:<UND>, vol_node:<UND>:<T>:<M>, curve_pillar:<T>, curve:EUR, div_yield:<UND>, trade:<ID>), "
                "or 'positions', 'all_market_data'. To test a reversal, 'previous_day:<field id>' restates yesterday's "
                "official close with that field corrected ('previous_day' alone restates all of yesterday's inputs).",
                obj(
                    {
                        "day": _day_arg(),
                        "fixes": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 4},
                        "desk": desk_enum,
                    },
                    ["day", "fixes"],
                ),
                self.what_if_pnl,
            ),
            Tool(
                "get_market_moves",
                "Market moves of a day (index returns, ATM vol changes, rate changes) with z-scores "
                "vs the last 250 days, and a stress-day flag.",
                obj({"day": _day_arg()}, ["day"]),
                self.get_market_moves,
            ),
            Tool(
                "get_explain_quality",
                "FRTB PLA test (Spearman, KS, zone) and explain quality of a desk.",
                obj({"desk": desk_enum}, []),
                self.get_explain_quality,
            ),
        ]
