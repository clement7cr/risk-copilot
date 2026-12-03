"""Hold-out incidents: types the deterministic SOP was never written for.

The PnL engine injects 6 incident types, and the SOP (agent/playbook.py) encodes how to find
each of them. To measure whether an agent *generalises*, the copilot injects three further
types on clean days of the evaluation window:

=====================  ===============================================================
dividend_yield_error   wrong dividend yield of an index in the FO feed
stale_curve            the whole EUR zero curve not refreshed (yesterday's curve)
vol_surface_shift      a whole vol surface shifted by a few vol points (wrong snapshot)
=====================  ===============================================================

The controls can see them (the market-data check compares dividend yields, the stale check
covers the curve, the surface summary shows a surface-wide break), but nothing in the SOP's
decision tree looks for them. As for the engine's incidents, the FO feed is corrected the
next day, so each one also creates a reversal.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from pnl_explain.market.vol_surface import VolSurface

from .pnl_world import PnLWorld

HOLDOUT_TYPES = ("dividend_yield_error", "stale_curve", "vol_surface_shift")


def _trade_hpl(view, day: int) -> np.ndarray:
    idx = np.arange(len(view.trades))
    p1 = view._prices(view.fo_states[day], idx)
    p0 = view._prices(view.fo_states[day - 1], idx)
    q1, q0 = view.fo_quantities[day], view.fo_quantities[day - 1]
    return q1 * p1 - q0 * p0 + q0 * view._cash(day, idx)


def _choose_days(world: PnLWorld, n: int, rng: np.random.Generator) -> list[int]:
    v, lab = world.view, world.truth.labels
    busy = set(np.flatnonzero(lab["label"].to_numpy() | lab["is_market_event"].to_numpy()))
    cands = [d for d in range(v.first_eval_day + 1, v.n_days - 2) if not any(d + k in busy for k in (-2, -1, 0, 1, 2))]
    rng.shuffle(cands)
    chosen: list[int] = []
    for d in cands:
        if all(abs(d - c) >= 4 for c in chosen):
            chosen.append(d)
        if len(chosen) == n:
            break
    return sorted(chosen)


def inject_holdout(world: PnLWorld, n_per_type: int, seed: int) -> pd.DataFrame:
    v = world.view
    rng = np.random.default_rng([seed, 424242])
    days = _choose_days(world, n_per_type * len(HOLDOUT_TYPES), rng)
    types = [HOLDOUT_TYPES[i % len(HOLDOUT_TYPES)] for i in range(len(days))]
    rng.shuffle(types)
    trade_desk = v.trades["desk"].to_numpy()
    rows = []
    for k, (d, kind) in enumerate(zip(days, types, strict=True)):
        old = {dd: _trade_hpl(v, dd) for dd in (d, d + 1)}
        st = v.fo_states[d]
        und = v.underlyings[int(rng.integers(len(v.underlyings)))]
        if kind == "dividend_yield_error":
            err = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.008, 0.02))
            divs = dict(st.dividend_yields)
            divs[und] = divs[und] + err
            v.fo_states[d] = replace(st, dividend_yields=divs)
            field, detail = f"div_yield:{und}", f"dividend yield off by {err * 1e4:+.0f} bp"
        elif kind == "stale_curve":
            v.fo_states[d] = st.with_curve(v.fo_states[d - 1].curve)
            field, detail = "curve:EUR", "EUR zero curve not refreshed"
        else:
            shift = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.015, 0.04))
            s = st.surfaces[und]
            v.fo_states[d] = st.with_surface(und, VolSurface(s.expiries, s.moneyness, s.vols + shift))
            field, detail = f"vol_surface:{und}", f"whole surface shifted by {shift * 100:+.1f} vol pts"
        for key in [key for key in v._fo_price_cache if key[0] == d]:
            del v._fo_price_cache[key]
        breaks = {}
        for dd in (d, d + 1):
            new = _trade_hpl(v, dd)
            explain_trade = old[dd] - v.per_trade_unexplained.iloc[dd].to_numpy()
            v.per_trade_unexplained.iloc[dd] = new - explain_trade
            for desk in v.desks:
                m = trade_desk == desk
                v.hpl.loc[v.hpl.index[dd], desk] = float(new[m].sum())
                v.unexplained.loc[v.unexplained.index[dd], desk] = float(new[m].sum()) - float(v.rtpl[desk].iloc[dd])
            breaks[dd] = {desk: float(abs((new - old[dd])[trade_desk == desk].sum())) for desk in v.desks}
            v.alarm_ratio.iloc[dd] = np.nan  # the PnL engine's detector did not see these days
        rows.append(
            {
                "holdout_id": k + 1,
                "day": d,
                "type": kind,
                "field": field,
                "detail": detail,
                "desk": max(breaks[d], key=breaks[d].get),
                "break_eur": max(breaks[d].values()),
                "reversal_desk": max(breaks[d + 1], key=breaks[d + 1].get),
                "reversal_break_eur": max(breaks[d + 1].values()),
            }
        )
    return pd.DataFrame(rows)
