"""One book, two engines: the FRTB-SA capital of the book whose PnL is explained.

The PnL engine (pnl-explain-engine) and the capital engine (frtb-sa-engine) were built with
their own simulated books. This bridge computes the regulatory capital of the PnL engine's
book, so that the copilot talks about a single book: the trades whose PnL is explained are
the trades that consume capital, and a position break in the front-office feed has a
capital impact as well as a PnL impact.

MAR21 sensitivities of every trade are obtained by bump-and-reprice with the PnL engine's own
pricers, on the risk system's (golden-source) market data of each day, and written in the
capital engine's CRIF-like format:

==========  ==================================================================================
GIRR_DELTA  dV/dr for a 1bp move of each zero-curve pillar (central difference). The PnL
            engine has a 7y pillar that is not a MAR21 vertex: its sensitivity is split
            linearly between the 5y (60%) and 10y (40%) vertices.
EQ_DELTA    dV/dS x S (central difference, 1% bump); SX5E and CAC in bucket 12.
EQ_VEGA     dV/dsigma x sigma per expiry row of the vol surface, mapped linearly onto the MAR21
            option-maturity vertices (0.5, 1, 3, 5, 10 years).
EQ_CURV     options only: CVR = -(V(S(1 +- RW)) - V -+ RW x delta), RW = 15% (bucket 12).
GIRR_CURV   options only: CVR for a parallel shift of +-1.7% of the curve.
==========  ==================================================================================

The capital engine then gives, every day: the capital, its Euler allocation by trade and by
risk type, the integrated-gradients explain of the day-on-day change, and the capital of the
book as the front office sees it (FO positions) to measure the capital impact of a position
break. A capital-optimal hedge is proposed on the last day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pnl_explain.instruments.products import EuropeanOption, IndexForward, InterestRateSwap
from pnl_explain.market.vol_surface import VolSurface

from .capital_world import CapitalView
from .pnl_world import PILLARS, AnalystView

MAR21_TENORS = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0)
VEGA_VERTICES = (0.5, 1.0, 3.0, 5.0, 10.0)
EQ_BUCKET = "12"  # large-cap advanced-economy indices


def _tenor_weights(t: float, grid: tuple[float, ...]) -> dict[float, float]:
    """Linear split of a point onto a grid (flat outside)."""
    if t <= grid[0]:
        return {grid[0]: 1.0}
    if t >= grid[-1]:
        return {grid[-1]: 1.0}
    hi = next(i for i, g in enumerate(grid) if g >= t)
    lo = hi - 1
    if abs(grid[hi] - t) < 1e-12:
        return {grid[hi]: 1.0}
    w = (grid[hi] - t) / (grid[hi] - grid[lo])
    return {grid[lo]: w, grid[hi]: 1.0 - w}


def _fmt(x: float) -> str:
    return f"{x:g}"


def book_sensitivities(trades: list, quantities: np.ndarray, state, reg) -> pd.DataFrame:
    """CRIF rows (TradeID, RiskType, Qualifier, Bucket, Label1, Label2, Amount) of a book."""
    from frtb_sa.regulation.params import EQ_SPOT_RW

    n = len(trades)
    q = np.asarray(quantities, dtype=float)

    def values(st) -> np.ndarray:
        return q * np.array([t.instrument.price(st) for t in trades])

    v0 = values(state)
    is_opt = np.array([isinstance(t.instrument, EuropeanOption) for t in trades])
    rows: list[tuple] = []
    tid = [t.trade_id for t in trades]

    # GIRR delta per pillar, mapped to MAR21 tenors
    dvdr = np.zeros((n, len(PILLARS)))
    for k in range(len(PILLARS)):
        up = values(state.with_curve(state.curve.bumped_pillar(k, 1e-4)))
        dn = values(state.with_curve(state.curve.bumped_pillar(k, -1e-4)))
        dvdr[:, k] = (up - dn) / 2e-4
    girr = np.zeros((n, len(MAR21_TENORS)))
    for k, p in enumerate(PILLARS):
        for t, w in _tenor_weights(p, MAR21_TENORS).items():
            girr[:, MAR21_TENORS.index(t)] += w * dvdr[:, k]
    for i in range(n):
        for k, t in enumerate(MAR21_TENORS):
            if abs(girr[i, k]) * 1e-4 > 1e-6:
                rows.append((tid[i], "GIRR_DELTA", "EUR", "EUR", _fmt(t), "", girr[i, k]))

    rw_eq = EQ_SPOT_RW[int(EQ_BUCKET)]
    rw_ir = reg.girr_curvature_rw("EUR")
    unds = list(state.spots)
    eq_delta = {}
    for und in unds:
        s = state.spots[und]
        up = values(state.with_spot(und, s * 1.01))
        dn = values(state.with_spot(und, s * 0.99))
        delta = (up - dn) / 0.02
        eq_delta[und] = delta
        for i in np.flatnonzero(np.abs(delta) > 1e-6):
            rows.append((tid[i], "EQ_DELTA", und, EQ_BUCKET, "", "", delta[i]))
        # vega by expiry row
        surf = state.surfaces[und]
        atm = surf.atm_vols()
        vega = np.zeros((n, len(VEGA_VERTICES)))
        for j, e in enumerate(surf.expiries):
            bump = np.zeros_like(surf.vols)
            bump[j, :] = 0.01
            vu = values(state.with_surface(und, VolSurface(surf.expiries, surf.moneyness, surf.vols + bump)))
            vd = values(state.with_surface(und, VolSurface(surf.expiries, surf.moneyness, surf.vols - bump)))
            amt = (vu - vd) / 0.02 * atm[j]
            for t, w in _tenor_weights(float(e), VEGA_VERTICES).items():
                vega[:, VEGA_VERTICES.index(t)] += w * amt
        for i in range(n):
            for k, t in enumerate(VEGA_VERTICES):
                if abs(vega[i, k]) > 1e-6:
                    rows.append((tid[i], "EQ_VEGA", und, EQ_BUCKET, _fmt(t), "", vega[i, k]))
        # equity curvature, options only
        opt = is_opt & (np.abs(delta) > 1e-6)
        if opt.any():
            vu = values(state.with_spot(und, s * (1 + rw_eq)))
            vd = values(state.with_spot(und, s * (1 - rw_eq)))
            for i in np.flatnonzero(opt):
                rows.append((tid[i], "EQ_CURV", und, EQ_BUCKET, "UP", "", -(vu[i] - v0[i] - rw_eq * delta[i])))
                rows.append((tid[i], "EQ_CURV", und, EQ_BUCKET, "DOWN", "", -(vd[i] - v0[i] + rw_eq * delta[i])))
    # GIRR curvature, options only
    s_ir = girr.sum(axis=1)
    if is_opt.any():
        vu = values(state.with_curve(state.curve.bumped_parallel(rw_ir)))
        vd = values(state.with_curve(state.curve.bumped_parallel(-rw_ir)))
        for i in np.flatnonzero(is_opt & (np.abs(s_ir) > 1e-6)):
            rows.append((tid[i], "GIRR_CURV", "EUR", "EUR", "UP", "", -(vu[i] - v0[i] - rw_ir * s_ir[i])))
            rows.append((tid[i], "GIRR_CURV", "EUR", "EUR", "DOWN", "", -(vd[i] - v0[i] + rw_ir * s_ir[i])))
    return pd.DataFrame(rows, columns=["TradeID", "RiskType", "Qualifier", "Bucket", "Label1", "Label2", "Amount"])


def _hedge_candidates(view: AnalystView, state) -> list:
    """Forwards and 1y ATM puts on each index, EUR receiver swaps at par (2y, 5y, 10y, 30y)."""
    from pnl_explain.portfolio.book import Trade

    out = []
    now = state.time
    for und, s in state.spots.items():
        r = float(state.curve.zero_rate(1.0))
        fwd = s * np.exp((r - state.dividend_yields[und]) * 1.0)
        out.append(Trade(f"HEDGE-{und}-FWD1Y", IndexForward(und, round(float(fwd), 1), now + 1.0), 1.0))
        out.append(Trade(f"HEDGE-{und}-PUT1Y", EuropeanOption(und, round(float(s), 0), now + 1.0, False), 1.0))
    for ten in (2.0, 5.0, 10.0, 30.0):
        times = now + np.arange(1, int(ten) + 1, dtype=float)
        df = np.array([float(state.curve.discount(t - now)) for t in times])
        par = (1.0 - df[-1]) / df.sum()
        out.append(Trade(f"HEDGE-EUR-IRS{int(ten)}Y", InterestRateSwap(now + ten, round(float(par), 6), True), 1e6))
    return out


def _hedge_cost(trade, state) -> float:
    inst, now = trade.instrument, state.time
    if isinstance(inst, InterestRateSwap):
        return trade.quantity * 0.25e-4 * (inst.maturity - now) * 0.9
    if isinstance(inst, IndexForward):
        return 2e-4 * state.spots[inst.underlying] * inst.multiplier
    s = state.surfaces[inst.underlying]
    bumped = VolSurface(s.expiries, s.moneyness, s.vols + 0.005)
    return abs(inst.price(state.with_surface(inst.underlying, bumped)) - inst.price(state))


def build_shared_capital(view: AnalystView, steps: int = 3000, verbose: bool = False) -> CapitalView:
    from frtb_sa.attribution.euler import by_risk_type, trade_contributions
    from frtb_sa.attribution.explain import explain_day
    from frtb_sa.attribution.optimizer import naive_hedges, optimise_hedges
    from frtb_sa.capital.engine import CapitalEngine
    from frtb_sa.capital.inputs import keys_of, trade_matrix
    from frtb_sa.capital.structure import build_universe
    from frtb_sa.regulation.params import RegulatoryConfig

    reg = RegulatoryConfig()
    trades = view._book.trades  # type: ignore[attr-defined]
    n_days = view.n_days
    sens = []
    for d in range(n_days):
        sens.append(book_sensitivities(trades, view.risk_quantities, view.risk_states[d], reg))
        if verbose and d % 100 == 0:
            print(f"[shared capital] sensitivities day {d}/{n_days}", flush=True)
    last = view.risk_states[-1]
    hedges = _hedge_candidates(view, last)
    hedge_sens = book_sensitivities(hedges, np.array([h.quantity for h in hedges]), last, reg)
    keys = set(keys_of(hedge_sens))
    for s in sens:
        keys.update(keys_of(s))
    universe = build_universe(sorted(keys), reg)
    engine = CapitalEngine(universe)

    ratio = np.divide(
        view.fo_quantities, view.risk_quantities, out=np.ones_like(view.fo_quantities), where=view.risk_quantities != 0
    )
    rows, explains, euler_trades, euler_types = [], {}, {}, {}
    risk_types = ["GIRR_DELTA", "GIRR_VEGA", "GIRR_CURV", "EQ_DELTA", "EQ_VEGA", "EQ_CURV", "FX_DELTA"]
    tx_prev, ids_prev, x_prev = None, None, None
    id_pos = {t: i for i, t in enumerate(view.trades.index)}
    for d in range(n_days):
        tx, ids = trade_matrix(sens[d], universe)
        x = tx.sum(axis=0)
        bd = engine.breakdown(x)
        fo_scale = np.array([ratio[d, id_pos[t]] for t in ids])
        row = {
            "capital": bd["capital"],
            "binding_scenario": bd["binding_scenario"],
            "n_trades": len(trades),
            "capital_fo_positions": float(engine.capital(fo_scale @ tx)),
        }
        row.update({rt: bd["by_scenario"][bd["binding_scenario"]].get(rt, 0.0) for rt in risk_types})
        if d > 0:
            ex = explain_day(engine, x_prev, x_prev, x, tx_prev, tx_prev, ids_prev, ids_prev)
            explains[d] = {
                "capital_before": float(ex.capital_before),
                "capital_after": float(ex.capital_after),
                "position_effect": float(ex.position_effect),
                "market_effect": float(ex.market_effect),
                "formula_jump": float(ex.formula_jump),
                "by_risk_type": ex.by_risk_type.astype(float),
                "by_trade": ex.by_trade.astype(float),
            }
            row.update(position_effect=ex.position_effect, market_effect=ex.market_effect, formula_jump=ex.formula_jump)
        euler_trades[d] = trade_contributions(engine, tx, ids).astype(float)
        euler_types[d] = by_risk_type(engine, x).astype(float)
        rows.append(row)
        tx_prev, ids_prev, x_prev = tx, ids, x
        if verbose and d % 100 == 0:
            print(f"[shared capital] capital day {d}/{n_days}", flush=True)

    hx, hids = trade_matrix(hedge_sens, universe)
    order = [hids.index(h.trade_id) for h in hedges]
    hx = hx[order]
    costs = np.array([_hedge_cost(h, last) for h in hedges])
    scale = np.array([1.0 if isinstance(h.instrument, InterestRateSwap) else 100.0 for h in hedges])
    slots = universe.slot_keys
    targets = []
    for j, h in enumerate(hedges):  # classic hedges: index delta with forwards, EUR DV01 with the 10y swap
        if isinstance(h.instrument, IndexForward):
            targets.append(
                (j, np.array([k.risk_type == "EQ_DELTA" and k.qualifier == h.instrument.underlying for k in slots]))
            )
        elif isinstance(h.instrument, InterestRateSwap) and h.trade_id.endswith("IRS10Y"):
            targets.append((j, np.array([k.risk_type == "GIRR_DELTA" for k in slots])))
    h_naive = naive_hedges(x_prev, hx, targets)
    naive_capital = float(engine.capital(x_prev + h_naive @ hx))
    res = optimise_hedges(engine, x_prev, hx, costs, hurdle=0.10, steps=steps, scale=scale)
    names = {
        InterestRateSwap: "EUR IRS receive fixed {t:g}y at par",
        IndexForward: "{u} forward 1y",
        EuropeanOption: "{u} put 1y ATM",
    }
    hedge_tab = pd.DataFrame(
        {
            "instrument": [
                names[type(h.instrument)].format(
                    u=getattr(h.instrument, "underlying", ""), t=round(h.instrument.maturity - last.time)
                )
                for h in hedges
            ],
            "unit": ["1m notional" if isinstance(h.instrument, InterestRateSwap) else "1 contract" for h in hedges],
            "naive_amount": h_naive,
            "optimal_amount": res.amounts,
            "unit_cost_eur": costs,
        }
    )
    info = view.trades[["desk", "instrument"]].rename(columns={"instrument": "description"}).copy()
    info["kind"] = [type(t.instrument).__name__ for t in trades]
    info["booked_day"] = 0
    return CapitalView(
        n_days=n_days,
        offset=0,
        daily=pd.DataFrame(rows),
        explains=explains,
        euler_trades=euler_trades,
        euler_types=euler_types,
        trade_info=info,
        book_ids={d: list(view.trades.index) for d in range(n_days)},
        hedges=hedge_tab,
        hedge_summary={
            "capital_before": float(res.capital_before),
            "capital_after_optimal": float(res.capital_after),
            "capital_after_naive": naive_capital,
            "transaction_cost": float(res.transaction_cost),
            "hurdle_rate": 0.10,
        },
        risk_types=risk_types,
    )
