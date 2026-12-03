"""The regulatory-capital side, from one run of the FRTB-SA engine (`frtb_sa.pipeline.run`).

The engine is JAX-based and slow to rebuild (about two minutes with the hedge optimiser), so
the run is converted once into a plain-data snapshot that pickles: daily capital, the
integrated-gradients explain of every day-on-day change, the Euler allocation of every day
and the capital-optimal hedge of the last day.

The capital run has its own (shorter) history. It is mapped onto the last days of the PnL
calendar so that both engines answer for the same business dates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CapitalView:
    n_days: int  # number of capital days (P2 days 0..n_days-1)
    offset: int  # common-calendar day = offset + capital day
    daily: pd.DataFrame  # per capital day: capital, binding scenario, charge per risk type, effects
    explains: dict[int, dict]  # capital day -> position / market / jump, by risk type, by trade
    euler_trades: dict[int, pd.Series]  # capital day -> Euler contribution per trade
    euler_types: dict[int, pd.Series]
    trade_info: pd.DataFrame  # trade_id -> desk, kind, description, booked_day
    book_ids: dict[int, list[str]]
    hedges: pd.DataFrame
    hedge_summary: dict
    risk_types: list[str]

    def to_capital_day(self, day: int) -> int:
        k = int(day) - self.offset
        if not 0 <= k < self.n_days:
            raise ValueError(
                f"capital history covers days {self.offset} to {self.offset + self.n_days - 1}; got day {day}"
            )
        return k


@dataclass
class CapitalTruth:
    big_trade_capital_day: int
    big_trade_id: str
    offset: int = 0

    @property
    def big_trade_day(self) -> int:  # common calendar
        return self.offset + self.big_trade_capital_day


def build_capital_view(run, offset: int) -> tuple[CapitalView, CapitalTruth]:
    from frtb_sa.attribution.euler import by_risk_type, trade_contributions
    from frtb_sa.capital.inputs import net_vector, trade_matrix

    engine, universe = run.engine, run.universe
    n = len(run.sens)
    euler_trades, euler_types = {}, {}
    for d in range(n):
        tx, ids = trade_matrix(run.sens[d], universe)
        euler_trades[d] = trade_contributions(engine, tx, ids).astype(float)
        euler_types[d] = by_risk_type(engine, net_vector(run.sens[d], universe)).astype(float)

    explains = {}
    for d, ex in run.explains.items():
        explains[int(d)] = {
            "capital_before": float(ex.capital_before),
            "capital_after": float(ex.capital_after),
            "position_effect": float(ex.position_effect),
            "market_effect": float(ex.market_effect),
            "formula_jump": float(ex.formula_jump),
            "by_risk_type": ex.by_risk_type.astype(float),
            "by_trade": ex.by_trade.astype(float),
        }

    info = {}
    for b in run.books:
        for t in b.trades:
            info[t.trade_id] = {
                "desk": t.desk,
                "kind": t.kind,
                "description": t.description,
                "booked_day": t.booked_day,
            }
    trade_info = pd.DataFrame.from_dict(info, orient="index").rename_axis("trade_id")

    hr = run.hedge_result
    view = CapitalView(
        n_days=n,
        offset=int(offset),
        daily=run.daily.reset_index(drop=True),
        explains=explains,
        euler_trades=euler_trades,
        euler_types=euler_types,
        trade_info=trade_info,
        book_ids={d: [t.trade_id for t in b.trades] for d, b in enumerate(run.books)},
        hedges=run.hedges.copy(),
        hedge_summary={
            "capital_before": float(hr.capital_before),
            "capital_after_optimal": float(hr.capital_after),
            "capital_after_naive": float(run.naive_capital),
            "transaction_cost": float(hr.transaction_cost),
            "hurdle_rate": float(run.config.hurdle_rate),
        },
        risk_types=[c for c in run.daily.columns if c.startswith(("GIRR", "EQ_", "FX", "CSR", "COMM"))],
    )
    truth = CapitalTruth(int(run.config.big_trade_day), str(run.big_trade_id), int(offset))
    return view, truth


def summarize_series(s: pd.Series, n: int) -> list[dict]:
    top = s.reindex(s.abs().sort_values(ascending=False).index).head(n)
    return [{"id": str(k), "value_eur": round(float(v))} for k, v in top.items() if np.isfinite(v)]
