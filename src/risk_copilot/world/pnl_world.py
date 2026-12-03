"""The PnL side of the bank, as an analyst sees it.

Built from one run of the PnL engine (`pnl_explain.run_pipeline`). The run produces two
kinds of information:

* data a PnL analyst can actually look at: front-office (FO) PnL and positions, risk-system
  explain, market data of both systems, the anomaly detector's alarms;
* the ground truth of the simulation: which incident was injected where.

They are split into `AnalystView` (given to the tools, hence to the agent) and `GroundTruth`
(given only to the evaluation). The agent cannot read the labels, by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pnl_explain.config import CURVE_PILLARS, VOL_EXPIRIES, VOL_MONEYNESS
from pnl_explain.market import MarketState
from pnl_explain.market.curves import ZeroCurve
from pnl_explain.market.vol_surface import VolSurface
from pnl_explain.pipeline import PipelineResult
from pnl_explain.reporting.report import OURS

from ..config import IPVConfig

PILLARS = tuple(float(p) for p in CURVE_PILLARS)
EXPIRIES = tuple(float(e) for e in VOL_EXPIRIES)
MONEYNESS = tuple(float(m) for m in VOL_MONEYNESS)


def node_id(und: str, j: int, k: int) -> str:
    return f"vol_node:{und}:{EXPIRIES[j]:g}:{MONEYNESS[k]:g}"


def pillar_id(k: int) -> str:
    return f"curve_pillar:{PILLARS[k]:g}"


@dataclass
class GroundTruth:
    """What really happened. Only the evaluation reads this."""

    labels: pd.DataFrame  # per day: is_incident_day, is_reversal_day, incident_type, incident_id
    incidents: pd.DataFrame  # incident_id -> day, type, target, detail
    break_size: pd.Series  # per day: largest desk-level FO PnL error, EUR
    desk_break: pd.DataFrame  # per day x desk
    market_event_days: list[int]
    holdout: pd.DataFrame | None = None  # incidents of types unknown to the SOP (see holdout.py)


@dataclass
class AnalystView:
    """Everything the tools may read."""

    dates: pd.DatetimeIndex
    desks: list[str]
    underlyings: list[str]
    first_eval_day: int
    materiality_eur: float
    hpl: pd.DataFrame  # official FO hypothetical PnL per desk
    rtpl: pd.DataFrame  # risk-system explained PnL per desk
    unexplained: pd.DataFrame
    components: pd.DataFrame  # (desk, component) columns
    per_trade_unexplained: pd.DataFrame
    alarm_ratio: pd.Series  # detector score / threshold; > 1 means alarm
    detector_name: str
    trades: pd.DataFrame  # trade_id -> desk, instrument, maturity_time, quantity (risk system)
    fo_quantities: np.ndarray  # (D, N)
    risk_quantities: np.ndarray  # (N,)
    fo_states: list[MarketState]
    risk_states: list[MarketState]
    pla: pd.DataFrame
    explain_levels: pd.DataFrame
    ipv_cfg: IPVConfig
    ipv_seed: int
    _book: object = field(repr=False, default=None)
    _fo_price_cache: dict = field(repr=False, default_factory=dict)
    _ipv_cache: dict = field(repr=False, default_factory=dict)

    # ------------------------------------------------------------------ basic accessors
    @property
    def n_days(self) -> int:
        return len(self.dates)

    def date(self, day: int) -> str:
        return str(self.dates[day].date())

    def check_day(self, day: int, min_day: int = 1) -> int:
        day = int(day)
        if not min_day <= day < self.n_days:
            raise ValueError(f"day must be between {min_day} and {self.n_days - 1}, got {day}")
        return day

    def desk_index(self, desk: str) -> np.ndarray:
        if desk not in self.desks:
            raise ValueError(f"unknown desk {desk!r}; desks are {self.desks}")
        return np.flatnonzero(self.trades["desk"].to_numpy() == desk)

    # ------------------------------------------------------------------ IPV snapshot
    def ipv_state(self, day: int) -> MarketState:
        """Second-vendor snapshot: golden-source market plus small benign differences."""
        day = int(day)
        if day not in self._ipv_cache:
            self._ipv_cache[day] = _ipv_snapshot(self.risk_states[day], self.ipv_seed, day, self.ipv_cfg)
        return self._ipv_cache[day]

    # ------------------------------------------------------------------ pricing
    def _prices(self, state: MarketState, idx: np.ndarray) -> np.ndarray:
        trades = self._book.trades  # type: ignore[attr-defined]
        return np.array([trades[i].instrument.price(state) for i in idx])

    def _cash(self, day: int, idx: np.ndarray) -> np.ndarray:
        trades = self._book.trades  # type: ignore[attr-defined]
        t0, t1 = self.risk_states[day - 1].time, self.risk_states[day].time
        return np.array([trades[i].instrument.cashflow(t0, t1) for i in idx])

    def fo_prices(self, day: int, idx: np.ndarray) -> np.ndarray:
        key = (day, tuple(idx))
        if key not in self._fo_price_cache:
            self._fo_price_cache[key] = self._prices(self.fo_states[day], idx)
        return self._fo_price_cache[key]

    def desk_hpl(
        self,
        day: int,
        desk: str,
        state_today: MarketState | None = None,
        q_today: np.ndarray | None = None,
        state_prev: MarketState | None = None,
        q_prev: np.ndarray | None = None,
    ) -> float:
        """Desk HPL of `day`; defaults reproduce the official FO number exactly."""
        idx = self.desk_index(desk)
        p1 = self.fo_prices(day, idx) if state_today is None else self._prices(state_today, idx)
        p0 = self.fo_prices(day - 1, idx) if state_prev is None else self._prices(state_prev, idx)
        q1 = self.fo_quantities[day, idx] if q_today is None else q_today
        q0 = self.fo_quantities[day - 1, idx] if q_prev is None else q_prev
        return float(np.sum(q1 * p1 - q0 * p0 + q0 * self._cash(day, idx)))


def _ipv_snapshot(risk_state: MarketState, seed: int, day: int, cfg: IPVConfig) -> MarketState:
    rng = np.random.default_rng([seed, day, 7919])
    spots = {k: v * (1.0 + cfg.spot_noise_bp * 1e-4 * rng.standard_normal()) for k, v in risk_state.spots.items()}
    surfaces = {}
    for und, s in risk_state.surfaces.items():
        noise = cfg.vol_noise_pts * 1e-2 * rng.standard_normal(s.vols.shape)
        surfaces[und] = VolSurface(s.expiries, s.moneyness, s.vols + noise)
    c = risk_state.curve
    curve = ZeroCurve(c.pillars, c.zero_rates + cfg.rate_noise_bp * 1e-4 * rng.standard_normal(c.zero_rates.shape))
    divs = {k: v + cfg.div_noise_bp * 1e-4 * rng.standard_normal() for k, v in risk_state.dividend_yields.items()}
    return MarketState(risk_state.day, risk_state.time, spots, divs, curve, surfaces)


@dataclass
class PnLWorld:
    view: AnalystView
    truth: GroundTruth
    result: PipelineResult = field(repr=False)


def build_pnl_world(res: PipelineResult, ipv_cfg: IPVConfig, materiality_eur: float) -> PnLWorld:
    book = res.book
    trades = pd.DataFrame(
        {
            "desk": [t.desk for t in book.trades],
            "instrument": [t.instrument.description for t in book.trades],
            "maturity_time": [float(t.instrument.maturity) for t in book.trades],
            "quantity": [float(t.quantity) for t in book.trades],
        },
        index=pd.Index(book.trade_ids, name="trade_id"),
    )
    view = AnalystView(
        dates=res.dates,
        desks=[str(d) for d in res.hpl_prod.columns],
        underlyings=list(res.market.states[0].spots),
        first_eval_day=res.config.detection.initial_train_days,
        materiality_eur=materiality_eur,
        hpl=res.hpl_prod.rename(columns=str),
        rtpl=res.rtpl.rename(columns=str),
        unexplained=res.unexplained_prod.rename(columns=str),
        components=res.explain_components,
        per_trade_unexplained=res.per_trade_unexplained,
        alarm_ratio=pd.Series(res.ratios[OURS].to_numpy(), index=range(len(res.dates))),
        detector_name=OURS,
        trades=trades,
        fo_quantities=np.asarray(res.fo.quantities, dtype=float),
        risk_quantities=trades["quantity"].to_numpy(),
        fo_states=list(res.fo.states),
        risk_states=list(res.market.states),
        pla=res.pla,
        explain_levels=res.explain_levels,
        ipv_cfg=ipv_cfg,
        ipv_seed=int(res.config.seed),
        _book=book,
    )
    truth = GroundTruth(
        labels=res.fo.labels.copy(),
        incidents=res.fo.incidents_frame(),
        break_size=res.break_size.copy(),
        desk_break=res.desk_break.rename(columns=str).reset_index(drop=True),
        market_event_days=list(res.market.market_event_days),
    )
    return PnLWorld(view=view, truth=truth, result=res)
