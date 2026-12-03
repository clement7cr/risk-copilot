"""Configuration of the copilot: which engines to run, control tolerances, guardrail limits."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class IPVConfig:
    """Independent price verification (IPV) snapshot used by the market-data control.

    The front-office (FO) feed is compared with a second vendor snapshot. The second vendor
    sees the same market as the risk system's golden source, plus small benign differences
    (different snapshot time, bid/ask vs mid). The tolerances decide what the control flags.
    """

    spot_noise_bp: float = 1.0  # relative noise on index closes, basis points
    vol_noise_pts: float = 0.10  # noise on each vol node, vol points
    rate_noise_bp: float = 0.20  # noise on each zero-curve pillar, basis points
    div_noise_bp: float = 0.50  # noise on dividend yields, basis points
    spot_tol_bp: float = 2.0
    vol_tol_pts: float = 0.25
    rate_tol_bp: float = 0.50
    div_tol_bp: float = 2.0
    max_breaks_listed: int = 12


@dataclass(frozen=True)
class CopilotConfig:
    pnl_seed: int = 100  # seed of the PnL engine run (book, market, incidents)
    pnl_days: int = 500
    market_data: str | None = None  # LSEG export for the PnL engine (real-market mode)
    market_start: str | None = None
    capital_source: str = "shared_book"  # "shared_book": capital of the PnL engine's book; "frtb_demo": the FRTB-SA engine's own demo book
    capital_seed: int = 7  # seed of the FRTB-SA engine run (frtb_demo)
    capital_optimiser_steps: int = 8000
    with_capital: bool = True
    materiality_eur: float = 100_000.0
    holdout_per_type: int = 0  # incidents of types unknown to the SOP, injected per type (generalisation test)
    ipv: IPVConfig = field(default_factory=IPVConfig)
    cache_dir: str = ".cache/risk-copilot"

    def key(self, part: str) -> str:
        fields = {
            "pnl": ("pnl_seed", "pnl_days", "market_data", "market_start"),
            "capital": ("capital_seed", "capital_optimiser_steps"),
            "capital_shared": ("pnl_seed", "pnl_days", "market_data", "market_start", "capital_optimiser_steps"),
        }[part]
        payload = {"part": part, "version": 1, **{f: getattr(self, f) for f in fields}}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def cache_path(self, part: str) -> Path:
        return Path(self.cache_dir) / f"{part}-{self.key(part)}.pkl"


@dataclass(frozen=True)
class AgentLimits:
    max_steps: int = 24  # model turns per task
    max_tool_calls: int = 40
    max_repairs: int = 2  # times a rejected answer is sent back to the model
    max_output_tokens: int = 4096
    small_int_whitelist: int = 10  # integers |n| <= this need no source (counting words)
