"""Load (and cache) the two engines' runs as one `World`."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, replace

from ..config import CopilotConfig
from .capital_world import CapitalTruth, CapitalView, build_capital_view
from .pnl_world import AnalystView, GroundTruth, PnLWorld, build_pnl_world


@dataclass
class World:
    config: CopilotConfig
    pnl: PnLWorld
    capital: CapitalView | None
    capital_truth: CapitalTruth | None

    @property
    def view(self) -> AnalystView:
        return self.pnl.view

    @property
    def truth(self) -> GroundTruth:
        return self.pnl.truth


def _load_or_build(cfg: CopilotConfig, part: str, builder, verbose: bool):
    path = cfg.cache_path(part)
    if path.exists():
        with path.open("rb") as fh:
            return pickle.load(fh)
    if verbose:
        print(f"[world] building {part} (cached afterwards in {path})", flush=True)
    obj = builder()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(obj, fh)
    return obj


def _pnl_result(cfg: CopilotConfig):
    from pnl_explain.config import RunConfig
    from pnl_explain.pipeline import run_pipeline

    run_cfg = RunConfig(seed=cfg.pnl_seed, market_data=cfg.market_data, market_start=cfg.market_start)
    run_cfg = replace(run_cfg, simulation=replace(run_cfg.simulation, n_days=cfg.pnl_days))
    return run_pipeline(run_cfg)


def _capital_run(cfg: CopilotConfig, offset: int):
    from frtb_sa.pipeline import RunConfig, run

    res = run(RunConfig(seed=cfg.capital_seed, optimiser_steps=cfg.capital_optimiser_steps))
    return build_capital_view(res, offset)


def load_world(cfg: CopilotConfig | None = None, verbose: bool = False) -> World:
    cfg = cfg or CopilotConfig()
    res = _load_or_build(cfg, "pnl", lambda: _pnl_result(cfg), verbose)
    pnl = build_pnl_world(res, cfg.ipv, cfg.materiality_eur)
    capital, capital_truth = None, None
    if cfg.with_capital and cfg.capital_source == "shared_book":
        from .shared_capital import build_shared_capital

        capital = _load_or_build(
            cfg, "capital_shared", lambda: build_shared_capital(pnl.view, cfg.capital_optimiser_steps, verbose), verbose
        )
    elif cfg.with_capital:
        n_cap = 61  # capital run length (60 business days + day 0), mapped onto the last PnL days
        offset = len(pnl.view.dates) - n_cap
        capital, capital_truth = _load_or_build(cfg, "capital", lambda: _capital_run(cfg, 0), verbose)
        if capital.n_days != n_cap:
            raise RuntimeError("unexpected capital history length; clear the cache")
        capital.offset = capital_truth.offset = offset
    if cfg.holdout_per_type:
        from .holdout import inject_holdout

        pnl.truth.holdout = inject_holdout(pnl, cfg.holdout_per_type, cfg.pnl_seed)
    return World(config=cfg, pnl=pnl, capital=capital, capital_truth=capital_truth)


__all__ = ["World", "load_world", "AnalystView", "GroundTruth", "CapitalView", "CapitalTruth"]
