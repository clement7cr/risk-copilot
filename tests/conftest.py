"""Shared fixtures. The test world is a shorter run of both engines (cached under .cache/)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from risk_copilot.config import CopilotConfig
from risk_copilot.world import load_world

TEST_CONFIG = CopilotConfig(
    pnl_seed=100, pnl_days=300, capital_optimiser_steps=300, cache_dir=".cache/risk-copilot-test"
)


@pytest.fixture(scope="session")
def world():
    return load_world(TEST_CONFIG)


@pytest.fixture(scope="session")
def incident_days(world):
    inc = world.truth.incidents
    lo = world.view.first_eval_day
    return {row.type: int(row.day) for row in inc[(inc.day >= lo) & (inc.day < world.view.n_days - 1)].itertuples()}


@pytest.fixture(scope="session")
def world_holdout():
    return load_world(replace(TEST_CONFIG, holdout_per_type=1, with_capital=False))
