from __future__ import annotations

import numpy as np
import pytest

from src.metrics import (
    EpisodeMetrics,
    aggregate_metrics,
    compute_episode_metrics,
    max_drawdown,
    pnl_sharpe,
    rms_inventory,
)
from src.sim import SimConfig, simulate_episode
from src.strategy import ASParams, AvellanedaStoikovStrategy


def test_max_drawdown_known_trajectory() -> None:
    pnls = np.array([10.0, 12.0, 9.0, 15.0, 11.0])
    assert max_drawdown(pnls) == pytest.approx(4.0)


@pytest.mark.parametrize("bad", [[], [1.0, np.nan], [1.0, np.inf]])
def test_max_drawdown_invalid(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        max_drawdown(np.array(bad, dtype=float))


def test_rms_inventory_symmetric() -> None:
    q = np.array([0, 2, -2, 0])
    assert rms_inventory(q) == pytest.approx(np.sqrt(2.0))


def test_pnl_sharpe_constant_is_zero() -> None:
    assert pnl_sharpe(np.array([5.0, 5.0, 5.0])) == 0.0


def test_compute_and_aggregate_episode_metrics() -> None:
    params = ASParams(gamma=0.1, kappa=1.5, sigma=0.5, T=0.2, q_max=20, tick_size=0.01)
    cfg = SimConfig(s0=100.0, n_steps=200, dt=0.001, A=20.0, seed=0)
    strategy = AvellanedaStoikovStrategy(params)

    res = simulate_episode(params, cfg, strategy)
    ep = compute_episode_metrics(res)

    assert isinstance(ep, EpisodeMetrics)
    assert np.isfinite(ep.final_pnl)
    assert ep.max_drawdown >= 0.0
    assert ep.rms_inventory >= 0.0

    summary = aggregate_metrics([ep])
    assert summary["n_episodes"] == 1.0
    assert summary["pnl_mean"] == pytest.approx(ep.final_pnl)


def test_aggregate_metrics_empty_raises() -> None:
    with pytest.raises(ValueError):
        aggregate_metrics([])