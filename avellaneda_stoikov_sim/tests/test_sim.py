import numpy as np
import pytest

from src.sim import SimConfig, SimulationResult, simulate_episode
from src.strategy import ASParams, AvellanedaStoikovStrategy


def make_params(
    gamma: float = 0.1,
    kappa: float = 1.5,
    sigma: float = 0.5,
    T: float = 1.0,
    q_max: float = 20,
    tick_size: float = 0.01,
) -> ASParams:
    return ASParams(
        gamma=gamma,
        kappa=kappa,
        sigma=sigma,
        T=T,
        q_max=q_max,
        tick_size=tick_size,
    )


def make_sim_config(
    s0: float = 100.0,
    n_steps: int = 200,
    dt: float = 0.005,
    A: float = 10.0,
    seed: int | None = 42,
) -> SimConfig:
    return SimConfig(
        s0=s0,
        n_steps=n_steps,
        dt=dt,
        A=A,
        seed=seed,
    )


class TestSimConfigValidation:
    @pytest.mark.parametrize(
        "field, invalid_value",
        [
            ("s0", 0.0),
            ("s0", -100.0),
            ("n_steps", 0),
            ("n_steps", -10),
            ("dt", 0.0),
            ("dt", -0.01),
            ("A", -1.0),
        ],
    )
    def test_invalid_config_raises(self, field: str, invalid_value: float) -> None:
        kwargs = {"s0": 100.0, "n_steps": 200, "dt": 0.005, "A": 10.0, "seed": 42}
        kwargs[field] = invalid_value
        with pytest.raises(ValueError, match=field):
            SimConfig(**kwargs)


class TestSimulateEpisodeInvariants:
    def test_reproducibility_with_same_seed(self) -> None:
        params = make_params()
        cfg_a = make_sim_config(seed=123)
        cfg_b = make_sim_config(seed=123)
        strat_a = AvellanedaStoikovStrategy(params)
        strat_b = AvellanedaStoikovStrategy(params)

        res_a = simulate_episode(params, cfg_a, strat_a)
        res_b = simulate_episode(params, cfg_b, strat_b)

        assert isinstance(res_a, SimulationResult)
        assert res_a.final_pnl == pytest.approx(res_b.final_pnl, abs=1e-12)
        np.testing.assert_allclose(res_a.mids, res_b.mids)
        np.testing.assert_array_equal(res_a.inventories, res_b.inventories)
        np.testing.assert_allclose(res_a.pnls, res_b.pnls)

    def test_output_shapes_and_finite_values(self) -> None:
        params = make_params(T=1.0)
        cfg = make_sim_config(n_steps=200, dt=0.005, seed=7)
        strategy = AvellanedaStoikovStrategy(params)

        res = simulate_episode(params, cfg, strategy)

        for arr in (
            res.mids,
            res.inventories,
            res.cashes,
            res.pnls,
            res.bid_fills,
            res.ask_fills,
        ):
            assert arr.shape == (cfg.n_steps,)

        assert np.all(np.isfinite(res.mids))
        assert np.all(np.isfinite(res.cashes))
        assert np.all(np.isfinite(res.pnls))
        assert np.all(res.mids >= params.tick_size)
        assert res.final_pnl == pytest.approx(float(res.pnls[-1]), abs=1e-12)

    def test_zero_intensity_produces_no_fills(self) -> None:
        params = make_params()
        cfg = make_sim_config(A=0.0, n_steps=100, dt=0.01, seed=11)
        strategy = AvellanedaStoikovStrategy(params)

        res = simulate_episode(params, cfg, strategy)

        assert int(np.sum(res.bid_fills)) == 0
        assert int(np.sum(res.ask_fills)) == 0
        assert res.bid_fill_rate == 0.0
        assert res.ask_fill_rate == 0.0
        assert np.all(res.inventories == 0)
        assert np.all(res.cashes == 0.0)
        assert res.max_abs_inventory == 0

    def test_mtm_pnl_formula_consistency(self) -> None:
        params = make_params()
        cfg = make_sim_config(n_steps=150, dt=0.005, A=25.0, seed=99)
        strategy = AvellanedaStoikovStrategy(params)

        res = simulate_episode(params, cfg, strategy)

        expected_mtm = res.cashes + res.inventories * res.mids
        np.testing.assert_allclose(res.pnls, expected_mtm, rtol=1e-12, atol=1e-12)


class TestInventoryBoundsInSimulation:
    def test_inventory_never_exceeds_q_max(self) -> None:
        q_max = 5
        params = make_params(q_max=q_max, kappa=0.1)
        cfg = make_sim_config(n_steps=1000, dt=0.001, A=200.0, seed=2026)
        strategy = AvellanedaStoikovStrategy(params)

        res = simulate_episode(params, cfg, strategy)

        assert int(np.max(np.abs(res.inventories))) <= q_max
        assert res.max_abs_inventory <= q_max
        assert np.all(res.inventories >= -q_max)
        assert np.all(res.inventories <= q_max)
