import math
import pytest

from src.strategy import ASParams, AvellanedaStoikovStrategy

# Crée les paramètres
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


class TestASParamsValidation:

    @pytest.mark.parametrize(
        "param_name, invalid_value, error_match",
        [
            ("tick_size", 0.0, "tick_size"),
            ("tick_size", -0.01, "tick_size"),
            ("q_max", 0, "q_max"),
            ("q_max", -5, "q_max"),
            ("kappa", 0.0, "kappa"),
            ("kappa", -1.5, "kappa"),
            ("gamma", 0.0, "gamma"),
            ("gamma", -0.1, "gamma"),
        ],
    )
    def test_invalid_param_raises(self, param_name: str, invalid_value: float, error_match: str) -> None:
        params = make_params(**{param_name: invalid_value})
        with pytest.raises(ValueError, match=error_match):
            AvellanedaStoikovStrategy(params)


class TestQuotesInvariants:
    def test_symmetry_at_zero_inventory(self) -> None:
        strategy = AvellanedaStoikovStrategy(make_params())
        mid = 100.0
        bid, ask = strategy.quotes(mid=mid, inventory=0, tau=0.5)

        assert math.isfinite(bid) and math.isfinite(ask)
        assert bid < mid < ask
        assert (mid - bid) == pytest.approx(ask - mid, abs=1e-9)

    def test_inventory_skew_monotonicity(self) -> None:
        strategy = AvellanedaStoikovStrategy(make_params(sigma=0.5, tick_size=0.01))
        mid = 100.0
        tau = 0.5

        bid_neg, ask_neg = strategy.quotes(mid=mid, inventory=-10, tau=tau)
        bid_zero, ask_zero = strategy.quotes(mid=mid, inventory=0, tau=tau)
        bid_pos, ask_pos = strategy.quotes(mid=mid, inventory=10, tau=tau)

        assert bid_pos < bid_zero < bid_neg
        assert ask_pos < ask_zero < ask_neg

    def test_no_crossed_quotes_across_inventories(self) -> None:
        strategy = AvellanedaStoikovStrategy(make_params(q_max=20))
        for q in range(-19, 20):
            bid, ask = strategy.quotes(mid=100.0, inventory=q, tau=0.5)
            assert math.isfinite(bid) and math.isfinite(ask)
            assert bid < ask

    def test_tick_grid_alignment(self) -> None:
        tick = 0.05
        strategy = AvellanedaStoikovStrategy(make_params(tick_size=tick))
        bid, ask = strategy.quotes(mid=100.0, inventory=3, tau=0.5)

        assert (bid / tick) == pytest.approx(math.floor(bid / tick), abs=1e-9)
        assert (ask / tick) == pytest.approx(math.ceil(ask / tick), abs=1e-9)

    @pytest.mark.parametrize("tau", [0.0, -0.25, -1e-9])
    def test_tau_floor_prevents_crash(self, tau: float) -> None:
        strategy = AvellanedaStoikovStrategy(make_params())
        bid, ask = strategy.quotes(mid=100.0, inventory=5, tau=tau)

        assert math.isfinite(bid) and math.isfinite(ask)
        assert bid < ask


class TestInventoryBounds:
    @pytest.mark.parametrize("inventory", [20, 25])
    def test_upper_bound_disables_bid(self, inventory: int) -> None:
        strategy = AvellanedaStoikovStrategy(make_params(q_max=20))
        bid, ask = strategy.quotes(mid=100.0, inventory=inventory, tau=0.5)

        assert bid == -math.inf
        assert math.isfinite(ask)

    @pytest.mark.parametrize("inventory", [-20, -25])
    def test_lower_bound_disables_ask(self, inventory: int) -> None:
        strategy = AvellanedaStoikovStrategy(make_params(q_max=20))
        bid, ask = strategy.quotes(mid=100.0, inventory=inventory, tau=0.5)

        assert math.isfinite(bid)
        assert ask == math.inf