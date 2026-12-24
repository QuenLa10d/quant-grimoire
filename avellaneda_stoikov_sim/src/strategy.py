from dataclasses import dataclass
from math import log
import numpy as np

@dataclass
class ASParams:
    gamma: float
    kappa: float
    sigma: float
    T: float
    q_max: float
    tick_size: float

class AvellanedaStoikovStrategy:
    def __init__(self, params: ASParams):
        if params.tick_size <= 0:
            raise ValueError("tick_size doit être strictement positif")
        if params.q_max <= 0:
            raise ValueError("q_max doit être strictement positif")
        if params.kappa <= 0:
            raise ValueError("kappa doit être strictement positif")
        if params.gamma <= 0:
            raise ValueError("gamma doit être strictement positif")
        self.params = params

    def quotes(self, mid: float, inventory: int, tau: float) -> tuple[float, float]:
        tau = max(tau, 1e-6)
        var = self.params.gamma * (self.params.sigma ** 2) * tau
        r = mid - inventory * var
        spread_optimal = var + (2 / self.params.gamma) * log(1 + self.params.gamma / self.params.kappa)
        half_spread = max(spread_optimal / 2, self.params.tick_size)

        bid = np.floor((r - half_spread) / self.params.tick_size) * self.params.tick_size
        ask = np.ceil((r + half_spread) / self.params.tick_size) * self.params.tick_size

        if inventory >= self.params.q_max:
            bid = -np.inf
        if inventory <= -self.params.q_max:
            ask = np.inf
        return (float(bid),float(ask))

@dataclass(frozen=True)
class FixedSpreadParams:
    half_spread: float
    q_max: int
    tick_size: float = 0.01


class FixedSpreadStrategy:
    """Référence naïve : demi-spread constant, aucun skew d'inventaire."""

    def __init__(self, params: FixedSpreadParams) -> None:
        if params.half_spread <= 0:
            raise ValueError("half_spread doit être > 0")
        self.params = params

    def quotes(self, mid: float, inventory: int, tau: float) -> tuple[float | None, float | None]:
        del tau
        tick = self.params.tick_size
        bid = None if inventory >= self.params.q_max else round((mid - self.params.half_spread) / tick) * tick
        ask = None if inventory <= -self.params.q_max else round((mid + self.params.half_spread) / tick) * tick
        return bid, ask