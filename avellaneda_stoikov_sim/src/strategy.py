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
