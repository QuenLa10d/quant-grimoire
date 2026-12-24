from dataclasses import dataclass
import numpy as np
from .strategy import ASParams, AvellanedaStoikovStrategy

@dataclass
class SimConfig:
    s0: float
    n_steps: int
    dt: float
    A: float
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.s0 <= 0:
            raise ValueError("s0 doit être strictement positif")
        if self.n_steps <= 0:
            raise ValueError("n_steps doit être strictement positif")
        if self.dt <= 0:
            raise ValueError("dt doit être strictement positif")
        if self.A < 0:
            raise ValueError("A doit être positif ou nul")

@dataclass
class SimulationResult:
    mids: np.ndarray
    inventories: np.ndarray
    cashes: np.ndarray
    pnls: np.ndarray
    spreads: np.ndarray
    bid_fills: np.ndarray
    ask_fills: np.ndarray
    final_pnl: float
    max_abs_inventory: int
    bid_fill_rate: float
    ask_fill_rate: float

def simulate_episode(params: ASParams, sim_cfg: SimConfig, strategy: AvellanedaStoikovStrategy) -> SimulationResult:
    rng = np.random.default_rng(sim_cfg.seed)

    mid = float(sim_cfg.s0)
    inventory = 0
    cash = 0.0

    n = sim_cfg.n_steps
    mids = np.empty(n, dtype=float)
    inventories = np.empty(n, dtype=int)
    cashes = np.empty(n, dtype=float)
    pnls = np.empty(n, dtype=float)
    spreads = np.empty(n, dtype=float)
    bid_fills = np.zeros(n, dtype=int)
    ask_fills = np.zeros(n, dtype=int)

    sqrt_dt = np.sqrt(sim_cfg.dt)
    q_max = int(params.q_max)

    for step in range(n):
        tau = max(params.T - step * sim_cfg.dt, 0.0)
        bid, ask = strategy.quotes(mid=mid, inventory=inventory, tau=tau)

        if np.isfinite(bid) and inventory < q_max:
            delta_bid = max(mid - bid, 0.0)
            lambda_bid = sim_cfg.A * np.exp(-params.kappa * delta_bid)
            p_bid = 1.0 - np.exp(-lambda_bid * sim_cfg.dt)
            fill_bid = rng.random() < p_bid
        else:
            fill_bid = False

        if np.isfinite(ask) and inventory > -q_max:
            delta_ask = max(ask - mid, 0.0)
            lambda_ask = sim_cfg.A * np.exp(-params.kappa * delta_ask)
            p_ask = 1.0 - np.exp(-lambda_ask * sim_cfg.dt)
            fill_ask = rng.random() < p_ask
        else:
            fill_ask = False

        if fill_bid:
            cash -= bid
            inventory += 1
            bid_fills[step] = 1

        if fill_ask:
            cash += ask
            inventory -= 1
            ask_fills[step] = 1

        shock = rng.normal(loc=0.0, scale=params.sigma * sqrt_dt)
        mid = max(mid + shock, params.tick_size)

        pnl = cash + inventory * mid

        mids[step] = mid
        inventories[step] = inventory
        cashes[step] = cash
        pnls[step] = pnl
        spreads[step] = (ask - bid) if (np.isfinite(bid) and np.isfinite(ask)) else np.nan

    return SimulationResult(
        mids=mids,
        inventories=inventories,
        cashes=cashes,
        pnls=pnls,
        spreads=spreads,
        bid_fills=bid_fills,
        ask_fills=ask_fills,
        final_pnl=float(pnls[-1]),
        max_abs_inventory=int(np.max(np.abs(inventories))),
        bid_fill_rate=float(np.mean(bid_fills)),
        ask_fill_rate=float(np.mean(ask_fills)),
    )