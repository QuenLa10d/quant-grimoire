from __future__ import annotations

import argparse
from dataclasses import replace
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sim import SimConfig, simulate_episode
from src.strategy import ASParams, AvellanedaStoikovStrategy


def max_drawdown(pnls: np.ndarray) -> float:
    peaks = np.maximum.accumulate(pnls)
    drawdowns = peaks - pnls
    return float(np.max(drawdowns))


def summarize_regime(
    name: str,
    params: ASParams,
    base_cfg: SimConfig,
    seeds: list[int],
) -> dict[str, float | str]:
    strategy = AvellanedaStoikovStrategy(params)

    final_pnls = np.empty(len(seeds), dtype=float)
    drawdowns = np.empty(len(seeds), dtype=float)
    rms_inventories = np.empty(len(seeds), dtype=float)
    max_inventories = np.empty(len(seeds), dtype=float)
    bid_rates = np.empty(len(seeds), dtype=float)
    ask_rates = np.empty(len(seeds), dtype=float)

    for i, seed in enumerate(seeds):
        cfg = replace(base_cfg, seed=seed)
        res = simulate_episode(params, cfg, strategy)

        final_pnls[i] = res.final_pnl
        drawdowns[i] = max_drawdown(res.pnls)
        rms_inventories[i] = float(np.sqrt(np.mean(res.inventories.astype(float) ** 2)))
        max_inventories[i] = float(res.max_abs_inventory)
        bid_rates[i] = res.bid_fill_rate
        ask_rates[i] = res.ask_fill_rate

    return {
        "regime": name,
        "gamma": params.gamma,
        "pnl_mean": float(np.mean(final_pnls)),
        "pnl_std": float(np.std(final_pnls, ddof=1)) if len(seeds) > 1 else 0.0,
        "mdd_mean": float(np.mean(drawdowns)),
        "rms_q": float(np.mean(rms_inventories)),
        "max_q": float(np.max(max_inventories)),
        "fill_b": float(np.mean(bid_rates)),
        "fill_a": float(np.mean(ask_rates)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare AS regimes across episodes.")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--dt", type=float, default=0.001)
    args = parser.parse_args()

    base_params = ASParams(
        gamma=0.1,
        kappa=1.5,
        sigma=0.5,
        T=args.steps * args.dt,
        q_max=20,
        tick_size=0.01,
    )
    base_cfg = SimConfig(
        s0=100.0,
        n_steps=args.steps,
        dt=args.dt,
        A=20.0,
        seed=0,
    )
    seeds = list(range(args.episodes))

    regimes = [
        ("gamma=0.01", replace(base_params, gamma=0.01)),
        ("gamma=0.10", replace(base_params, gamma=0.10)),
        ("gamma=0.50", replace(base_params, gamma=0.50)),
    ]

    rows = [summarize_regime(name, p, base_cfg, seeds) for name, p in regimes]

    header = (
        f"{'regime':<12} {'pnl_mean':>10} {'pnl_std':>10} {'mdd_mean':>10} "
        f"{'rms_q':>8} {'max_q':>6} {'fill_b':>8} {'fill_a':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['regime']:<12} {r['pnl_mean']:>10.2f} {r['pnl_std']:>10.2f} "
            f"{r['mdd_mean']:>10.2f} {r['rms_q']:>8.2f} {r['max_q']:>6.0f} "
            f"{r['fill_b']:>8.3f} {r['fill_a']:>8.3f}"
        )


if __name__ == "__main__":
    main()