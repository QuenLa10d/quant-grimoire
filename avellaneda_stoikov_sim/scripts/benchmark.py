from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import aggregate_metrics, compute_episode_metrics
from src.sim import SimConfig, simulate_episode
from src.strategy import ASParams, AvellanedaStoikovStrategy, FixedSpreadParams, FixedSpreadStrategy


def run_benchmark(strategies: list[tuple[str, object]], base_params: ASParams, base_cfg: SimConfig, seeds: list[int]) -> list[dict]:
    rows = []
    for name, strat in strategies:
        episodes = [
            compute_episode_metrics(simulate_episode(base_params, replace(base_cfg, seed=s), strat))
            for s in seeds
        ]
        agg = aggregate_metrics(episodes)
        rows.append({"strategy": name, **agg})
    return rows


def print_table(title: str, rows: list[dict]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'strategy':<16} {'pnl_mean':>9} {'pnl_std':>8} {'sharpe':>8} "
        f"{'mdd_mean':>9} {'rms_q':>7} {'max_q':>6} {'fill_b':>7} {'fill_a':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['strategy']:<16} {r['pnl_mean']:>9.2f} {r['pnl_std']:>8.2f} "
            f"{r['sharpe_mean']:>8.2f} {r['mdd_mean']:>9.2f} {r['rms_q_mean']:>7.2f} "
            f"{r['max_q']:>6.0f} {r['fill_b']:>7.3f} {r['fill_a']:>7.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark AS vs fixed-spread baselines.")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--dt", type=float, default=0.001)
    args = parser.parse_args()

    seeds = list(range(args.episodes))
    base_cfg = SimConfig(s0=100.0, n_steps=args.steps, dt=args.dt, A=20.0, seed=0)

    scenarios = [
        ("normal (sigma=0.5)", ASParams(gamma=0.1, kappa=1.5, sigma=0.5, T=args.steps * args.dt, q_max=20, tick_size=0.01)),
        ("vol_shock (sigma=1.2)", ASParams(gamma=0.1, kappa=1.5, sigma=1.2, T=args.steps * args.dt, q_max=20, tick_size=0.01)),
    ]

    for label, params in scenarios:
        strategies: list[tuple[str, object]] = [
            ("fixed_0.10", FixedSpreadStrategy(FixedSpreadParams(0.10, params.q_max, params.tick_size))),
            ("fixed_0.25", FixedSpreadStrategy(FixedSpreadParams(0.25, params.q_max, params.tick_size))),
        ]
        for g in (0.01, 0.10, 0.50):
            p_g = replace(params, gamma=g)
            strategies.append((f"as_gamma_{g:.2f}", AvellanedaStoikovStrategy(p_g)))

        rows = run_benchmark(strategies, params, base_cfg, seeds)
        print_table(label, rows)


if __name__ == "__main__":
    main()