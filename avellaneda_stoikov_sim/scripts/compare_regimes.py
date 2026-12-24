from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import aggregate_metrics, compute_episode_metrics
from src.sim import SimConfig, simulate_episode
from src.strategy import ASParams, AvellanedaStoikovStrategy


def summarize_regime(
    name: str,
    params: ASParams,
    base_cfg: SimConfig,
    seeds: list[int],
) -> dict[str, float | str]:
    strategy = AvellanedaStoikovStrategy(params)

    episodes = [
        compute_episode_metrics(
            simulate_episode(params, replace(base_cfg, seed=seed), strategy)
        )
        for seed in seeds
    ]
    summary = aggregate_metrics(episodes)

    return {
        "regime": name,
        "gamma": params.gamma,
        **summary,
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
            f"{r['mdd_mean']:>10.2f} {r['rms_q_mean']:>8.2f} {r['max_q']:>6.0f} "
            f"{r['fill_b']:>8.3f} {r['fill_a']:>8.3f}"
        )


if __name__ == "__main__":
    main()