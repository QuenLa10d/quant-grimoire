from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import aggregate_metrics, compute_episode_metrics
from src.sim import SimConfig, simulate_episode
from src.strategy import (
    ASParams,
    AvellanedaStoikovStrategy,
    FixedSpreadParams,
    FixedSpreadStrategy,
)


def run_scenario(
    strategies: list[tuple[str, object]],
    params: ASParams,
    base_cfg: SimConfig,
    seeds: list[int],
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for name, strat in strategies:
        episodes = [
            compute_episode_metrics(
                simulate_episode(params, replace(base_cfg, seed=s), strat)
            )
            for s in seeds
        ]
        rows.append({"strategy": name, **aggregate_metrics(episodes)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot benchmark results.")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--out", type=Path, default=Path("outputs/benchmark.png"))
    args = parser.parse_args()

    seeds = list(range(args.episodes))
    base_cfg = SimConfig(s0=100.0, n_steps=args.steps, dt=args.dt, A=20.0, seed=0)

    scenarios = [
        (
            "normal (sigma=0.5)",
            ASParams(
                gamma=0.1,
                kappa=1.5,
                sigma=0.5,
                T=args.steps * args.dt,
                q_max=20,
                tick_size=0.01,
            ),
        ),
        (
            "vol_shock (sigma=1.2)",
            ASParams(
                gamma=0.1,
                kappa=1.5,
                sigma=1.2,
                T=args.steps * args.dt,
                q_max=20,
                tick_size=0.01,
            ),
        ),
    ]

    results: dict[str, list[dict[str, float | str]]] = {}
    for label, params in scenarios:
        strategies: list[tuple[str, object]] = [
            (
                "fixed_0.10",
                FixedSpreadStrategy(
                    FixedSpreadParams(0.10, params.q_max, params.tick_size)
                ),
            ),
            (
                "fixed_0.25",
                FixedSpreadStrategy(
                    FixedSpreadParams(0.25, params.q_max, params.tick_size)
                ),
            ),
        ]
        for g in (0.01, 0.10, 0.50):
            p_g = replace(params, gamma=g)
            strategies.append((f"as_gamma_{g:.2f}", AvellanedaStoikovStrategy(p_g)))
        results[label] = run_scenario(strategies, params, base_cfg, seeds)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)

    # 1. PnL moyen +/- écart-type (vol_shock)
    shock_rows = results["vol_shock (sigma=1.2)"]
    labels = [str(r["strategy"]) for r in shock_rows]
    x = np.arange(len(labels))
    pnl_means = np.array([float(r["pnl_mean"]) for r in shock_rows])
    pnl_stds = np.array([float(r["pnl_std"]) for r in shock_rows])

    axes[0].bar(x, pnl_means, yerr=pnl_stds, capsize=4, alpha=0.85)
    axes[0].set_title("PnL ± std (vol_shock)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25, ha="right")
    axes[0].grid(axis="y", alpha=0.3)

    # 2. Trade-off RMS inventory vs Max Drawdown
    for label, rows in results.items():
        rms_q = [float(r["rms_q_mean"]) for r in rows]
        mdd = [float(r["mdd_mean"]) for r in rows]
        axes[1].scatter(rms_q, mdd, label=label, s=65)
        for r in rows:
            axes[1].annotate(
                str(r["strategy"]).replace("as_gamma_", "g="),
                (float(r["rms_q_mean"]), float(r["mdd_mean"])),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )
    axes[1].set_title("RMS Inventaire vs Max Drawdown")
    axes[1].set_xlabel("rms_q_mean")
    axes[1].set_ylabel("mdd_mean")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # 3. Sharpe ratio comparé
    normal_sharpe = [float(r["sharpe_mean"]) for r in results["normal (sigma=0.5)"]]
    shock_sharpe = [float(r["sharpe_mean"]) for r in results["vol_shock (sigma=1.2)"]]
    w = 0.36
    axes[2].bar(x - w / 2, normal_sharpe, width=w, label="normal")
    axes[2].bar(x + w / 2, shock_sharpe, width=w, label="vol_shock")
    axes[2].set_title("Sharpe moyen")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=25, ha="right")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Figure enregistrée dans {args.out}")


if __name__ == "__main__":
    main()