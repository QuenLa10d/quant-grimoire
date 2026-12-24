from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .sim import SimulationResult


@dataclass(frozen=True)
class EpisodeMetrics:
    final_pnl: float
    max_drawdown: float
    pnl_sharpe: float
    rms_inventory: float
    max_abs_inventory: int
    bid_fill_rate: float
    ask_fill_rate: float
    mean_spread: float


def max_drawdown(pnls: np.ndarray) -> float:
    """Plus grande chute absolue depuis un pic historique sur la trajectoire PnL."""
    arr = np.asarray(pnls, dtype=float)
    if arr.size == 0:
        raise ValueError("pnls ne doit pas être vide")
    if not np.all(np.isfinite(arr)):
        raise ValueError("pnls doit contenir uniquement des valeurs finies")

    peaks = np.maximum.accumulate(arr)
    return float(np.max(peaks - arr))


def pnl_sharpe(pnls: np.ndarray, annualization_factor: float = 1.0) -> float:
    """Ratio de Sharpe non annualisé (ou mis à l'échelle) sur les variations de PnL."""
    arr = np.asarray(pnls, dtype=float)
    if arr.size < 2:
        return 0.0

    diffs = np.diff(arr)
    std = float(np.std(diffs, ddof=1))
    if std == 0.0 or not np.isfinite(std):
        return 0.0

    return float(np.mean(diffs) / std * np.sqrt(annualization_factor))


def rms_inventory(inventories: np.ndarray) -> float:
    """Racine carrée de l'inventaire moyen au carré (mesure l'exposition au stock)."""
    arr = np.asarray(inventories, dtype=float)
    if arr.size == 0:
        raise ValueError("inventories ne doit pas être vide")
    return float(np.sqrt(np.mean(arr * arr)))


def compute_episode_metrics(
    result: SimulationResult,
    annualization_factor: float = 1.0,
) -> EpisodeMetrics:
    """Calcule un résumé standardisé à partir d'un SimulationResult."""
    finite_spreads = result.spreads[np.isfinite(result.spreads)]
    mean_spread = float(np.mean(finite_spreads)) if finite_spreads.size > 0 else float("nan")

    return EpisodeMetrics(
        final_pnl=float(result.final_pnl),
        max_drawdown=max_drawdown(result.pnls),
        pnl_sharpe=pnl_sharpe(result.pnls, annualization_factor=annualization_factor),
        rms_inventory=rms_inventory(result.inventories),
        max_abs_inventory=int(result.max_abs_inventory),
        bid_fill_rate=float(result.bid_fill_rate),
        ask_fill_rate=float(result.ask_fill_rate),
        mean_spread=mean_spread,
    )


def aggregate_metrics(episodes: list[EpisodeMetrics]) -> dict[str, float]:
    """Agrège une liste de métriques d'épisodes (moyennes et dispersions)."""
    if not episodes:
        raise ValueError("episodes ne doit pas être vide")

    pnls = np.array([e.final_pnl for e in episodes], dtype=float)
    mdds = np.array([e.max_drawdown for e in episodes], dtype=float)
    sharpes = np.array([e.pnl_sharpe for e in episodes], dtype=float)
    rms_qs = np.array([e.rms_inventory for e in episodes], dtype=float)
    max_qs = np.array([e.max_abs_inventory for e in episodes], dtype=float)
    bid_rates = np.array([e.bid_fill_rate for e in episodes], dtype=float)
    ask_rates = np.array([e.ask_fill_rate for e in episodes], dtype=float)

    ddof = 1 if len(episodes) > 1 else 0
    return {
        "n_episodes": float(len(episodes)),
        "pnl_mean": float(np.mean(pnls)),
        "pnl_std": float(np.std(pnls, ddof=ddof)),
        "mdd_mean": float(np.mean(mdds)),
        "sharpe_mean": float(np.mean(sharpes)),
        "rms_q_mean": float(np.mean(rms_qs)),
        "max_q": float(np.max(max_qs)),
        "fill_b": float(np.mean(bid_rates)),
        "fill_a": float(np.mean(ask_rates)),
    }