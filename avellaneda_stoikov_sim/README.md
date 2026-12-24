# Avellaneda-Stoikov Market-Making Simulator

Simulateur modulaire de *market making* basé sur le modèle d'**Avellaneda-Stoikov (2008)** sur carnet synthétique, accompagné d'une suite de métriques standardisées, de benchmarks comparatifs contre des *baselines* à spread fixe, d'une visualisation multi-panneaux et de tests unitaires (`pytest`).

---

## Table des matières

1. [Vue d'ensemble et objectifs](#vue-densemble-et-objectifs)
2. [Architecture du projet](#architecture-du-projet)
3. [Fondements du modèle et contrats](#fondements-du-modèle-et-contrats)
4. [Installation et environnement (Fedora / VS Code)](#installation-et-environnement-fedora--vs-code)
5. [Commandes d'exécution et utilité des options](#commandes-dexécution-et-utilité-des-options)
6. [Résultats de benchmark (200 épisodes)](#résultats-de-benchmark-200-épisodes)
7. [Particularités, pièges corrigés et limites](#particularités-pièges-corrigés-et-limites)
8. [Pistes d'amélioration (v1.1+)](#pistes-damélioration-v11)

---

## Vue d'ensemble et objectifs

Ce mini-projet vise à :
- Implémenter proprement la logique de cotation d'Avellaneda-Stoikov (`bid`, `ask`) avec gestion d'inventaire (`q`), horizon restant ($\tau$), grille de prix (`tick_size`) et garde-fou (`q_max`).
- Simuler des épisodes reproductibles via des graines aléatoires (`seed`) et un processus d'exécution de type Poisson exponentiel en distance au *mid*.
- Standardiser l'évaluation de performance (`final_pnl`, `max_drawdown`, `pnl_sharpe`, `rms_inventory`, `max_abs_inventory`, taux de *fills*, `mean_spread`).
- Comparer Avellaneda-Stoikov à des stratégies de référence à spread fixe (`FixedSpreadStrategy`) en régime normal et sous choc de volatilité.

---

## Architecture du projet

```tree
avellaneda_stoikov_sim/
├── pyproject.toml              # Configuration setuptools, dépendances et pytest
├── README.md                   # Documentation complète du projet
├── architecture.md             # Rôles des paramètres, classes, flux et invariants
├── glossaire.md                # Définitions métier (mid, skew, MTM, adverse selection...)
├── outputs/
│   └── benchmark_200ep.png     # Figure multi-panneaux (200 épisodes)
├── scripts/
│   ├── compare_regimes.py      # Comparaison des régimes gamma d'AS
│   ├── benchmark.py            # Benchmark AS vs baselines à spread fixe
│   └── plot_benchmark.py       # Génération de la figure de synthèse
├── src/
│   ├── __init__.py
│   ├── strategy.py             # ASParams, AvellanedaStoikovStrategy, FixedSpread*
│   ├── sim.py                  # SimConfig, SimulationResult, simulate_episode
│   └── metrics.py              # EpisodeMetrics, métriques et agrégation multi-épisodes
└── tests/
    ├── test_strategy.py        # Validation des bornes, symétrie, biais, tick grid
    ├── test_sim.py             # Reproductibilité, formes, PnL MTM, plafond q_max
    └── test_metrics.py         # Drawdown, Sharpe, RMS inventaire, agrégation
```

### Responsabilités par module

- **`src/strategy.py`** :
  - `ASParams` : porte les paramètres du modèle ($\gamma$, $\kappa$, $\sigma$, $T$, $q_{\max}$, `tick_size`).
  - `AvellanedaStoikovStrategy` : calcule le prix de réserve $r$, le demi-spread optimal, l'arrondi sur la grille (`np.floor` pour le *bid*, `np.ceil` pour le *ask*) et désactive le côté bloqué par `±q_max` via `-np.inf` / `+np.inf`.
  - `FixedSpreadParams` & `FixedSpreadStrategy` : *baseline* naïve sans biais d'inventaire (demi-spread constant).
- **`src/sim.py`** :
  - `SimConfig` : valide `s0`, `n_steps`, `dt`, `A` et `seed`.
  - `simulate_episode(...)` : boucle **lire l'état → décider → exécuter → mesurer**, tire les exécutions selon $\lambda = A e^{-\kappa \delta}$ et $p = 1 - e^{-\lambda \Delta t}$, met à jour le *cash*, l'inventaire et le *mid* (choc gaussien $\mathcal{N}(0, \sigma \sqrt{\Delta t})$), puis calcule le PnL *mark-to-market* `cash + inventory * mid`.
  - `SimulationResult` : conteneur structuré des trajectoires et statistiques d'épisode.
- **`src/metrics.py`** :
  - `max_drawdown`, `pnl_sharpe`, `rms_inventory`, `compute_episode_metrics`, `aggregate_metrics`.
- **`scripts/`** :
  - `compare_regimes.py` : isole l'effet de $\gamma \in \{0.01, 0.10, 0.50\}$.
  - `benchmark.py` : compare *fixed spread* et *Avellaneda-Stoikov* sur des graines appariées dans deux régimes (`normal` et `vol_shock`).
  - `plot_benchmark.py` : produit la figure `outputs/benchmark_200ep.png`.

---

## Fondements du modèle et contrats

Dans `AvellanedaStoikovStrategy.quotes(mid, inventory, tau)` :

1. Plancher temporel : $\tau = \max(\text{tau}, 10^{-6})$ pour éviter toute instabilité en fin d'épisode.
2. Terme de variance / risque : $\text{var} = \gamma \sigma^2 \tau$.
3. Prix de réserve : $r = \text{mid} - q \cdot \text{var}$.
4. Spread optimal : $\delta_{\text{opt}} = \text{var} + \frac{2}{\gamma} \ln\left(1 + \frac{\gamma}{\kappa}\right)$, demi-spread borné par `tick_size`.
5. Invariants vérifiés par les tests :
   - **Symétrie** : à $q = 0$, `bid` et `ask` sont centrés autour de `mid` (à l'arrondi près).
   - **Direction / skew** : $q > 0$ abaisse `bid` et `ask` pour favoriser la liquidation ; $q < 0$ les relève.
   - **Non-croisement** : `bid < ask` sur le domaine actif.
   - **Garde-fou d'inventaire** : $|q| \le q_{\max}$ en permanence.

---

## Installation et environnement (Fedora / VS Code)

Le projet est développé sous Fedora avec un environnement virtuel `.venv` configuré avec `--system-site-packages` afin de réutiliser les paquets scientifiques déjà présents sur le système (notamment `numpy` et `matplotlib`), tout en conservant l'isolation du dossier projet.

```bash
# 1. Se placer à la racine du projet
cd ~(root)

# 2. Créer et activer le .venv
python3 -m venv --system-site-packages .venv
source .venv/bin/activate

# 3. Vérifier Python, numpy et pytest
which python3
python3 -c "import numpy as np; print(numpy.__version__)"
python -m pytest -v
```

### Configuration VS Code / Pylance
- Ouvrir la palette (`Ctrl+Shift+P`) → **Python: Select Interpreter** → choisir `.venv/bin/python`.
- Si Pylance affiche encore un faux positif `reportMissingImports`, exécuter **Python: Restart Language Server**.

---

## Commandes d'exécution et utilité des options

### 1. Lancer la suite de tests
```bash
python -m pytest -v
```
- `-v` : affiche le détail de chaque test (`test_strategy.py`, `test_sim.py`, `test_metrics.py`). Les options globales (`testpaths = ["tests"]`, `addopts = "-q"`) sont définies dans `pyproject.toml`.

### 2. Comparer les régimes de $\gamma$
```bash
python scripts/compare_regimes.py --episodes 200 --steps 1000 --dt 0.001
```
- `--episodes` : nombre de trajectoires indépendantes (graines `0..N-1`) moyennées pour stabiliser `pnl_mean`, `pnl_std` et `mdd_mean`.
- `--steps` : nombre de pas de temps par épisode.
- `--dt` : pas de temps physique ($T = \text{steps} \times \Delta t$).

### 3. Lancer le benchmark contre les spreads fixes
```bash
python scripts/benchmark.py --episodes 200 --steps 1000 --dt 0.001
```
- Exécute deux scénarios sur les **mêmes graines** (comparaison appariée) :
  - `normal (sigma=0.5)`
  - `vol_shock (sigma=1.2)`

### 4. Générer le graphique de synthèse
```bash
python scripts/plot_benchmark.py --episodes 200 --steps 1000 --dt 0.001 --out outputs/benchmark_200ep.png
```
- `--out` : chemin de sortie de l'image PNG multi-panneaux (PnL ± std, *trade-off* RMS inventaire vs Max Drawdown, Sharpe moyen).

---

## Résultats de benchmark (200 épisodes)

Configuration : `steps=1000`, `dt=0.001`, `s0=100.0`, `A=20.0`, `kappa=1.5`, `q_max=20`, `tick_size=0.01`, graines `0..199`.

### Scénario `normal (sigma=0.5)`

| Stratégie | `pnl_mean` | `pnl_std` | `sharpe` | `mdd_mean` | `rms_q` | `max_q` | `fill_b` | `fill_a` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_0.10` | 3.33 | 2.29 | 0.07 | 1.60 | 3.37 | 17 | 0.017 | 0.017 |
| `fixed_0.25` | 6.59 | 2.36 | 0.11 | 1.30 | 3.13 | 15 | 0.014 | 0.013 |
| `as_gamma_0.01` | 9.51 | 2.82 | 0.11 | 0.95 | 2.30 | 12 | 0.007 | 0.007 |
| `as_gamma_0.10` | 9.56 | 2.73 | 0.11 | 0.88 | 2.16 | 10 | 0.008 | 0.007 |
| `as_gamma_0.50` | 9.45 | 2.54 | 0.12 | 0.71 | 1.75 | 9 | 0.008 | 0.008 |

### Scénario `vol_shock (sigma=1.2)`

| Stratégie | `pnl_mean` | `pnl_std` | `sharpe` | `mdd_mean` | `rms_q` | `max_q` | `fill_b` | `fill_a` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_0.10` | 3.29 | 5.33 | 0.03 | 4.38 | 3.37 | 17 | 0.017 | 0.017 |
| `fixed_0.25` | 6.48 | 4.99 | 0.06 | 3.68 | 3.15 | 15 | 0.014 | 0.013 |
| `as_gamma_0.01` | 9.48 | 3.88 | 0.08 | 2.33 | 2.20 | 10 | 0.007 | 0.007 |
| `as_gamma_0.10` | 9.50 | 3.38 | 0.09 | 1.72 | 1.66 | 8 | 0.007 | 0.007 |
| `as_gamma_0.50` | 8.35 | 2.65 | 0.09 | 1.08 | 1.00 | 6 | 0.007 | 0.007 |

**Lecture synthétique :**
- Sous choc de volatilité, `fixed_0.10` subit une forte dispersion (`pnl_std = 5.33`) et un *drawdown* moyen élevé (`4.38`).
- `as_gamma_0.50` réduit le *drawdown* moyen d'environ $4\times$ (`1.08`) et l'inventaire RMS à `1.00`, au prix d'un léger compromis sur le PnL moyen (`8.35` vs `9.50` pour `gamma=0.10`).

---

## Particularités, pièges corrigés et limites

- **Imports en layout `src/`** : les tests et scripts doivent importer via `src.*` (et non des imports nus `from sim import ...`) pour éviter les erreurs de collecte `pytest`.
- **Cohérence des types de cotation** : `AvellanedaStoikovStrategy.quotes` retourne des `float` (avec `±np.inf` si un côté est coupé), alors que `FixedSpreadStrategy.quotes` retourne `float | None`. Harmoniser l'interface (par ex. `float | None` ou un protocole commun) simplifiera l'ajout de futures stratégies.
- **Comparaison *fixed spread* non calibré** : les *baselines* `0.10` et `0.25` ne sont pas optimisées sur $(\kappa, A)$, l'écart de performance reflète donc à la fois le niveau de spread et le biais dynamique d'inventaire.
- **Modèle de marché simplifié** : pas de frais de transaction, pas de latence, pas de *markout* explicite post-trade ni de pénalité de liquidation terminale.