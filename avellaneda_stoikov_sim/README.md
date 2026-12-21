# Avellaneda-Stoikov Market Making Simulator

Simulateur de market making sur carnet d’ordres synthétique inspiré du modèle **Avellaneda–Stoikov (2008)**, intégré à **quant-grimoire**.

## But du projet

L’objectif est de disposer d’un laboratoire reproductible pour comprendre comment un market maker :

- **Gère son risque d’inventaire** (biais asymétrique des *quotes* quand il est trop long ou trop short).
- **Arbitre entre spread et exécution** (probabilité de *fill* vs capture du *spread*).
- **Observe l’adverse selection** (fills toxiques lorsque le marché bouge contre ses ordres).

Plutôt que de viser une infrastructure L3 ou un backtest haute fréquence réaliste à la microseconde, ce mini-projet isole les mécanismes mathématiques et les pièges d’implémentation en temps discret.

## Qu’est-ce que le modèle Avellaneda-Stoikov ?

Publié en 2008 (*High-frequency trading in a limit order book*), le cadre d’Avellaneda et Stoikov modélise un agent qui place simultanément un *bid* et un *ask* autour d’un prix *mid* $s_t$ suivant un mouvement brownien arithmétique :

$$ds_t = \sigma \, dW_t$$

À l’instant $t$, avec un inventaire $q_t$, une aversion au risque $\gamma$ et un horizon restant $\tau = T - t$, l’idée centrale repose sur deux leviers :

1. **Le prix de réserve (indifférence)** : décale le centre des cotations pour inciter le marché à ramener l’inventaire vers zéro.
   $$r(s_t, q_t, \tau) = s_t - q_t \gamma \sigma^2 \tau$$
2. **Le spread optimal** : ajuste la distance des *quotes* selon la volatilité, l’horizon et la sensibilité des arrivées d’ordres ($\kappa$).
   $$\delta_a + \delta_b = \gamma \sigma^2 \tau + \frac{2}{\gamma} \ln\left(1 + \frac{\gamma}{\kappa}\right)$$

Dans cette version **simplifiée**, les exécutions suivent des intensités de Poisson décroissantes avec la distance au *mid* ($\lambda(\delta) = A e^{-\kappa \delta}$), sans modélisation fine des files d’attente (L3), des latences ni des frais complexes.

## Approche et méthodologie

On procède en quatre étapes :

1. **Carnet synthétique & moteur discret** : génération du *mid*, calcul des distances $\delta_b, \delta_a$, tirages d’exécution reproductibles via `seed` et mise à jour `cash` / `inventory` / `PnL`.
2. **Stratégies & baselines** : implémentation d’Avellaneda-Stoikov face à des références simples (*Fixed-Spread Symmetric* et *Inventory-Skewed* naïf) sur les mêmes trajectoires.
3. **Évaluation** : mesure du PnL terminal, de la variance du PnL, du *max drawdown*, du temps passé aux bornes d’inventaire et du *markout* post-trade.
4. **Tests de stress** : sensibilité aux paramètres $(\gamma, \kappa, \sigma)$ et ajout de régimes (pic de volatilité, chute de liquidité).

## Arborescence du dépôt

```tree
avellaneda-stoikov-sim/
├── README.md
├── pyproject.toml            # dépendances (numpy, matplotlib, pytest)
├── src/
│   ├── __init__.py
│   ├── lob.py                # carnet synthétique & processus d'exécution
│   ├── strategy.py           # Avellaneda-Stoikov + baselines
│   ├── metrics.py            # PnL, drawdown, markout, fill ratio
│   └── sim.py                # boucle de simulation & seeds
├── notebooks/
│   └── 01_exploration.ipynb  # heatmaps, sensibilité, comparaison baselines
└── tests/
    └── test_strategy.py      # symétrie à q=0, biais d'inventaire, bornes
