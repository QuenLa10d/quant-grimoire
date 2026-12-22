# Cotation et carnet

|**Terme**|**Définition courte**|**Exemple concret dans le simulateur**|
|---|---|---|
|**Mid** (_mid-price_)|Milieu entre le meilleur achat et la meilleure vente du moment ; sert de repère central.|Si le marché est à `99.99 / 100.01`, le _mid_ vaut `100.00`.|
|**Bid**|Prix maximal auquel tu proposes d’**acheter**.|`bid = 99.95` : si un vendeur tape ton offre, tu reçois `+1` unité et paies `99.95`.|
|**Ask**|Prix minimal auquel tu proposes de **vendre**.|`ask = 100.05` : si un acheteur tape ton offre, tu livres `-1` unité et encaisses `100.05`.|
|**Spread**|Écart entre _ask_ et _bid_ (`ask - bid`).|Un _spread_ de `0.10` signifie `0.05` de chaque côté du _mid_ (en l’absence de biais).|
|**Tick size**|Plus petit incrément de prix autorisé sur la grille de cotation.|Avec `tick_size = 0.01`, `99.954` doit être arrondi sur la grille.|
|**Quotes croisées**|État invalide où `bid >= ask` (ou `bid > ask`).|Bug d’arrondi ou de formule qui te ferait vendre moins cher que tu n’achètes.|

### Inventaire et risque

|**Terme**|**Définition courte**|**Exemple concret dans le simulateur**|
|---|---|---|
|**Inventaire (`q`)**|Position nette en unités : `> 0` = long (en stock), `< 0` = short (à découvert).|`q = +8` : tu as 8 unités ; tu préfères vendre pour revenir vers `0`.|
|**Prix de réserve (`r`)**|Centre de cotation ajusté pour refléter ton inconfort d’inventaire.|Si `q > 0`, `r < mid` : tu baisses tes prix pour attirer des acheteurs sur ton _ask_.|
|**Skew / biais**|Décalage asymétrique des _quotes_ autour du _mid_.|Descendre `bid` et `ask` tous les deux quand tu es trop long.|
|**Inventory risk**|Risque que le prix bouge contre ton stock avant que tu puisses le liquider.|Tu détiens `q = +20` et le _mid_ chute de `2%` en quelques pas.|
|**Hard stop / `q_max`**|Plafond d’exposition qui coupe le côté aggravant le risque.|À `q == +q_max`, tu désactives le _bid_ (plus d’achat).|

### PnL et exécution

|**Terme**|**Définition courte**|**Exemple concret dans le simulateur**|
|---|---|---|
|**Cash**|Trésorerie accumulée par les achats (`-bid`) et ventes (`+ask`).|Vendre 1 à `100.05` ajoute `+100.05` au _cash_ (avant valorisation du stock).|
|**Mark-to-market (MTM)**|Valorisation d’une position au prix de marché courant (`mid`).|Un stock de `q = 5` à `mid = 100` vaut `500` en MTM.|
|**PnL**|Profit ou perte total : `cash + inventory * mid` (dans ce modèle simplifié).|Si tu as `cash = -500`, `q = 5` et `mid = 102`, ton PnL MTM vaut `+10`.|
|**Fill**|Exécution effective d’un de tes ordres (_bid_ ou _ask_).|Ton _bid_ est touché : un _fill_ acheteur se produit.|
|**Fill ratio**|Part des pas (ou opportunités) où un ordre est effectivement exécuté.|Utile pour voir si ton _spread_ est trop large (quasi aucun _fill_).|
|**Max drawdown**|Plus forte baisse pic-à-creux observée sur la courbe de PnL.|Le PnL monte à `+40`, redescend à `+10` : _drawdown_ de `30`.|

### Modélisation et microstructure

|**Terme**|**Définition courte**|**Exemple concret dans le simulateur**|
|---|---|---|
|**Processus de Poisson**|Modèle d’arrivées d’événements aléatoires indépendantes à taux moyen $\lambda$.|Plus $\lambda \cdot \Delta t$ est grand, plus la probabilité d’un _fill_ sur le pas monte.|
|**Adverse selection**|Biais où tes ordres sont exécutés surtout juste avant un mouvement défavorable.|Tu vends à `100`, puis le _mid_ grimpe à `103` : le _fill_ était « toxique ».|
|**Markout**|Évolution du _mid_ (ou du PnL ajusté) $h$ pas après un _fill_.|Mesure directe si tes exécutions précèdent des hausses ou baisses durables.|
|**Regime shift**|Changement brutal de régime de marché (ex. pic de $\sigma$ ou chute de $\kappa$).|Test de robustesse pour voir si des paramètres fixes décrochent.|
|**Seed**|Graine du générateur pseudo-aléatoire garantissant la reproductibilité.|Deux runs avec `seed = 42` produisent exactement le même _mid_ et les mêmes _fills_.|