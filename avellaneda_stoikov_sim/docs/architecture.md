# I. Paramètres du modèle et de la simulation

Sépare bien **les réglages de la stratégie** (ce que l’agent décide) et **les réglages de l’épisode** (ce que le monde lui impose).

|**Paramètre**|**Où il vit**|**Rôle intuitif**|**Effet si tu l’augmentes**|
|---|---|---|---|
|`gamma` ($\gamma$)|Stratégie|Aversion au risque d’inventaire|Quotes plus larges et biais plus fort vers `0` stock|
|`kappa` ($\kappa$)|Stratégie|Sensibilité des exécutions à la distance au _mid_|Exécutions plus rares dès qu’on s’éloigne du _mid_|
|`sigma` ($\sigma$)|Stratégie / Monde|Volatilité (agitation du _mid_)|Spread plus large, risque d’inventaire plus coûteux|
|`T`|Stratégie / Monde|Horizon total de l’épisode|Plus de marge temporelle au début ; s’épuise vers `0`|
|`q_max`|Garde-fou|Plafond de stock (`[-q_max, +q_max]`)|Coupe le côté qui aggrave l’exposition|
|`tick_size`|Marché|Pas minimal de prix|Arrondit les _quotes_ sur une grille discrète|
|`A`|Monde (`sim.py`)|Intensité de base des arrivées d’ordres|Plus de _fills_ potentiels à distance nulle|
|`n_steps`, `dt`|Monde (`sim.py`)|Résolution temporelle|Plus de finesse, mais temps de calcul plus long|
|`seed`|Monde (`sim.py`)|Graine aléatoire|Reproductibilité exacte d’un épisode|

# II. Classes et responsabilités

|**Classe / Structure**|**Fichier**|**Responsabilité unique**|**Ce qu’elle ne doit pas faire**|
|---|---|---|---|
|`ASParams`|`src/strategy.py`|Porter et valider les hyperparamètres|Contenir de la logique de tirage aléatoire|
|`AvellanedaStoikovStrategy`|`src/strategy.py`|Calculer `(bid, ask)` à partir de l’état courant|Modifier `cash`, `inventory` ou faire avancer le temps|
|Baselines (v1.1)|`src/strategy.py`|Fournir des points de comparaison (_FixedSpread_, _Skewed_)|Partager un état caché entre deux runs|

# III. Fonctions et ordre d’exécution

**lire l’état → décider → exécuter → mesurer**.

1. **`quotes(mid, inventory, tau) -> tuple[float, float]`** _(dans la stratégie)_
    
    - Entrées : prix central actuel, stock net, temps restant.
        
    - Étapes internes : sécuriser `tau` → calculer le centre décalé `r` → calculer le demi-écart → arrondir au `tick_size` → appliquer `q_max`.
        
    - Sortie : un couple `(bid, ask)` (avec un marqueur explicite si un côté est coupé).
        
2. **`simulate_episode(...) -> dict`** _(dans `src/sim.py`)_
    
    - Initialise `mid`, `inventory`, `cash` et les tableaux d’historique.
        
    - À chaque pas `t` : calcule `tau`, appelle `quotes`, mesure les distances au _mid_, tire d’éventuelles exécutions, met à jour `cash`/`inventory`, fait évoluer `mid`, enregistre le PnL.
        
3. **Fonctions de métriques** _(dans `src/metrics.py`, plus tard)_
    
    - Résument un dictionnaire d’historique en indicateurs : PnL final, variance/drawdown, temps passé à `q_max`, _markout_ post-trade.
        

# IV. Contrats, invariants et pièges à noter

- **Contrat de symétrie** : à `inventory == 0` et sans troncature `q_max`, `bid` et `ask` doivent être centrés autour de `mid` (à l’arrondi près).
    
- **Contrat de direction** : `inventory > 0` pousse les _quotes_ vers le bas (aider à vendre) ; `inventory < 0` vers le haut (aider à racheter).
    
- **Contrat de non-croisement** : quand les deux côtés sont actifs, on veut `bid < ask`.
    
- **Pièges classiques** :
    
    - Confondre _cash_ et PnL _mark-to-market_ (`cash + inventory * mid`).
        
    - Oublier de bloquer un côté quand `inventory` atteint `±q_max`.
        
    - Laisser `tau <= 0` casser une formule.