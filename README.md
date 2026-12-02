# robust-portfolio-risk-engine

Moteur de gestion quantitative du risque de portefeuille en Python (NumPy / SciPy / pandas / SQLite) :

- **stockage SQL** des log-rendements journaliers, ingérés via yfinance ou, hors ligne, simulés par un **modèle à un facteur** ;
- **covariance robuste** par shrinkage vers la diagonale et **allocation max-Sharpe** sous contraintes (SLSQP) ;
- **VaR et CVaR** historiques ;
- **backtest hors-échantillon** de la VaR en fenêtre glissante, **sans fuite d'information**, validé par le **test de Kupiec**.

---

## Résultats

Paramètres : 6 actifs (`AAPL`, `MSFT`, `JPM`, `XOM`, `JNJ`, `PG`), 1 000 jours, fenêtre glissante de 252 jours, VaR à 95 % ($`\alpha = 0{,}05`$), shrinkage $`\alpha = 0{,}15`$, poids plafonnés à 40 %, rééquilibrage tous les 21 jours.

> **Données.** Les résultats ci-dessous ont été produits hors ligne : le moteur a donc basculé automatiquement sur le générateur factoriel synthétique. Les tickers ne sont alors que des étiquettes. Avec un accès réseau et `yfinance` installé, `python main.py` télécharge les vrais cours de clôture.

### Allocation sur les 252 premiers jours

Le shrinkage fait passer le nombre de conditionnement de $`\kappa(S) = 6{,}35`$ à $`\kappa(\Sigma_\alpha) = 4{,}89`$.

| Actif | Max-Sharpe (bornes 0–40 %) | Variance minimale (GMV) |
|---|---:|---:|
| AAPL | 0,0 % | 12,0 % |
| JNJ | 40,0 % | 28,8 % |
| JPM | 0,0 % | 7,1 % |
| MSFT | 20,0 % | 30,8 % |
| PG | 40,0 % | 5,0 % |
| XOM | 0,0 % | 16,4 % |

### Backtest hors-échantillon de la VaR à 95 %

| Indicateur | Valeur |
|---|---:|
| Jours testés | 748 |
| VaR gaussienne moyenne prévue | 2,06 % |
| VaR historique réalisée | 2,20 % |
| CVaR historique réalisée | 2,80 % |
| Dépassements observés / attendus | 44 / 37,4 |
| Taux de dépassement | 5,88 % |
| Statistique $`LR_{POF}`$ | 1,163 |
| p-value | 0,281 |

**Décision : on ne rejette pas $`H_0 : p = 5\%`$** (p-value de 0,28 > 0,05). La fréquence des dépassements est compatible avec le niveau de VaR annoncé.

![Backtest de la VaR](assets/var_backtest.svg)

Sortie console complète : [`results/main_output.txt`](results/main_output.txt).

---

## Lancer le projet

```bash
git clone https://github.com/Salomonnkoa95/robust-portfolio-risk-engine.git
cd robust-portfolio-risk-engine
pip install -r requirements.txt

python main.py          # ingestion SQL, allocation, backtest, Kupiec, assets/var_backtest.png
python -m pytest -q     # 18 tests unitaires
```

`yfinance` est facultatif : s'il est absent ou si le réseau est indisponible, les données sont simulées.

## Structure du dépôt

```
robust-portfolio-risk-engine/
├── src/
│   ├── database.py           # MarketDatabase : SQLite, ingestion, matrice des rendements
│   └── risk_optimizer.py     # PortfolioRiskEngine : shrinkage, max-Sharpe, VaR/CVaR, Kupiec, backtest
├── tests/
│   ├── test_database.py
│   └── test_risk_optimizer.py
├── assets/
│   └── var_backtest.svg      # graphique du backtest (main.py le génère aussi en PNG)
├── results/
│   └── main_output.txt       # sortie de main.py
├── main.py                   # orchestration des 4 étapes
└── requirements.txt
```

| Méthode | Rôle |
|---|---|
| `MarketDatabase._init_schema()` | Table `daily_returns` avec clé primaire composite `(trade_date, ticker)` |
| `MarketDatabase.ingest_data(tickers, n_days)` | yfinance ou modèle factoriel, insertion en lot `executemany` + `INSERT OR REPLACE` |
| `MarketDatabase.fetch_returns_matrix()` | Requête `ORDER BY trade_date, ticker` puis pivot en matrice $`T \times n`$ sans valeurs manquantes |
| `PortfolioRiskEngine.shrunk_covariance(returns, alpha)` | $`\Sigma_\alpha = (1-\alpha)S + \alpha\,\mathrm{diag}(S)`$ |
| `PortfolioRiskEngine.optimize_max_sharpe(train_returns)` | Max-Sharpe par SLSQP, $`\sum_i w_i = 1`$, $`0 \le w_i \le 0{,}40`$ |
| `PortfolioRiskEngine.compute_var_cvar(port_returns, alpha)` | VaR et CVaR historiques en pertes positives |
| `PortfolioRiskEngine.kupiec_pof_test(realized, var, alpha)` | Statistique $`LR_{POF}`$, p-value et décision |
| `PortfolioRiskEngine.run_out_of_sample_backtest(window, alpha)` | Backtest glissant sans fuite d'information |

---

## Fondements mathématiques

### 1. Covariance d'un modèle à un facteur

On pose $`R_{t,i} = \beta_i F_t + \varepsilon_{t,i}`$ avec $`F_t \sim \mathcal{N}(\mu_F, \sigma_F^2)`$, $`\varepsilon_{t,i} \sim \mathcal{N}(0, \sigma_\varepsilon^2)`$, toutes ces variables étant mutuellement indépendantes. Par bilinéarité de la covariance :

```math
\mathrm{Cov}(R_{t,i}, R_{t,j}) = \beta_i\beta_j\,\mathrm{Var}(F_t) + \beta_i\,\mathrm{Cov}(F_t, \varepsilon_{t,j}) + \beta_j\,\mathrm{Cov}(\varepsilon_{t,i}, F_t) + \mathrm{Cov}(\varepsilon_{t,i}, \varepsilon_{t,j}).
```

Les deux termes croisés sont nuls par indépendance, et $`\mathrm{Cov}(\varepsilon_{t,i}, \varepsilon_{t,j}) = \sigma_\varepsilon^2\,\mathbb{1}_{i=j}`$. D'où $`\mathrm{Cov}(R_{t,i}, R_{t,j}) = \sigma_F^2\,\beta_i\beta_j + \sigma_\varepsilon^2\,\delta_{ij}`$, soit sous forme matricielle :

```math
\Sigma = \sigma_F^2\,\beta\beta^\top + \sigma_\varepsilon^2\,I_n.
```

Un test unitaire vérifie cette formule sur 400 000 jours simulés.

### 2. Pourquoi une clé primaire composite `(trade_date, ticker)`

Un rendement est identifié par **une date et un actif** : c'est la clé naturelle de la donnée. La déclarer comme clé primaire impose au niveau de la base qu'il existe au plus un rendement par actif et par jour. Avec un simple identifiant auto-incrémenté, réingérer les mêmes données créerait silencieusement des doublons, qui fausseraient ensuite les moyennes et les covariances. La clé composite permet aussi à `INSERT OR REPLACE` de rendre l'ingestion **idempotente**, et elle crée un index qui accélère les requêtes triées par date.

### 3. Shrinkage spectral et conditionnement

$`S`$ est symétrique semi-définie positive, donc diagonalisable en base orthonormée : $`S = Q\Lambda Q^\top`$ avec $`\lambda_1 \ge \dots \ge \lambda_n \ge 0`$. Comme $`I_n = QQ^\top`$ :

```math
\Sigma_\alpha = (1-\alpha)S + \alpha\sigma^2 I_n = Q\big((1-\alpha)\Lambda + \alpha\sigma^2 I_n\big)Q^\top .
```

$`\Sigma_\alpha`$ a donc les mêmes vecteurs propres que $`S`$ et pour valeurs propres $`\mu_i = (1-\alpha)\lambda_i + \alpha\sigma^2`$. Même si $`\lambda_n \approx 0`$, on a $`\mu_n \ge \alpha\sigma^2 > 0`$, d'où :

```math
\kappa(\Sigma_\alpha) = \frac{(1-\alpha)\lambda_1 + \alpha\sigma^2}{(1-\alpha)\lambda_n + \alpha\sigma^2} \le 1 + \frac{(1-\alpha)\lambda_1}{\alpha\sigma^2} < \infty .
```

Le code rétrécit vers $`F = \mathrm{diag}(S)`$ plutôt que vers $`\sigma^2 I_n`$, ce qui conserve les variances de chaque actif. Le même raisonnement s'applique grâce à l'inégalité de Weyl : $`\lambda_{\min}(\Sigma_\alpha) \ge \alpha \min_i S_{ii} > 0`$. Un test construit une matrice presque singulière ($`\kappa(S) > 10^9`$) et vérifie qu'après shrinkage $`\kappa(\Sigma_\alpha) < 100`$.

### 4. Portefeuille de variance minimale (GMV)

On minimise $`\tfrac12 w^\top \Sigma w`$ sous la contrainte $`\mathbf{1}^\top w = 1`$. Le Lagrangien s'écrit :

```math
\mathcal{L}(w, \gamma) = \tfrac12\, w^\top \Sigma w - \gamma\,(\mathbf{1}^\top w - 1).
```

La condition du premier ordre $`\nabla_w \mathcal{L} = \Sigma w - \gamma\mathbf{1} = 0`$ donne $`w = \gamma\,\Sigma^{-1}\mathbf{1}`$. En injectant dans la contrainte, $`\gamma\,\mathbf{1}^\top\Sigma^{-1}\mathbf{1} = 1`$, d'où :

```math
w_{GMV} = \frac{\Sigma^{-1}\mathbf{1}}{\mathbf{1}^\top \Sigma^{-1}\mathbf{1}} .
```

$`\Sigma`$ étant définie positive, le problème est strictement convexe : ce point critique est l'unique minimum global, et $`\mathbf{1}^\top\Sigma^{-1}\mathbf{1} > 0`$. Le code calcule $`\Sigma^{-1}\mathbf{1}`$ par `np.linalg.solve`, sans inverser la matrice, et un test vérifie que la formule coïncide avec l'optimum numérique de SLSQP.

### 5. Test de Kupiec (proportion of failures)

On note $`I_t = \mathbb{1}\{R_{p,t} < -\mathrm{VaR}_t(\alpha)\}`$ et $`x = \sum_{t=1}^{N} I_t`$. Sous l'hypothèse d'indépendance des dépassements, $`X \sim \mathcal{B}(N, p)`$ :

```math
L(p; x, N) = \binom{N}{x} p^{x} (1-p)^{N-x}, \qquad \ell(p) = \ln\binom{N}{x} + x\ln p + (N-x)\ln(1-p).
```

**EMV.** $`\ell'(p) = \dfrac{x}{p} - \dfrac{N-x}{1-p} = 0`$ donne $`x(1-p) = (N-x)p`$, soit $`\hat{p} = x/N`$. C'est bien un maximum car $`\ell''(p) = -\dfrac{x}{p^2} - \dfrac{N-x}{(1-p)^2} < 0`$.

**Statistique du rapport de vraisemblance.** Pour $`H_0 : p = \alpha`$ contre $`H_1 : p \ne \alpha`$, le coefficient binomial se simplifie dans le rapport :

```math
LR_{POF} = -2\ln\frac{L(\alpha; x, N)}{L(\hat{p}; x, N)} = -2\left\{(N-x)\ln\frac{1-\alpha}{1-\hat{p}} + x\ln\frac{\alpha}{\hat{p}}\right\}.
```

**Théorème de Wilks.** Sous $`H_0`$ et sous des conditions de régularité (modèle identifiable, paramètre à l'intérieur de l'espace), $`-2\ln\Lambda`$ converge en loi vers un $`\chi^2`$ dont le nombre de degrés de liberté est la différence des dimensions des espaces de paramètres. Ici $`\dim\Theta - \dim\Theta_0 = 1 - 0 = 1`$, donc $`LR_{POF} \to \chi^2(1)`$ quand $`N \to \infty`$.

**Règle de décision.** p-value $`= 1 - F_{\chi^2(1)}(LR_{POF})`$. On rejette $`H_0`$ au seuil de 5 % si la p-value est inférieure à 0,05, c'est-à-dire si $`LR_{POF} > 3{,}841`$.

**Cas dégénérés.** Si $`x = 0`$ ou $`x = N`$, l'un des termes contient $`0 \cdot \ln 0`$. Avec la convention $`0 \ln 0 = 0`$ (limite de $`p\ln p`$ en 0), le code utilise `scipy.special.xlogy`, ce qui donne par exemple $`LR_{POF} = -2N\ln(1-\alpha)`$ pour $`x = 0`$.

---

## Choix d'implémentation

- **Aucune fuite d'information** : pour prévoir la VaR du jour $`t`$, la moyenne, la covariance régularisée et les poids sont estimés sur `R[t - window : t]`, la ligne $`t`$ étant exclue. Un test applique un choc énorme au jour $`t_0`$ et vérifie que toutes les prévisions jusqu'à $`t_0`$ inclus restent identiques, alors que celle du lendemain change.
- **VaR paramétrique gaussienne** : $`\mathrm{VaR}_t = -w^\top\hat{\mu} + z_{1-\alpha}\sqrt{w^\top\Sigma_\alpha w}`$, avec $`z_{0,95} \approx 1{,}645`$.
- **Rééquilibrage tous les 21 jours** (environ un mois), toujours sur la seule fenêtre passée. La VaR, elle, est recalculée chaque jour.
- **Insertion en lot** (`executemany`), une seule transaction, et ingestion idempotente grâce à `INSERT OR REPLACE`.
- **Estimateurs sans biais** : `np.cov(..., rowvar=False, ddof=1)`.
- **Repli automatique hors ligne** : toute erreur de téléchargement (réseau, `yfinance` absent, données vides) bascule sur le modèle factoriel, ce qui rend le projet reproductible partout.

## Limites et pistes d'amélioration

- **Intensité de shrinkage fixe** ($`\alpha = 0{,}15`$) : l'estimateur de **Ledoit-Wolf** choisit l'intensité optimale à partir des données.
- **Kupiec ne teste que la fréquence** des dépassements : le test de **Christoffersen** vérifie aussi leur indépendance (pas de grappes de pertes).
- **Hypothèse gaussienne** : sur données réelles, les queues épaisses appellent une VaR Student-t, historique filtrée ou un modèle GARCH.
- **Rendements logarithmiques** : le rendement d'un portefeuille n'est qu'approximativement $`w^\top r_t`$, ce qui est négligeable à l'échelle journalière.
- Pas de coûts de transaction dans l'allocation.

---

## Auteur

**Salomon ATANGANA** — L3 MIASHS, parcours Mathématiques appliquées, Université Paris Nanterre
[LinkedIn](https://www.linkedin.com/in/salomonnkoa)

Licence MIT.
