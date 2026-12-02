"""
robust-portfolio-risk-engine · src/risk_optimizer.py

Épreuve 2.2 : shrinkage de la covariance, allocation max-Sharpe (SLSQP), VaR / CVaR historiques
Épreuve 2.3 : test de Kupiec (proportion of failures) et backtest hors-échantillon sans fuite
"""

from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import xlogy
from scipy.stats import chi2, norm


class PortfolioRiskEngine:
    def __init__(
        self,
        returns: Union[pd.DataFrame, np.ndarray],
        shrinkage: float = 0.15,
        max_weight: float = 0.40,
        risk_free: float = 0.0,
    ) -> None:
        if isinstance(returns, pd.DataFrame):
            self.dates: Optional[pd.Index] = returns.index
            self.tickers = list(returns.columns)
            self.returns = returns.to_numpy(dtype=float)
        else:
            self.dates = None
            self.returns = np.asarray(returns, dtype=float)
            self.tickers = [f"asset_{i}" for i in range(self.returns.shape[1])]

        n = self.returns.shape[1]
        if n * max_weight < 1.0:
            raise ValueError("Contraintes incompatibles : n * max_weight < 1")
        self.shrinkage = shrinkage
        self.max_weight = max_weight
        self.risk_free = risk_free                 # taux sans risque journalier

    # ------------------------------------------------------------------ 2.2
    @staticmethod
    def shrunk_covariance(returns: np.ndarray, alpha: float = 0.15) -> np.ndarray:
        """Sigma_alpha = (1 - alpha) S + alpha F, avec F = diag(S)."""
        S = np.cov(returns, rowvar=False, ddof=1)  # colonnes = actifs
        F = np.diag(np.diag(S))                    # cible : variances seules, covariances à 0
        return (1.0 - alpha) * S + alpha * F

    @staticmethod
    def gmv_weights(cov: np.ndarray) -> np.ndarray:
        """Portefeuille de variance minimale (sans bornes) : Sigma^-1 1 / (1^T Sigma^-1 1)."""
        x = np.linalg.solve(cov, np.ones(cov.shape[0]))  # Sigma^-1 1 sans inverser la matrice
        return x / x.sum()

    def optimize_max_sharpe(self, train_returns: np.ndarray) -> np.ndarray:
        """Maximise (w.mu - r_f) / sqrt(w^T Sigma w) sous sum(w) = 1 et 0 <= w_i <= max_weight."""
        mu = train_returns.mean(axis=0)
        cov = self.shrunk_covariance(train_returns, self.shrinkage)
        n = len(mu)

        def neg_sharpe(w: np.ndarray) -> float:
            return -(w @ mu - self.risk_free) / np.sqrt(w @ cov @ w)

        result = minimize(
            neg_sharpe,
            x0=np.full(n, 1.0 / n),                                    # départ équipondéré
            method="SLSQP",
            bounds=[(0.0, self.max_weight)] * n,
            constraints=({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},),
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if not result.success:
            raise RuntimeError(f"SLSQP n'a pas convergé : {result.message}")
        w = np.clip(result.x, 0.0, None)           # supprime les -1e-17 numériques
        return w / w.sum()

    @staticmethod
    def compute_var_cvar(port_returns: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
        """VaR et CVaR historiques, exprimées en pertes positives."""
        r = np.asarray(port_returns, dtype=float)
        q = np.quantile(r, alpha)                  # quantile à 5 % des rendements
        var = -q
        cvar = -r[r <= q].mean()                   # perte moyenne au-delà de la VaR
        return float(var), float(cvar)

    # ------------------------------------------------------------------ 2.3
    @staticmethod
    def kupiec_pof_test(
        realized_returns: np.ndarray, var_forecasts: np.ndarray, alpha: float = 0.05
    ) -> Dict[str, float]:
        """Test du rapport de vraisemblance de Kupiec (POF) : H0 p = alpha contre H1 p != alpha."""
        realized = np.asarray(realized_returns, dtype=float)
        var_f = np.asarray(var_forecasts, dtype=float)
        if realized.shape != var_f.shape:
            raise ValueError("realized_returns et var_forecasts doivent avoir la même taille")

        violations = realized < -var_f             # I_t = 1{R_t < -VaR_t}
        n_obs = violations.size
        x = int(violations.sum())
        p_hat = x / n_obs                          # EMV non contraint

        # xlogy(a, b) = a * ln(b), avec la convention 0 * ln(0) = 0 : gère x = 0 et x = N
        loglik_h0 = xlogy(n_obs - x, 1.0 - alpha) + xlogy(x, alpha)
        loglik_h1 = xlogy(n_obs - x, 1.0 - p_hat) + xlogy(x, p_hat)
        lr_pof = max(-2.0 * (loglik_h0 - loglik_h1), 0.0)
        p_value = 1.0 - chi2.cdf(lr_pof, df=1)

        return {
            "n_obs": float(n_obs),
            "n_violations": float(x),
            "expected_violations": float(alpha * n_obs),
            "violation_rate": float(p_hat),
            "lr_pof": float(lr_pof),
            "p_value": float(p_value),
            "reject_h0": bool(p_value < alpha),
        }

    def run_out_of_sample_backtest(
        self, window: int = 252, alpha: float = 0.05, rebalance_every: int = 21
    ) -> Dict[str, object]:
        """Backtest glissant : à chaque date t, poids, moyenne et covariance sont estimés
        sur R[t - window : t] (indice t exclu), puis confrontés au rendement réalisé R[t]."""
        R = self.returns
        T, n = R.shape
        if T <= window:
            raise ValueError("Historique trop court pour la fenêtre demandée")

        z = norm.ppf(1.0 - alpha)                  # ≈ 1.645 pour alpha = 5 %
        n_oos = T - window
        var_forecasts = np.empty(n_oos)
        realized = np.empty(n_oos)
        weights = np.empty((n_oos, n))
        w = None

        for k, t in enumerate(range(window, T)):
            train = R[t - window:t]                # PIÈGE ÉLIMINATOIRE : la ligne t n'est jamais vue
            if w is None or k % rebalance_every == 0:
                w = self.optimize_max_sharpe(train)

            mu = train.mean(axis=0)
            cov = self.shrunk_covariance(train, self.shrinkage)
            var_forecasts[k] = -(w @ mu) + z * np.sqrt(w @ cov @ w)   # VaR gaussienne du jour t
            realized[k] = R[t] @ w                                     # rendement réalisé le jour t
            weights[k] = w

        hist_var, hist_cvar = self.compute_var_cvar(realized, alpha)
        return {
            "dates": None if self.dates is None else self.dates[window:],
            "realized": realized,
            "var_forecasts": var_forecasts,
            "weights": weights,
            "historical_var": hist_var,
            "historical_cvar": hist_cvar,
            "kupiec": self.kupiec_pof_test(realized, var_forecasts, alpha),
        }
