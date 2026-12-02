"""
robust-portfolio-risk-engine · main.py

1) Ingestion SQL des log-rendements (yfinance, ou modèle factoriel synthétique hors ligne)
2) Estimation robuste : covariance régularisée par shrinkage, allocation max-Sharpe (SLSQP)
3) Backtest hors-échantillon glissant de la VaR (fenêtre de 252 jours, sans fuite d'information)
4) Test de Kupiec et décision statistique -> assets/var_backtest.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas d'affichage écran : on sauvegarde seulement le PNG
import matplotlib.pyplot as plt
import numpy as np

from src.database import MarketDatabase
from src.risk_optimizer import PortfolioRiskEngine

TICKERS = ["AAPL", "MSFT", "JPM", "XOM", "JNJ", "PG"]
N_DAYS = 1000
WINDOW = 252
ALPHA = 0.05


def plot_backtest(backtest: dict, alpha: float, out_path: Path) -> None:
    dates = backtest["dates"]
    realized = backtest["realized"]
    var_f = backtest["var_forecasts"]
    breaches = realized < -var_f

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(dates, realized, color="#4c72b0", linewidth=0.8, label="Rendement réalisé du portefeuille")
    ax.plot(dates, -var_f, color="#c44e52", linewidth=1.2, label=f"−VaR prévue à {1 - alpha:.0%}")
    ax.scatter(dates[breaches], realized[breaches], color="black", s=14, zorder=3,
               label=f"Dépassements ({breaches.sum()})")
    ax.axhline(0.0, color="grey", linewidth=0.5)
    ax.set_title("Backtest hors-échantillon de la VaR (fenêtre glissante de 252 jours)")
    ax.set_ylabel("Log-rendement journalier")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    # ---------------------------------------------------------------- 1) Ingestion
    with MarketDatabase("data/market_data.db") as db:
        n_rows = db.ingest_data(TICKERS, n_days=N_DAYS)
        returns = db.fetch_returns_matrix(TICKERS)
        source = db.source
    print(f"\n=== 1) Ingestion SQL ({source}) ===")
    print(f"{n_rows} lignes insérées · matrice {returns.shape[0]} jours x {returns.shape[1]} actifs")
    print(f"Période : {returns.index[0].date()} -> {returns.index[-1].date()}")

    # ----------------------------------------------------- 2) Estimation et allocation
    engine = PortfolioRiskEngine(returns, shrinkage=0.15, max_weight=0.40)
    train = engine.returns[:WINDOW]
    S = np.cov(train, rowvar=False, ddof=1)
    sigma_shrunk = engine.shrunk_covariance(train, alpha=0.15)
    w_sharpe = engine.optimize_max_sharpe(train)
    w_gmv = engine.gmv_weights(sigma_shrunk)

    print("\n=== 2) Estimation sur les 252 premiers jours ===")
    print(f"Conditionnement : kappa(S) = {np.linalg.cond(S):.2f}  ->  kappa(Sigma_alpha) = {np.linalg.cond(sigma_shrunk):.2f}")
    print(f"{'Actif':<8}{'Max-Sharpe':>12}{'GMV':>10}")
    for ticker, ws, wg in zip(engine.tickers, w_sharpe, w_gmv):
        print(f"{ticker:<8}{ws:>12.3f}{wg:>10.3f}")

    # ------------------------------------------------------ 3) Backtest hors-échantillon
    backtest = engine.run_out_of_sample_backtest(window=WINDOW, alpha=ALPHA)
    k = backtest["kupiec"]
    print("\n=== 3) Backtest hors-échantillon (VaR gaussienne à 95 %) ===")
    print(f"Jours testés : {int(k['n_obs'])} · VaR moyenne prévue : {backtest['var_forecasts'].mean():.4%}")
    print(f"VaR historique réalisée : {backtest['historical_var']:.4%} · CVaR historique : {backtest['historical_cvar']:.4%}")

    # ------------------------------------------------------------- 4) Test de Kupiec
    print("\n=== 4) Test de Kupiec (proportion of failures) ===")
    print(f"Dépassements observés : {int(k['n_violations'])} / attendus : {k['expected_violations']:.1f}"
          f"  (taux {k['violation_rate']:.2%} pour alpha = {ALPHA:.0%})")
    print(f"LR_POF = {k['lr_pof']:.4f} · p-value = {k['p_value']:.4f}")
    if k["reject_h0"]:
        print(f"Décision : on REJETTE H0 au seuil de {ALPHA:.0%} -> modèle de VaR mal calibré.")
    else:
        print(f"Décision : on NE REJETTE PAS H0 au seuil de {ALPHA:.0%} -> fréquence de dépassements compatible avec {ALPHA:.0%}.")

    out = Path("assets/var_backtest.png")
    plot_backtest(backtest, ALPHA, out)
    print(f"\nGraphique sauvegardé : {out}")


if __name__ == "__main__":
    main()
