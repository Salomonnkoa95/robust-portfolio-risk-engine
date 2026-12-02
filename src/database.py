"""
robust-portfolio-risk-engine · src/database.py

Épreuve 2.1 : MarketDatabase — stockage SQLite des log-rendements journaliers.
Ingestion via yfinance, avec repli automatique sur un modèle à un facteur
R_{t,i} = beta_i F_t + eps_{t,i} quand le réseau (ou yfinance) n'est pas disponible.
"""

import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_returns (
    trade_date TEXT NOT NULL,
    ticker     TEXT NOT NULL,
    log_return REAL NOT NULL,
    PRIMARY KEY (trade_date, ticker)
)
"""


class MarketDatabase:
    def __init__(self, db_path: str = "data/market_data.db") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.source: Optional[str] = None          # "yfinance" ou "synthétique"
        self._init_schema()

    # ------------------------------------------------------------------ schéma
    def _init_schema(self) -> None:
        with self.conn:                            # commit automatique
            self.conn.execute(SCHEMA)

    # --------------------------------------------------------------- ingestion
    def ingest_data(self, tickers: List[str], n_days: int = 1000) -> int:
        """Télécharge (ou simule) les log-rendements et les insère en lot.
        Renvoie le nombre de lignes insérées."""
        try:
            returns = self._download_returns(tickers, n_days)
            self.source = "yfinance"
        except Exception:                          # pas de réseau, yfinance absent, données vides
            returns = self.generate_factor_returns(tickers, n_days)
            self.source = "synthétique"

        # Format long : une ligne (trade_date, ticker, log_return) par case de la matrice
        long = (
            returns.rename_axis("trade_date")
            .reset_index()
            .melt(id_vars="trade_date", var_name="ticker", value_name="log_return")
            .dropna()
        )
        rows = list(
            zip(
                pd.to_datetime(long["trade_date"]).dt.strftime("%Y-%m-%d"),
                long["ticker"].astype(str),
                long["log_return"].astype(float),
            )
        )
        with self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO daily_returns (trade_date, ticker, log_return) VALUES (?, ?, ?)",
                rows,
            )
        return len(rows)

    @staticmethod
    def _download_returns(tickers: List[str], n_days: int) -> pd.DataFrame:
        import yfinance as yf                      # import local : absent => repli synthétique

        start = date.today() - timedelta(days=int(n_days * 1.5) + 30)
        prices = yf.download(tickers, start=start.isoformat(), auto_adjust=True, progress=False)["Close"]
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(tickers[0])
        prices = prices[tickers].dropna(how="any").tail(n_days + 1)

        log_returns = np.log(prices / prices.shift(1)).dropna(how="any")   # ln(P_t / P_{t-1})
        if len(log_returns) < n_days // 2:
            raise ValueError("Historique yfinance insuffisant")
        log_returns.index = pd.to_datetime(log_returns.index)
        return log_returns

    @staticmethod
    def generate_factor_returns(
        tickers: List[str],
        n_days: int = 1000,
        mu_f: float = 4e-4,
        sigma_f: float = 0.01,
        sigma_eps: float = 0.012,
        seed: int = 42,
        end: str = "2026-11-30",
    ) -> pd.DataFrame:
        """Modèle à un facteur : R_{t,i} = beta_i F_t + eps_{t,i},
        F_t ~ N(mu_f, sigma_f^2), eps_{t,i} ~ N(0, sigma_eps^2), indépendants.
        Covariance théorique : sigma_f^2 beta beta^T + sigma_eps^2 I_n."""
        rng = np.random.default_rng(seed)
        n = len(tickers)
        beta = rng.uniform(0.6, 1.4, size=n)
        factor = rng.normal(mu_f, sigma_f, size=(n_days, 1))
        eps = rng.normal(0.0, sigma_eps, size=(n_days, n))
        returns = factor * beta + eps                          # (T, 1) * (n,) -> (T, n)

        dates = pd.bdate_range(end=end, periods=n_days)        # jours ouvrés
        df = pd.DataFrame(returns, index=dates, columns=tickers)
        df.attrs["beta"] = beta.tolist()                       # bêtas simulés (utile aux tests)
        return df

    # ----------------------------------------------------------------- lecture
    def fetch_returns_matrix(self, tickers: Optional[List[str]] = None) -> pd.DataFrame:
        """Matrice (T x n) des log-rendements : dates en lignes, tickers en colonnes."""
        query = "SELECT trade_date, ticker, log_return FROM daily_returns"
        params: tuple = ()
        if tickers:
            query += f" WHERE ticker IN ({','.join('?' * len(tickers))})"
            params = tuple(tickers)
        query += " ORDER BY trade_date ASC, ticker ASC"

        long = pd.read_sql_query(query, self.conn, params=params)
        matrix = long.pivot(index="trade_date", columns="ticker", values="log_return")
        matrix = matrix.dropna(how="any")                     # matrice propre, sans valeurs manquantes
        matrix.index = pd.to_datetime(matrix.index)
        matrix.index.name = "trade_date"
        matrix.columns.name = None
        return matrix

    # ---------------------------------------------------------------- utilitaires
    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "MarketDatabase":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
