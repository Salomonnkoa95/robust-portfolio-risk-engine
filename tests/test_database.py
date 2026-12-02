"""Tests de l'épreuve 2.1 : MarketDatabase. Lancer avec : python -m pytest -q"""

import numpy as np
import pandas as pd
import pytest

from src.database import MarketDatabase

TICKERS = ["AAPL", "MSFT", "JPM", "XOM"]


@pytest.fixture
def db():
    database = MarketDatabase(":memory:")
    yield database
    database.close()


def test_schema_has_composite_primary_key(db):
    info = db.conn.execute("PRAGMA table_info(daily_returns)").fetchall()
    # colonnes : (cid, name, type, notnull, default, pk)
    pk = {row[1]: row[5] for row in info if row[5] > 0}
    assert pk == {"trade_date": 1, "ticker": 2}
    assert all(row[3] == 1 for row in info)               # NOT NULL partout


def test_fallback_to_synthetic_without_network(db, monkeypatch):
    def no_network(*args, **kwargs):
        raise ConnectionError("pas de réseau")

    monkeypatch.setattr(MarketDatabase, "_download_returns", staticmethod(no_network))
    n_rows = db.ingest_data(TICKERS, n_days=300)
    assert db.source == "synthétique"
    assert n_rows == 300 * len(TICKERS)


def test_ingestion_is_idempotent(db):
    db.ingest_data(TICKERS, n_days=200)
    db.ingest_data(TICKERS, n_days=200)                    # INSERT OR REPLACE : aucun doublon
    count = db.conn.execute("SELECT COUNT(*) FROM daily_returns").fetchone()[0]
    assert count == 200 * len(TICKERS)


def test_returns_matrix_is_clean_and_sorted(db):
    db.ingest_data(TICKERS, n_days=250)
    matrix = db.fetch_returns_matrix()
    assert matrix.shape == (250, len(TICKERS))
    assert not matrix.isna().any().any()
    assert matrix.index.is_monotonic_increasing
    assert list(matrix.columns) == sorted(TICKERS)
    assert isinstance(matrix.index, pd.DatetimeIndex)


def test_fetch_filters_tickers(db):
    db.ingest_data(TICKERS, n_days=100)
    assert list(db.fetch_returns_matrix(["MSFT", "AAPL"]).columns) == ["AAPL", "MSFT"]


def test_factor_model_covariance():
    # Partie A : Sigma = sigma_F^2 beta beta^T + sigma_eps^2 I_n
    sigma_f, sigma_eps = 0.01, 0.012
    df = MarketDatabase.generate_factor_returns(TICKERS, n_days=400_000, sigma_f=sigma_f, sigma_eps=sigma_eps)
    beta = np.array(df.attrs["beta"])
    theoretical = sigma_f**2 * np.outer(beta, beta) + sigma_eps**2 * np.eye(len(TICKERS))
    empirical = np.cov(df.to_numpy(), rowvar=False, ddof=1)
    np.testing.assert_allclose(empirical, theoretical, atol=3e-6)
