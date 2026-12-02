"""Tests des épreuves 2.2 et 2.3 : PortfolioRiskEngine. Lancer avec : python -m pytest -q"""

import numpy as np
import pytest
from scipy.optimize import minimize

from src.database import MarketDatabase
from src.risk_optimizer import PortfolioRiskEngine as Engine

TICKERS = ["A", "B", "C", "D", "E", "F"]


@pytest.fixture(scope="module")
def returns():
    return MarketDatabase.generate_factor_returns(TICKERS, n_days=600, seed=7)


# --------------------------------------------------------------------- 2.2
def test_shrunk_covariance_structure(returns):
    X = returns.to_numpy()
    S = np.cov(X, rowvar=False, ddof=1)
    alpha = 0.15
    sigma = Engine.shrunk_covariance(X, alpha)
    np.testing.assert_allclose(np.diag(sigma), np.diag(S))                 # variances conservées
    off = ~np.eye(len(TICKERS), dtype=bool)
    np.testing.assert_allclose(sigma[off], (1 - alpha) * S[off])           # covariances réduites
    np.testing.assert_allclose(sigma, sigma.T)


def test_shrinkage_bounds_condition_number():
    # Partie A : matrice quasi singulière (deux actifs presque identiques)
    rng = np.random.default_rng(0)
    base = rng.normal(size=(300, 3))
    X = np.column_stack([base, base[:, 0] + 1e-6 * rng.normal(size=300)])
    S = np.cov(X, rowvar=False, ddof=1)
    sigma = Engine.shrunk_covariance(X, alpha=0.15)
    assert np.linalg.cond(S) > 1e9
    assert np.linalg.cond(sigma) < 100


def test_gmv_closed_form_matches_numerical_optimum(returns):
    cov = Engine.shrunk_covariance(returns.to_numpy())
    n = cov.shape[0]
    scaled = cov / np.mean(np.diag(cov))                      # même optimum, objectif d'ordre 1
    res = minimize(lambda w: 0.5 * w @ scaled @ w, np.full(n, 1 / n), method="SLSQP",
                   constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},), options={"ftol": 1e-15})
    np.testing.assert_allclose(Engine.gmv_weights(cov), res.x, atol=1e-5)


def test_max_sharpe_respects_constraints(returns):
    engine = Engine(returns, max_weight=0.40)
    w = engine.optimize_max_sharpe(engine.returns[:252])
    assert w.sum() == pytest.approx(1.0)
    assert np.all(w >= 0) and np.all(w <= 0.40 + 1e-9)

    # Aucun portefeuille admissible tiré au hasard ne fait mieux
    X = engine.returns[:252]
    mu, cov = X.mean(axis=0), Engine.shrunk_covariance(X)
    sharpe = lambda v: (v @ mu) / np.sqrt(v @ cov @ v)
    rng = np.random.default_rng(1)
    for _ in range(2000):
        v = rng.dirichlet(np.ones(len(w)))
        if v.max() <= 0.40:
            assert sharpe(v) <= sharpe(w) + 1e-9


def test_incompatible_weight_bound():
    with pytest.raises(ValueError):
        Engine(np.zeros((10, 2)), max_weight=0.40)          # 2 x 0.40 < 1


def test_var_cvar_known_sample():
    r = np.linspace(-0.10, 0.09, 20)                          # 20 rendements équi-espacés
    var, cvar = Engine.compute_var_cvar(r, alpha=0.10)
    q = np.quantile(r, 0.10)
    assert var == pytest.approx(-q)
    assert cvar == pytest.approx(-r[r <= q].mean())
    assert var > 0 and cvar >= var                            # la CVaR est toujours au moins la VaR


# --------------------------------------------------------------------- 2.3
def test_kupiec_matches_closed_formula():
    N, x, alpha = 500, 40, 0.05
    realized = np.zeros(N)
    realized[:x] = -1.0                                       # x dépassements exactement
    k = Engine.kupiec_pof_test(realized, np.full(N, 0.5), alpha)
    p = x / N
    lr = -2 * ((N - x) * np.log((1 - alpha) / (1 - p)) + x * np.log(alpha / p))
    assert k["n_violations"] == x
    assert k["lr_pof"] == pytest.approx(lr)
    assert k["reject_h0"] is True                             # 8 % de dépassements : rejet attendu


def test_kupiec_perfect_calibration_gives_zero():
    N = 200
    realized = np.zeros(N)
    realized[:10] = -1.0                                      # p_hat = 5 % = alpha
    k = Engine.kupiec_pof_test(realized, np.full(N, 0.5), 0.05)
    assert k["lr_pof"] == pytest.approx(0.0, abs=1e-12)
    assert k["p_value"] == pytest.approx(1.0)


@pytest.mark.parametrize("x", [0, 250])
def test_kupiec_degenerate_cases_are_finite(x):
    N = 250
    realized = np.zeros(N)
    realized[:x] = -1.0
    k = Engine.kupiec_pof_test(realized, np.full(N, 0.5), 0.05)
    assert np.isfinite(k["lr_pof"]) and np.isfinite(k["p_value"])
    assert k["reject_h0"] is True


def test_backtest_has_no_data_leakage(returns):
    window, t0 = 252, 400
    base = Engine(returns).run_out_of_sample_backtest(window=window)

    shocked = returns.copy()
    shocked.iloc[t0] = 0.5                                    # choc énorme le jour t0
    after = Engine(shocked).run_out_of_sample_backtest(window=window)

    k0 = t0 - window                                          # position du jour t0 dans le backtest
    # Les prévisions jusqu'au jour t0 inclus n'ont pas pu voir le choc...
    np.testing.assert_array_equal(base["var_forecasts"][: k0 + 1], after["var_forecasts"][: k0 + 1])
    # ...mais celle du lendemain l'intègre bien
    assert after["var_forecasts"][k0 + 1] != base["var_forecasts"][k0 + 1]


def test_backtest_output_shapes(returns):
    res = Engine(returns).run_out_of_sample_backtest(window=252, alpha=0.05)
    n_oos = len(returns) - 252
    assert res["realized"].shape == res["var_forecasts"].shape == (n_oos,)
    assert res["weights"].shape == (n_oos, len(TICKERS))
    np.testing.assert_allclose(res["weights"].sum(axis=1), 1.0)
    assert np.all(res["var_forecasts"] > 0)
