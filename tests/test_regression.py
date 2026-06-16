from __future__ import annotations

import numpy as np
import statsmodels.api as sm

from mfbootstrap.regression import fit_factor_model


def test_ols_recovers_simulated_alpha_and_beta():
    rng = np.random.default_rng(42)
    t = 240
    factors = rng.normal(0.0, 0.04, size=(t, 2))
    alpha = 0.003
    beta = np.array([0.8, -0.25])
    returns = alpha + factors @ beta + rng.normal(0.0, 0.01, size=t)
    result = fit_factor_model(returns[:, None], factors, min_obs=20)
    assert abs(result.alphas[0] - alpha) < 0.002
    np.testing.assert_allclose(result.betas[0], beta, atol=0.06)
    assert np.isfinite(result.tstats[0])


def test_hc3_matches_statsmodels():
    rng = np.random.default_rng(11)
    t = 80
    factors = rng.normal(size=(t, 2))
    y = 0.01 + factors @ np.array([0.3, -0.2]) + rng.normal(scale=0.5, size=t)
    ours = fit_factor_model(y[:, None], factors, min_obs=20, cov_type="hc3")
    sm_res = sm.OLS(y, sm.add_constant(factors)).fit().get_robustcov_results(cov_type="HC3")
    np.testing.assert_allclose(ours.se_alpha[0], sm_res.bse[0], rtol=1e-10, atol=1e-10)


def test_newey_west_matches_statsmodels_without_correction():
    rng = np.random.default_rng(12)
    t = 90
    factors = rng.normal(size=(t, 2))
    eps = np.zeros(t)
    shocks = rng.normal(scale=0.4, size=t)
    for i in range(1, t):
        eps[i] = 0.35 * eps[i - 1] + shocks[i]
    y = 0.01 + factors @ np.array([0.3, -0.2]) + eps
    ours = fit_factor_model(y[:, None], factors, min_obs=20, cov_type="nw", lags=3)
    sm_res = sm.OLS(y, sm.add_constant(factors)).fit().get_robustcov_results(
        cov_type="HAC", maxlags=3, use_correction=False
    )
    np.testing.assert_allclose(ours.se_alpha[0], sm_res.bse[0], rtol=1e-10, atol=1e-10)
