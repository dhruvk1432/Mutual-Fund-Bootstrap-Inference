from __future__ import annotations

import numpy as np

from mfbootstrap.bootstrap import (
    bootstrap_pvalue,
    cross_sectional_residual_bootstrap,
    mammen_weights,
    order_statistics,
)


def test_mammen_two_point_moments_are_correct():
    rng = np.random.default_rng(123)
    w = mammen_weights(rng, (1_000_000,))
    assert abs(np.mean(w)) < 0.003
    assert abs(np.var(w) - 1.0) < 0.006
    assert abs(np.mean(w**3) - 1.0) < 0.02


def test_bootstrap_pvalue_plus_one_correction():
    p, se, n = bootstrap_pvalue(2.0, np.array([0.0, 1.0, 3.0, np.nan]))
    assert n == 3
    assert p == 0.5
    assert se > 0


def test_order_statistics_handles_max_and_percentiles():
    stats = order_statistics(np.array([1.0, 2.0, 4.0, np.nan]), [100, 50])
    np.testing.assert_allclose(stats, [4.0, 2.0])


def test_missing_data_bootstrap_runs_with_unbalanced_panel():
    rng = np.random.default_rng(5)
    t = 36
    n = 8
    factors = rng.normal(0, 0.03, size=(t, 2))
    betas = rng.normal(0.5, 0.2, size=(n, 2))
    returns = factors @ betas.T + rng.normal(0, 0.02, size=(t, n))
    returns[:10, 0] = np.nan
    returns[20:, 1] = np.nan
    res = cross_sectional_residual_bootstrap(
        returns,
        factors,
        [100, 95],
        n_boot=5,
        seed=7,
        min_obs=8,
        max_invalid_rate=0.5,
    )
    assert res.draws.shape == (5, 2)
    assert np.isfinite(res.observed).all()
