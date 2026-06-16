from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FactorModelResult:
    alphas: np.ndarray
    betas: np.ndarray
    residuals: np.ndarray
    fitted: np.ndarray
    se_alpha: np.ndarray
    tstats: np.ndarray
    nobs: np.ndarray
    sigma2: np.ndarray
    cov_type: str
    lags: int | None = None


def _nw_meat(X: np.ndarray, eps: np.ndarray, lags: int) -> np.ndarray:
    xe = X * eps[:, None]
    meat = xe.T @ xe
    n = X.shape[0]
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma = xe[lag:].T @ xe[:-lag]
        meat += weight * (gamma + gamma.T)
    return meat


def _covariance(X: np.ndarray, eps: np.ndarray, xtx_inv: np.ndarray, cov_type: str, lags: int | None) -> tuple[np.ndarray, float]:
    n, p = X.shape
    dof = max(n - p, 1)
    sigma2 = float((eps @ eps) / dof)
    if cov_type == "ols":
        return sigma2 * xtx_inv, sigma2
    if cov_type == "hc3":
        h = np.sum((X @ xtx_inv) * X, axis=1)
        denom = np.maximum(1.0 - h, 1e-10)
        xe = X * (eps / denom)[:, None]
        return xtx_inv @ (xe.T @ xe) @ xtx_inv, sigma2
    if cov_type == "nw":
        if lags is None:
            raise ValueError("Newey-West covariance requires lags")
        meat = _nw_meat(X, eps, lags)
        return xtx_inv @ meat @ xtx_inv, sigma2
    raise ValueError(f"unsupported covariance type: {cov_type}")


def fit_factor_model(
    returns: np.ndarray,
    factors: np.ndarray,
    min_obs: int = 8,
    cov_type: str = "ols",
    lags: int | None = None,
    unique_index: np.ndarray | None = None,
) -> FactorModelResult:
    """Estimate fund-by-fund factor regressions.

    `unique_index` optionally applies the legacy unique-period degrees-of-freedom
    rule for OLS standard errors only; it is retained for appendix robustness.
    """
    t, n = returns.shape
    k = factors.shape[1]
    if factors.shape[0] != t:
        raise ValueError("returns and factors must have the same number of rows")

    alphas = np.full(n, np.nan)
    betas = np.full((n, k), np.nan)
    residuals = np.full((t, n), np.nan)
    fitted = np.full((t, n), np.nan)
    se_alpha = np.full(n, np.nan)
    tstats = np.full(n, np.nan)
    nobs = np.zeros(n, dtype=int)
    sigma2 = np.full(n, np.nan)

    for i in range(n):
        idx = np.flatnonzero(np.isfinite(returns[:, i]))
        n_i = len(idx)
        nobs[i] = n_i
        if n_i < min_obs:
            continue
        y = returns[idx, i]
        X = np.column_stack([np.ones(n_i), factors[idx, :]])
        try:
            xtx_inv = np.linalg.inv(X.T @ X)
        except np.linalg.LinAlgError:
            continue
        b = xtx_inv @ (X.T @ y)
        eps = y - X @ b
        if unique_index is not None and cov_type == "ols":
            unique_n = len(np.unique(unique_index[idx]))
            dof = unique_n - k - 1
            if dof <= 0:
                continue
            sig2 = float((eps @ eps) / dof)
            cov = sig2 * xtx_inv
        else:
            cov, sig2 = _covariance(X, eps, xtx_inv, cov_type, lags)
        var_alpha = cov[0, 0]
        if var_alpha <= 0 or not np.isfinite(var_alpha):
            continue
        alphas[i] = b[0]
        betas[i, :] = b[1:]
        residuals[idx, i] = eps
        fitted[idx, i] = X @ b
        sigma2[i] = sig2
        se_alpha[i] = np.sqrt(var_alpha)
        tstats[i] = b[0] / se_alpha[i]

    return FactorModelResult(alphas, betas, residuals, fitted, se_alpha, tstats, nobs, sigma2, cov_type, lags)
