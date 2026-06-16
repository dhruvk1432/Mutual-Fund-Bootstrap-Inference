from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any

import numpy as np

from .regression import fit_factor_model


@dataclass
class BootstrapResult:
    observed: np.ndarray
    draws: np.ndarray
    pvalues: np.ndarray
    mcse: np.ndarray
    labels: list[str]
    invalid_draws: int
    n_draws: int
    fund_pvalue_summary: dict[str, Any] | None = None


def percentile_labels(percentiles: list[float]) -> list[str]:
    out: list[str] = []
    for p in percentiles:
        out.append("max" if float(p) == 100.0 else f"{p:g}%")
    return out


def order_statistics(tstats: np.ndarray, percentiles: list[float]) -> np.ndarray:
    valid = tstats[np.isfinite(tstats)]
    if valid.size == 0:
        return np.full(len(percentiles), np.nan)
    values = []
    for p in percentiles:
        values.append(float(np.max(valid)) if float(p) == 100.0 else float(np.percentile(valid, p)))
    return np.asarray(values)


def bootstrap_pvalue(obs: float, draws: np.ndarray) -> tuple[float, float, int]:
    valid = draws[np.isfinite(draws)]
    n = len(valid)
    if n == 0:
        return np.nan, np.nan, 0
    p = (1.0 + float(np.sum(valid >= obs))) / (n + 1.0)
    mcse = sqrt(max(p * (1.0 - p), 0.0) / (n + 1.0))
    return p, mcse, n


def pvalues_for_stats(observed: np.ndarray, draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pvals = np.full(len(observed), np.nan)
    mcse = np.full(len(observed), np.nan)
    for j, obs in enumerate(observed):
        pvals[j], mcse[j], _ = bootstrap_pvalue(float(obs), draws[:, j])
    return pvals, mcse


def summarize_fund_pvalues(pvalues: np.ndarray) -> dict[str, Any]:
    valid = pvalues[np.isfinite(pvalues)]
    n = int(valid.size)
    thresholds = [0.01, 0.05, 0.10]
    if n == 0:
        return {
            "n_funds": 0,
            "counts_below": {f"{x:.2f}": 0 for x in thresholds},
            "expected_below_uniform": {f"{x:.2f}": 0.0 for x in thresholds},
            "quantiles": {},
            "min": np.nan,
        }
    return {
        "n_funds": n,
        "counts_below": {f"{x:.2f}": int(np.sum(valid < x)) for x in thresholds},
        "expected_below_uniform": {f"{x:.2f}": float(n * x) for x in thresholds},
        "quantiles": {
            f"{q:.2f}": float(np.quantile(valid, q))
            for q in [0.01, 0.05, 0.10, 0.25, 0.50]
        },
        "min": float(np.min(valid)),
    }


def mammen_weights(rng: np.random.Generator, size: tuple[int, ...]) -> np.ndarray:
    root5 = sqrt(5.0)
    low = (1.0 - root5) / 2.0
    high = (1.0 + root5) / 2.0
    p_low = (root5 + 1.0) / (2.0 * root5)
    u = rng.random(size)
    return np.where(u < p_low, low, high)


def rademacher_weights(rng: np.random.Generator, size: tuple[int, ...]) -> np.ndarray:
    return rng.choice(np.array([-1.0, 1.0]), size=size)


def _recenter_residuals(residuals: np.ndarray) -> np.ndarray:
    centered = residuals.copy()
    finite = np.isfinite(centered)
    counts = finite.sum(axis=0)
    sums = np.where(finite, centered, 0.0).sum(axis=0)
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    centered = centered - means[None, :]
    centered[np.isnan(residuals)] = np.nan
    return centered


def _check_invalid(invalid: int, n_boot: int, max_invalid_rate: float) -> None:
    if n_boot and invalid / n_boot > max_invalid_rate:
        raise RuntimeError(f"invalid bootstrap draw rate {invalid / n_boot:.3%} exceeds {max_invalid_rate:.3%}")


def cross_sectional_residual_bootstrap(
    returns: np.ndarray,
    factors: np.ndarray,
    percentiles: list[float],
    n_boot: int,
    seed: int,
    min_obs: int = 8,
    cov_type: str = "ols",
    unique_dof: bool = False,
    max_invalid_rate: float = 0.005,
) -> BootstrapResult:
    rng = np.random.default_rng(seed)
    fit = fit_factor_model(returns, factors, min_obs=min_obs, cov_type=cov_type)
    observed = order_statistics(fit.tstats, percentiles)
    residuals = _recenter_residuals(fit.residuals)
    valid_beta = np.all(np.isfinite(fit.betas), axis=1)
    betas = np.where(np.isfinite(fit.betas), fit.betas, 0.0)

    t, n = returns.shape
    draws = np.full((n_boot, len(percentiles)), np.nan)
    invalid = 0
    for b in range(n_boot):
        idx = rng.integers(0, t, size=t)
        f_boot = factors[idx, :]
        resid_boot = residuals[idx, :]
        pseudo = f_boot @ betas.T + resid_boot
        pseudo[:, ~valid_beta] = np.nan
        boot_fit = fit_factor_model(
            pseudo,
            f_boot,
            min_obs=min_obs,
            cov_type=cov_type,
            unique_index=idx if unique_dof else None,
        )
        stats = order_statistics(boot_fit.tstats, percentiles)
        if not np.isfinite(stats).any():
            invalid += 1
            continue
        draws[b, :] = stats
    _check_invalid(invalid, n_boot, max_invalid_rate)
    pvalues, mcse = pvalues_for_stats(observed, draws)
    return BootstrapResult(observed, draws, pvalues, mcse, percentile_labels(percentiles), invalid, n_boot)


def wild_bootstrap(
    returns: np.ndarray,
    factors: np.ndarray,
    percentiles: list[float],
    n_boot: int,
    seed: int,
    min_obs: int = 8,
    weight_type: str = "mammen",
    clustered_time: bool = False,
    cov_type: str = "ols",
    max_invalid_rate: float = 0.005,
    summarize_funds: bool = False,
) -> BootstrapResult:
    rng = np.random.default_rng(seed)
    fit = fit_factor_model(returns, factors, min_obs=min_obs, cov_type=cov_type)
    observed = order_statistics(fit.tstats, percentiles)
    residuals = _recenter_residuals(fit.residuals)
    fitted = fit.fitted
    missing = ~np.isfinite(returns)
    t, n = returns.shape
    draws = np.full((n_boot, len(percentiles)), np.nan)
    invalid = 0
    weight_fn = mammen_weights if weight_type == "mammen" else rademacher_weights
    fund_exceed = np.zeros(n, dtype=int) if summarize_funds else None
    fund_valid = np.zeros(n, dtype=int) if summarize_funds else None
    observed_fund_stats = fit.tstats

    for b in range(n_boot):
        size = (t, 1) if clustered_time else (t, n)
        weights = weight_fn(rng, size)
        pseudo = fitted + residuals * weights
        pseudo[missing] = np.nan
        boot_fit = fit_factor_model(pseudo, factors, min_obs=min_obs, cov_type=cov_type)
        stats = order_statistics(boot_fit.tstats, percentiles)
        if not np.isfinite(stats).any():
            invalid += 1
            continue
        draws[b, :] = stats
        if summarize_funds:
            finite = np.isfinite(observed_fund_stats) & np.isfinite(boot_fit.tstats)
            fund_valid[finite] += 1
            fund_exceed[finite] += boot_fit.tstats[finite] >= observed_fund_stats[finite]
    _check_invalid(invalid, n_boot, max_invalid_rate)
    pvalues, mcse = pvalues_for_stats(observed, draws)
    fund_summary = None
    if summarize_funds:
        fund_pvalues = np.full(n, np.nan)
        usable = fund_valid > 0
        fund_pvalues[usable] = (1.0 + fund_exceed[usable]) / (1.0 + fund_valid[usable])
        fund_summary = summarize_fund_pvalues(fund_pvalues)
    return BootstrapResult(observed, draws, pvalues, mcse, percentile_labels(percentiles), invalid, n_boot, fund_summary)


def block_bootstrap(
    returns: np.ndarray,
    factors: np.ndarray,
    percentiles: list[float],
    n_boot: int,
    seed: int,
    block_length: int = 12,
    min_obs: int = 8,
    max_invalid_rate: float = 0.005,
) -> BootstrapResult:
    rng = np.random.default_rng(seed)
    fit = fit_factor_model(returns, factors, min_obs=min_obs, cov_type="ols")
    observed = order_statistics(fit.tstats, percentiles)
    residuals = _recenter_residuals(fit.residuals)
    betas = np.where(np.isfinite(fit.betas), fit.betas, 0.0)
    valid_beta = np.all(np.isfinite(fit.betas), axis=1)
    t, _ = returns.shape
    draws = np.full((n_boot, len(percentiles)), np.nan)
    invalid = 0
    for b in range(n_boot):
        starts = rng.integers(0, t, size=int(np.ceil(t / block_length)))
        idx = np.concatenate([(s + np.arange(block_length)) % t for s in starts])[:t]
        f_boot = factors[idx, :]
        pseudo = f_boot @ betas.T + residuals[idx, :]
        pseudo[:, ~valid_beta] = np.nan
        boot_fit = fit_factor_model(pseudo, f_boot, min_obs=min_obs, cov_type="ols")
        stats = order_statistics(boot_fit.tstats, percentiles)
        if not np.isfinite(stats).any():
            invalid += 1
            continue
        draws[b, :] = stats
    _check_invalid(invalid, n_boot, max_invalid_rate)
    pvalues, mcse = pvalues_for_stats(observed, draws)
    return BootstrapResult(observed, draws, pvalues, mcse, percentile_labels(percentiles), invalid, n_boot)
