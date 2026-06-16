from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .audit import audit_extended_data
from .bootstrap import (
    BootstrapResult,
    block_bootstrap,
    cross_sectional_residual_bootstrap,
    order_statistics,
    wild_bootstrap,
)
from .io import ensure_dir, load_npz_array, read_json, write_json
from .regression import fit_factor_model


def _result_dict(result: BootstrapResult) -> dict[str, Any]:
    out = {
        "labels": result.labels,
        "observed": result.observed.tolist(),
        "draws": result.draws.tolist(),
        "pvalues": result.pvalues.tolist(),
        "mcse": result.mcse.tolist(),
        "invalid_draws": int(result.invalid_draws),
        "n_draws": int(result.n_draws),
    }
    if result.fund_pvalue_summary is not None:
        out["fund_pvalue_summary"] = result.fund_pvalue_summary
    return out


def select_fund_universe(returns: np.ndarray, min_obs: int) -> tuple[np.ndarray, np.ndarray]:
    obs_per_fund = np.sum(np.isfinite(returns), axis=0)
    keep = obs_per_fund >= int(min_obs)
    return returns[:, keep], keep


def select_factor_columns(
    factors: np.ndarray,
    factor_names: list[str],
    selected_names: list[str] | None,
) -> tuple[np.ndarray, list[str]]:
    if selected_names is None:
        return factors, list(factor_names)
    index = {name: i for i, name in enumerate(factor_names)}
    missing = [name for name in selected_names if name not in index]
    if missing:
        raise ValueError(f"unknown factor name(s): {', '.join(missing)}")
    columns = [index[name] for name in selected_names]
    return factors[:, columns], [factor_names[i] for i in columns]


def holm_adjust(pvalues: list[float] | np.ndarray) -> list[float]:
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(p))
    m = len(finite)
    if m == 0:
        return out.tolist()
    order = finite[np.argsort(p[finite])]
    running = 0.0
    for rank, idx in enumerate(order):
        adjusted = min(1.0, (m - rank) * float(p[idx]))
        running = max(running, adjusted)
        out[idx] = running
    return out.tolist()


def borderline_by_mcse(pvalue: float, mcse: float, levels: tuple[float, ...] = (0.05, 0.10)) -> bool:
    if not np.isfinite(pvalue) or not np.isfinite(mcse):
        return False
    return any(abs(float(pvalue) - level) <= 2.0 * float(mcse) for level in levels)


def skipped_window_record(months: pd.DataFrame, spec: dict[str, Any]) -> dict[str, Any]:
    period = pd.PeriodIndex(months["year_month"], freq="M")
    mask = (period >= pd.Period(spec["start"], freq="M")) & (period <= pd.Period(spec["end"], freq="M"))
    return {
        "name": spec["name"],
        "start": spec["start"],
        "end": spec["end"],
        "min_obs": int(spec.get("min_obs", 0)),
        "n_months": int(mask.sum()),
        "reason": spec["reason"],
    }


def _ols_summary(fit) -> dict[str, Any]:
    valid = fit.tstats[np.isfinite(fit.tstats)]
    alpha = fit.alphas[np.isfinite(fit.alphas)]
    return {
        "n_valid": int(valid.size),
        "mean_alpha_monthly_pct": float(np.nanmean(alpha) * 100.0),
        "mean_alpha_annual_pct": float(np.nanmean(alpha) * 1200.0),
        "mean_t": float(np.mean(valid)),
        "median_t": float(np.median(valid)),
        "max_t": float(np.max(valid)),
        "min_t": float(np.min(valid)),
        "n_t_gt_2": int(np.sum(valid > 2.0)),
        "n_abs_t_gt_196": int(np.sum(np.abs(valid) > 1.96)),
    }


def _filter_by_period(ret: np.ndarray, factors: np.ndarray, months: pd.DataFrame, start: str, end: str) -> tuple[np.ndarray, np.ndarray]:
    period = pd.PeriodIndex(months["year_month"], freq="M")
    mask = (period >= pd.Period(start, freq="M")) & (period <= pd.Period(end, freq="M"))
    return ret[mask, :], factors[mask, :]


def _tail_contrast(result: dict[str, Any], idx: int) -> dict[str, float]:
    draws = np.asarray(result["draws"], dtype=float)[:, idx]
    finite = draws[np.isfinite(draws)]
    observed = float(result["observed"][idx])
    if finite.size == 0:
        return {
            "observed": observed,
            "null_mean": np.nan,
            "excess_vs_null_mean": np.nan,
            "null_p90": np.nan,
            "null_p95": np.nan,
        }
    null_mean = float(np.mean(finite))
    return {
        "observed": observed,
        "null_mean": null_mean,
        "excess_vs_null_mean": observed - null_mean,
        "null_p90": float(np.quantile(finite, 0.90)),
        "null_p95": float(np.quantile(finite, 0.95)),
    }


def _multiplicity_table(subperiods: dict[str, dict[str, Any]], stat_index: int, stat_label: str) -> list[dict[str, Any]]:
    names = list(subperiods)
    raw = [subperiods[name]["pvalues"][stat_index] for name in names]
    adjusted = holm_adjust(raw)
    rows = []
    for name, raw_p, adj_p in zip(names, raw, adjusted):
        mcse = float(subperiods[name]["mcse"][stat_index])
        rows.append(
            {
                "name": name,
                "statistic": stat_label,
                "raw_pvalue": float(raw_p),
                "holm_pvalue": float(adj_p),
                "mcse": mcse,
                "raw_borderline": borderline_by_mcse(float(raw_p), mcse),
                "holm_borderline": borderline_by_mcse(float(adj_p), mcse),
            }
        )
    return rows


def run_from_config(config_path: str | Path, out_dir: str | Path) -> dict[str, Any]:
    with Path(config_path).open() as f:
        cfg = yaml.safe_load(f)
    cfg = dict(cfg)
    cfg["config_path"] = str(config_path)

    out = ensure_dir(out_dir)
    audit_dir = Path(cfg.get("audit_dir", "build/audit"))
    if not (audit_dir / cfg.get("data_file", "retmat_clean.npz")).exists():
        audit_extended_data("extended_data", audit_dir)

    ret = load_npz_array(audit_dir / cfg.get("data_file", "retmat_clean.npz"), "retmat")
    factors = load_npz_array(audit_dir / cfg.get("factor_file", "ff4fac_clean.npz"), "ff4fac")
    audit_summary = read_json(audit_dir / "audit_summary.json")
    months = pd.read_csv(audit_dir / "months.csv")

    seed = int(cfg["seed"])
    min_obs = int(cfg["min_obs"])
    percentiles = [float(x) for x in cfg["percentiles"]]
    factor_names = [str(x) for x in cfg["factor_names"]]
    reps = cfg["replications"]
    max_invalid = float(cfg.get("bootstrap", {}).get("max_invalid_rate", 0.005))
    sensitivity_reps = int(reps.get("sensitivity", reps["robustness"]))
    full_sample_wild_reps = int(reps.get("full_sample_wild", reps["wild"]))

    ret_base, keep = select_fund_universe(ret, min_obs)

    main_fit = fit_factor_model(ret_base, factors, min_obs=8, cov_type="ols")
    main_stats = order_statistics(main_fit.tstats, percentiles)
    robust_cov = {}
    for spec in cfg["robust_covariances"]:
        fit = fit_factor_model(
            ret_base,
            factors,
            min_obs=8,
            cov_type=spec["cov_type"],
            lags=spec.get("lags"),
        )
        robust_cov[spec["name"]] = {
            "observed": order_statistics(fit.tstats, percentiles).tolist(),
            "n_valid": int(np.sum(np.isfinite(fit.tstats))),
        }

    cs = cross_sectional_residual_bootstrap(
        ret_base,
        factors,
        percentiles,
        int(reps["cross_sectional"]),
        seed + 1,
        min_obs=8,
        max_invalid_rate=max_invalid,
    )
    cs_unique = cross_sectional_residual_bootstrap(
        ret_base,
        factors,
        percentiles,
        int(reps["robustness"]),
        seed + 2,
        min_obs=8,
        unique_dof=True,
        max_invalid_rate=max_invalid,
    )
    wild_results = {}
    for j, weight in enumerate(cfg["bootstrap"]["wild_weights"]):
        wild_results[f"{weight}_independent"] = _result_dict(
            wild_bootstrap(
                ret_base,
                factors,
                percentiles,
                int(reps["wild"]),
                seed + 10 + j,
                min_obs=8,
                weight_type=weight,
                clustered_time=False,
                max_invalid_rate=max_invalid,
            )
        )
    if cfg["bootstrap"].get("clustered_wild", True):
        wild_results["mammen_time_clustered"] = _result_dict(
            wild_bootstrap(
                ret_base,
                factors,
                percentiles,
                int(reps["wild"]),
                seed + 20,
                min_obs=8,
                weight_type="mammen",
                clustered_time=True,
                max_invalid_rate=max_invalid,
            )
        )

    block = block_bootstrap(
        ret_base,
        factors,
        percentiles,
        int(reps["robustness"]),
        seed + 30,
        block_length=12,
        min_obs=8,
        max_invalid_rate=max_invalid,
    )

    filter_sensitivity = {}
    for j, spec in enumerate(cfg.get("filter_sensitivity", [])):
        threshold = int(spec["min_obs"])
        r_filter, _ = select_fund_universe(ret, threshold)
        if r_filter.shape[1] == 0:
            filter_sensitivity[spec["name"]] = {
                "skipped": True,
                "reason": "No funds satisfy this observation threshold.",
                "min_obs": threshold,
                "n_funds": 0,
            }
            continue
        result = cs if threshold == min_obs else cross_sectional_residual_bootstrap(
            r_filter,
            factors,
            percentiles,
            sensitivity_reps,
            seed + 100 + j,
            min_obs=8,
            max_invalid_rate=max_invalid,
        )
        filter_sensitivity[spec["name"]] = {
            **_result_dict(result),
            "skipped": False,
            "min_obs": threshold,
            "n_funds": int(r_filter.shape[1]),
        }

    factor_sensitivity = {}
    for j, spec in enumerate(cfg.get("factor_sensitivity", [])):
        f_subset, used_names = select_factor_columns(factors, factor_names, spec.get("factors"))
        if used_names == factor_names:
            result = cs
        else:
            result = cross_sectional_residual_bootstrap(
                ret_base,
                f_subset,
                percentiles,
                sensitivity_reps,
                seed + 200 + j,
                min_obs=8,
                max_invalid_rate=max_invalid,
            )
        factor_sensitivity[spec["name"]] = {
            **_result_dict(result),
            "factor_names": used_names,
            "n_factors": int(len(used_names)),
            "n_funds": int(ret_base.shape[1]),
        }

    full_sample_wild = {}
    full_wild_cfg = cfg.get("full_sample_wild", {})
    full_wild_min_obs = int(full_wild_cfg.get("min_obs", 8))
    ret_full_wild, _ = select_fund_universe(ret, full_wild_min_obs)
    for j, spec in enumerate(full_wild_cfg.get("variants", [])):
        result = wild_bootstrap(
            ret_full_wild,
            factors,
            percentiles,
            full_sample_wild_reps,
            seed + 300 + j,
            min_obs=full_wild_min_obs,
            weight_type=spec["weight_type"],
            clustered_time=bool(spec.get("clustered_time", False)),
            max_invalid_rate=max_invalid,
            summarize_funds=True,
        )
        full_sample_wild[spec["name"]] = {
            **_result_dict(result),
            "min_obs": full_wild_min_obs,
            "n_funds": int(ret_full_wild.shape[1]),
            "weight_type": spec["weight_type"],
            "clustered_time": bool(spec.get("clustered_time", False)),
        }

    subperiods = {}
    skipped_subperiods = [skipped_window_record(months, spec) for spec in cfg.get("skipped_subperiods", [])]
    for j, spec in enumerate(cfg.get("subperiods", [])):
        r_sub, f_sub = _filter_by_period(ret, factors, months, spec["start"], spec["end"])
        r_sub, _ = select_fund_universe(r_sub, int(spec["min_obs"]))
        if r_sub.shape[1] == 0:
            skipped_subperiods.append(
                {
                    "name": spec["name"],
                    "start": spec["start"],
                    "end": spec["end"],
                    "min_obs": int(spec["min_obs"]),
                    "n_months": int(r_sub.shape[0]),
                    "reason": "No funds satisfy this subperiod observation threshold.",
                }
            )
            continue
        sub = cross_sectional_residual_bootstrap(
            r_sub,
            f_sub,
            percentiles,
            int(reps["subperiod"]),
            seed + 40 + j,
            min_obs=8,
            max_invalid_rate=max_invalid,
        )
        subperiods[spec["name"]] = {
            **_result_dict(sub),
            "start": spec["start"],
            "end": spec["end"],
            "min_obs": int(spec["min_obs"]),
            "n_funds": int(r_sub.shape[1]),
            "n_months": int(r_sub.shape[0]),
        }

    try:
        idx_99 = percentiles.index(99.0)
    except ValueError:
        idx_99 = min(2, len(percentiles) - 1)
    multiplicity_adjustments = {
        "subperiod_max": _multiplicity_table(subperiods, 0, "max") if subperiods else [],
        "subperiod_99pct": _multiplicity_table(subperiods, idx_99, "99%") if subperiods else [],
    }
    for row in multiplicity_adjustments["subperiod_max"]:
        subperiods[row["name"]]["max_holm_pvalue"] = row["holm_pvalue"]
        subperiods[row["name"]]["max_raw_borderline"] = row["raw_borderline"]
        subperiods[row["name"]]["max_holm_borderline"] = row["holm_borderline"]
    for row in multiplicity_adjustments["subperiod_99pct"]:
        subperiods[row["name"]]["p99_holm_pvalue"] = row["holm_pvalue"]
        subperiods[row["name"]]["p99_raw_borderline"] = row["raw_borderline"]
        subperiods[row["name"]]["p99_holm_borderline"] = row["holm_borderline"]

    subperiod_contrasts = {}
    for name, result in subperiods.items():
        subperiod_contrasts[name] = {
            "max": _tail_contrast(result, 0),
            "p99": _tail_contrast(result, idx_99),
            "max_pvalue": float(result["pvalues"][0]),
            "max_holm_pvalue": float(result["max_holm_pvalue"]),
            "p99_pvalue": float(result["pvalues"][idx_99]),
            "p99_holm_pvalue": float(result["p99_holm_pvalue"]),
        }

    results = {
        "config": cfg,
        "audit_summary": audit_summary,
        "data": {
            "n_months": int(ret.shape[0]),
            "n_total_funds": int(ret.shape[1]),
            "n_baseline_funds": int(ret_base.shape[1]),
            "metadata_gate": audit_summary["metadata"]["hard_gate"],
        },
        "ols_summary": _ols_summary(main_fit),
        "main_order_stats": main_stats.tolist(),
        "robust_covariances": robust_cov,
        "cross_sectional": _result_dict(cs),
        "cross_sectional_unique_dof": _result_dict(cs_unique),
        "wild": wild_results,
        "block_bootstrap": _result_dict(block),
        "filter_sensitivity": filter_sensitivity,
        "factor_sensitivity": factor_sensitivity,
        "full_sample_wild": full_sample_wild,
        "subperiods": subperiods,
        "skipped_subperiods": skipped_subperiods,
        "subperiod_contrasts": subperiod_contrasts,
        "multiplicity_adjustments": multiplicity_adjustments,
    }
    write_json(results, out / "results.json")
    return results
