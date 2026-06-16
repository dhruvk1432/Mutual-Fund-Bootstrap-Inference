from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .io import ensure_dir, load_npz_array, period_range, read_json, write_json


LOWER_RETURN_BOUND = -1.20
UPPER_RETURN_BOUND = 1.00


@dataclass(frozen=True)
class AuditResult:
    retmat: np.ndarray
    factors: np.ndarray
    clean_retmat: np.ndarray
    summary: dict
    outliers: pd.DataFrame
    months: pd.DataFrame
    fund_ids: pd.DataFrame


def _metadata_months(summary: dict, n_months: int) -> pd.DataFrame:
    start = summary.get("start_date")
    end = summary.get("end_date")
    if start and end:
        months = period_range(start, end)
        if len(months) == n_months:
            return pd.DataFrame(
                {
                    "time_index": np.arange(n_months, dtype=int),
                    "year_month": months.astype(str),
                    "metadata_status": "recovered_from_summary_date_range",
                }
            )
    return pd.DataFrame(
        {
            "time_index": np.arange(n_months, dtype=int),
            "year_month": ["" for _ in range(n_months)],
            "metadata_status": "not_recovered",
        }
    )


def _fund_ids(n_funds: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fund_index": np.arange(n_funds, dtype=int),
            "crsp_fundno": ["" for _ in range(n_funds)],
            "crsp_portno": ["" for _ in range(n_funds)],
            "metadata_status": ["not_bundled_with_analysis_matrix"] * n_funds,
        }
    )


def _outlier_frame(retmat: np.ndarray, months: pd.DataFrame) -> pd.DataFrame:
    mask = (retmat < LOWER_RETURN_BOUND) | (retmat > UPPER_RETURN_BOUND)
    rows, cols = np.where(mask & ~np.isnan(retmat))
    if len(rows) == 0:
        return pd.DataFrame(columns=["time_index", "fund_index", "year_month", "excess_ret"])
    month_lookup = months.set_index("time_index")["year_month"].to_dict()
    return pd.DataFrame(
        {
            "time_index": rows.astype(int),
            "fund_index": cols.astype(int),
            "year_month": [month_lookup.get(int(t), "") for t in rows],
            "excess_ret": retmat[rows, cols],
        }
    ).sort_values("excess_ret", key=np.abs, ascending=False)


def audit_extended_data(input_dir: str | Path, out_dir: str | Path) -> AuditResult:
    input_path = Path(input_dir)
    out_path = ensure_dir(out_dir)

    retmat = load_npz_array(input_path / "retmat_extended.npz", "retmat")
    factors = load_npz_array(input_path / "ff4fac_extended.npz", "ff4fac")
    summary = read_json(input_path / "data_summary.json")

    if retmat.ndim != 2:
        raise ValueError(f"retmat must be two-dimensional, got shape {retmat.shape}")
    if factors.ndim != 2:
        raise ValueError(f"factor matrix must be two-dimensional, got shape {factors.shape}")
    if retmat.shape[0] != factors.shape[0]:
        raise ValueError(f"return/factor month mismatch: {retmat.shape[0]} vs {factors.shape[0]}")
    if not np.isfinite(factors).all():
        raise ValueError("factor matrix contains non-finite values")

    t, n = retmat.shape
    months = _metadata_months(summary, t)
    fund_ids = _fund_ids(n)
    outliers = _outlier_frame(retmat, months)
    clean = retmat.copy()
    if not outliers.empty:
        clean[outliers["time_index"].to_numpy(), outliers["fund_index"].to_numpy()] = np.nan

    obs = np.sum(~np.isnan(retmat), axis=0)
    clean_obs = np.sum(~np.isnan(clean), axis=0)
    finite_returns = retmat[np.isfinite(retmat)]
    clean_returns = clean[np.isfinite(clean)]
    if outliers.empty:
        outlier_profile = {
            "negative_below_lower_count": 0,
            "positive_above_upper_count": 0,
            "unique_funds": 0,
            "unique_months": 0,
            "min_excluded": None,
            "max_excluded": None,
        }
    else:
        outlier_profile = {
            "negative_below_lower_count": int(np.sum(outliers["excess_ret"] < LOWER_RETURN_BOUND)),
            "positive_above_upper_count": int(np.sum(outliers["excess_ret"] > UPPER_RETURN_BOUND)),
            "unique_funds": int(outliers["fund_index"].nunique()),
            "unique_months": int(outliers["year_month"].nunique()),
            "min_excluded": float(outliers["excess_ret"].min()),
            "max_excluded": float(outliers["excess_ret"].max()),
        }

    audit_summary = {
        "shape": {"months": int(t), "funds": int(n), "factors": int(factors.shape[1])},
        "legacy_summary": summary,
        "metadata": {
            "months_status": str(months["metadata_status"].iloc[0]),
            "fund_ids_status": "not_bundled_with_analysis_matrix",
            "hard_gate": "WRDS-derived mutual-fund returns are the empirical input; fund identifiers are not bundled with the analysis matrix",
        },
        "return_bounds": {
            "lower": LOWER_RETURN_BOUND,
            "upper": UPPER_RETURN_BOUND,
            "outlier_count": int(len(outliers)),
        },
        "outlier_profile": outlier_profile,
        "legacy_returns": {
            "min": float(np.nanmin(retmat)),
            "max": float(np.nanmax(retmat)),
            "mean": float(np.nanmean(retmat)),
            "missing_fraction": float(np.isnan(retmat).mean()),
            "abs_gt_1_count": int(np.nansum(np.abs(retmat) > 1.0)),
            "abs_gt_10_count": int(np.nansum(np.abs(retmat) > 10.0)),
            "abs_gt_100_count": int(np.nansum(np.abs(retmat) > 100.0)),
        },
        "clean_returns": {
            "min": float(np.nanmin(clean)),
            "max": float(np.nanmax(clean)),
            "mean": float(np.nanmean(clean)),
            "missing_fraction": float(np.isnan(clean).mean()),
        },
        "obs_per_fund": {
            "legacy_min": int(obs.min()),
            "legacy_median": int(np.median(obs)),
            "legacy_max": int(obs.max()),
            "clean_min": int(clean_obs.min()),
            "clean_median": int(np.median(clean_obs)),
            "clean_max": int(clean_obs.max()),
            "clean_ge_36": int(np.sum(clean_obs >= 36)),
            "clean_ge_60": int(np.sum(clean_obs >= 60)),
            "clean_ge_120": int(np.sum(clean_obs >= 120)),
        },
        "return_quantiles": {
            str(q): float(v)
            for q, v in zip(
                [0.0, 0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999, 1.0],
                np.nanquantile(finite_returns, [0.0, 0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999, 1.0]),
            )
        },
        "clean_return_quantiles": {
            str(q): float(v)
            for q, v in zip(
                [0.0, 0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999, 1.0],
                np.nanquantile(clean_returns, [0.0, 0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999, 1.0]),
            )
        },
        "factor_summary": {
            "min": float(np.min(factors)),
            "max": float(np.max(factors)),
            "mean": float(np.mean(factors)),
            "std": float(np.std(factors)),
        },
    }

    np.savez_compressed(out_path / "retmat_clean.npz", retmat=clean)
    np.savez_compressed(out_path / "retmat_legacy.npz", retmat=retmat)
    np.savez_compressed(out_path / "ff4fac_clean.npz", ff4fac=factors)
    outliers.to_csv(out_path / "outlier_report.csv", index=False)
    months.to_csv(out_path / "months.csv", index=False)
    fund_ids.to_csv(out_path / "fund_ids.csv", index=False)
    write_json(audit_summary, out_path / "audit_summary.json")

    return AuditResult(retmat, factors, clean, audit_summary, outliers, months, fund_ids)
