from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from mfbootstrap.bootstrap import wild_bootstrap
from mfbootstrap.render_tables import render_tables
from mfbootstrap.results import (
    holm_adjust,
    run_from_config,
    select_factor_columns,
    select_fund_universe,
    skipped_window_record,
)


def test_select_factor_columns_and_bad_specs():
    factors = np.arange(20, dtype=float).reshape(5, 4)
    selected, names = select_factor_columns(factors, ["Mkt-RF", "SMB", "HML", "UMD"], ["Mkt-RF", "UMD"])
    np.testing.assert_array_equal(selected, factors[:, [0, 3]])
    assert names == ["Mkt-RF", "UMD"]
    with pytest.raises(ValueError, match="unknown factor"):
        select_factor_columns(factors, ["Mkt-RF", "SMB", "HML", "UMD"], ["CMA"])


def test_select_fund_universe_counts_missing_panel():
    returns = np.ones((10, 4))
    returns[:6, 0] = np.nan
    returns[:3, 1] = np.nan
    selected, keep = select_fund_universe(returns, min_obs=7)
    assert keep.tolist() == [False, True, True, True]
    assert selected.shape == (10, 3)


def test_full_sample_wild_can_include_short_lived_funds():
    rng = np.random.default_rng(10)
    t = 30
    n = 5
    factors = rng.normal(0, 0.02, size=(t, 2))
    betas = rng.normal(0.6, 0.1, size=(n, 2))
    returns = factors @ betas.T + rng.normal(0, 0.01, size=(t, n))
    returns[:18, 0] = np.nan
    baseline, _ = select_fund_universe(returns, min_obs=20)
    full, _ = select_fund_universe(returns, min_obs=8)
    assert baseline.shape[1] == 4
    assert full.shape[1] == 5
    result = wild_bootstrap(full, factors, [100, 95], n_boot=4, seed=123, min_obs=8, summarize_funds=True)
    assert result.fund_pvalue_summary is not None
    assert result.fund_pvalue_summary["n_funds"] == 5


def test_holm_adjust_known_values():
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])


def test_skipped_window_record_counts_months():
    months = pd.DataFrame({"year_month": ["1987-01", "1987-02", "1987-03", "1987-04"]})
    record = skipped_window_record(
        months,
        {
            "name": "Too short",
            "start": "1987-01",
            "end": "1987-03",
            "min_obs": 36,
            "reason": "too few months",
        },
    )
    assert record["n_months"] == 3
    assert record["reason"] == "too few months"


def test_synthetic_smoke_results_include_extension_blocks(tmp_path):
    rng = np.random.default_rng(22)
    t = 36
    n = 8
    factors = rng.normal(0, 0.03, size=(t, 4))
    betas = rng.normal(0.5, 0.15, size=(n, 4))
    returns = factors @ betas.T + rng.normal(0, 0.02, size=(t, n))
    returns[:27, 0] = np.nan
    returns[:10, 1] = np.nan

    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    np.savez(audit_dir / "retmat_clean.npz", retmat=returns)
    np.savez(audit_dir / "retmat_legacy.npz", retmat=returns)
    np.savez(audit_dir / "ff4fac_clean.npz", ff4fac=factors)
    pd.DataFrame({"year_month": pd.period_range("2000-01", periods=t, freq="M").astype(str)}).to_csv(
        audit_dir / "months.csv",
        index=False,
    )
    (audit_dir / "audit_summary.json").write_text(
        json.dumps(
            {
                "metadata": {"hard_gate": "synthetic test"},
                "legacy_summary": {"start_date": "2000-01", "end_date": "2002-12"},
                "shape": {"months": t, "funds": n},
                "legacy_returns": {"abs_gt_1_count": 1, "abs_gt_10_count": 0},
                "return_bounds": {"outlier_count": 1},
                "obs_per_fund": {"clean_ge_60": 0},
                "clean_returns": {"max": 0.2, "min": -0.2},
            }
        )
    )
    config = tmp_path / "config.yml"
    config.write_text(
        f"""
seed: 99
min_obs: 12
percentiles: [100, 99, 95]
factor_names: ["Mkt-RF", "SMB", "HML", "UMD"]
audit_dir: {audit_dir}
data_file: retmat_clean.npz
factor_file: ff4fac_clean.npz
replications:
  cross_sectional: 4
  wild: 4
  full_sample_wild: 4
  sensitivity: 3
  subperiod: 3
  robustness: 3
bootstrap:
  max_invalid_rate: 1.0
  wild_weights: ["mammen"]
  clustered_wild: true
robust_covariances:
  - {{name: "OLS", cov_type: "ols"}}
subperiods:
  - {{name: "Early", start: "2000-01", end: "2001-12", min_obs: 8}}
  - {{name: "Late", start: "2002-01", end: "2002-12", min_obs: 8}}
skipped_subperiods:
  - {{name: "Skipped law window", start: "2000-01", end: "2000-02", min_obs: 36, reason: "too few months"}}
filter_sensitivity:
  - {{name: "Loose 8m", min_obs: 8}}
  - {{name: "Baseline 12m", min_obs: 12}}
factor_sensitivity:
  - {{name: "Carhart 4F", factors: ["Mkt-RF", "SMB", "HML", "UMD"]}}
  - {{name: "CAPM only", factors: ["Mkt-RF"]}}
full_sample_wild:
  min_obs: 8
  variants:
    - {{name: "Mammen independent", weight_type: "mammen", clustered_time: false}}
"""
    )
    results = run_from_config(config, tmp_path / "results")
    for key in [
        "filter_sensitivity",
        "factor_sensitivity",
        "full_sample_wild",
        "subperiod_contrasts",
        "multiplicity_adjustments",
    ]:
        assert key in results
        assert results[key]
    assert results["full_sample_wild"]["Mammen independent"]["n_funds"] > results["data"]["n_baseline_funds"]

    out_tables = tmp_path / "tables"
    render_tables(tmp_path / "results" / "results.json", out_tables)
    assert "Loose 8m" in (out_tables / "filter_sensitivity.tex").read_text()
    assert "CAPM only" in (out_tables / "factor_sensitivity.tex").read_text()
