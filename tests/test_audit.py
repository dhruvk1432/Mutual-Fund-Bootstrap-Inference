from __future__ import annotations

from pathlib import Path

import numpy as np

from mfbootstrap.audit import audit_extended_data


def test_audit_flags_known_legacy_extreme_return(tmp_path):
    result = audit_extended_data(Path("extended_data"), tmp_path)
    assert result.summary["return_bounds"]["outlier_count"] >= 74
    assert result.summary["legacy_returns"]["abs_gt_1_count"] >= 75
    assert result.summary["legacy_returns"]["max"] > 1000
    assert result.summary["clean_returns"]["max"] <= 1.0
    assert (tmp_path / "outlier_report.csv").exists()
    assert (tmp_path / "retmat_clean.npz").exists()


def test_audit_clean_matrix_preserves_shape(tmp_path):
    result = audit_extended_data(Path("extended_data"), tmp_path)
    assert result.retmat.shape == result.clean_retmat.shape
    assert result.factors.shape[0] == result.retmat.shape[0]
    assert np.isnan(result.clean_retmat).sum() >= np.isnan(result.retmat).sum()
