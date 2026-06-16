from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

from .io import read_json


def verify(results_path: str | Path, paper_path: str | Path, log_path: str | Path) -> None:
    results = read_json(results_path)
    audit = results["audit_summary"]
    failures: list[str] = []
    for key in [
        "filter_sensitivity",
        "factor_sensitivity",
        "full_sample_wild",
        "subperiod_contrasts",
        "multiplicity_adjustments",
    ]:
        if key not in results or not results[key]:
            failures.append(f"missing or empty results block: {key}")
    if audit["return_bounds"]["outlier_count"] <= 0:
        failures.append("audit did not flag any return outliers")
    clean = audit["clean_returns"]
    if clean["max"] > 1.0 or clean["min"] < -1.20:
        failures.append("clean matrix still contains unreviewed extreme returns")
    for rel in [
        "paper/tables/main_bootstrap.tex",
        "paper/tables/audit_summary.tex",
        "paper/tables/filter_sensitivity.tex",
        "paper/tables/factor_sensitivity.tex",
        "paper/tables/full_sample_wild.tex",
        "paper/tables/subperiod_contrasts.tex",
        "paper/figures/fig_tstat_histogram.pdf",
        "paper/figures/fig_bootstrap_null.pdf",
        "paper/figures/fig_filter_sensitivity.pdf",
        "paper/figures/fig_factor_sensitivity.pdf",
        "paper/figures/fig_full_sample_wild_null.pdf",
    ]:
        if not Path(rel).exists():
            failures.append(f"missing generated artifact: {rel}")
    if not Path(paper_path).exists():
        failures.append(f"paper PDF not found: {paper_path}")
    elif shutil.which("pdftotext"):
        proc = subprocess.run(
            ["pdftotext", str(paper_path), "-"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode == 0 and "??" in proc.stdout:
            failures.append("PDF text contains unresolved ?? markers")
        elif proc.returncode != 0:
            failures.append(f"pdftotext failed: {proc.stderr.strip()}")
    if Path(log_path).exists():
        log = Path(log_path).read_text(errors="ignore")
        if "LaTeX Warning: Citation" in log or "undefined references" in log:
            failures.append("LaTeX log has unresolved citations/references")
        severe_overfull = [
            line for line in log.splitlines()
            if "Overfull \\hbox" in line and re.search(r"\(([1-9][0-9]|[5-9]\.\d+)pt too wide\)", line)
        ]
        if severe_overfull:
            failures.append(f"LaTeX log has severe overfull boxes: {len(severe_overfull)}")
    if failures:
        raise SystemExit("Verification failed:\n- " + "\n- ".join(failures))
    print("Verification passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify generated paper artifacts.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--paper", required=True)
    parser.add_argument("--log", required=True)
    args = parser.parse_args()
    verify(args.results, args.paper, args.log)


if __name__ == "__main__":
    main()
