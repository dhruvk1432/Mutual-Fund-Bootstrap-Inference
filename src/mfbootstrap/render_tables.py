from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from .io import ensure_dir, latex_escape, read_json


def _fmt(x: float | int | None, digits: int = 3) -> str:
    if x is None:
        return "--"
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return latex_escape(x)
    if not (xf == xf):
        return "--"
    if abs(xf) >= 1000 and xf.is_integer():
        return f"{int(xf):,}"
    return f"{xf:.{digits}f}"


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)


def _latex_label(label: str) -> str:
    return latex_escape(str(label).replace("\\%", "%"))


def _rows(labels: Iterable[str], obs: Iterable[float], pvals: Iterable[float], mcse: Iterable[float] | None = None) -> str:
    lines = []
    if mcse is None:
        for lbl, o, p in zip(labels, obs, pvals):
            lines.append(f"{_latex_label(lbl)} & {_fmt(o)} & {_fmt(p, 4)} \\\\")
    else:
        for lbl, o, p, s in zip(labels, obs, pvals, mcse):
            lines.append(f"{_latex_label(lbl)} & {_fmt(o)} & {_fmt(p, 4)} & {_fmt(s, 4)} \\\\")
    return "\n".join(lines)


def _index(labels: list[str], target: str, fallback: int) -> int:
    return labels.index(target) if target in labels else min(fallback, len(labels) - 1)


def _yes_no(value: bool) -> str:
    return "Yes" if value else "No"


def render_tables(results_path: str | Path, out_dir: str | Path) -> None:
    r = read_json(results_path)
    out = ensure_dir(out_dir)
    audit = r["audit_summary"]
    data = r["data"]
    ols = r["ols_summary"]
    labels = r["cross_sectional"]["labels"]

    _write(
        out / "audit_summary.tex",
        rf"""\begin{{tabular}}{{lr}}
\toprule
Audit item & Value \\
\midrule
Sample period & {latex_escape(audit['legacy_summary']['start_date'])}--{latex_escape(audit['legacy_summary']['end_date'])} \\
Monthly observations & {_fmt(audit['shape']['months'], 0)} \\
Fund columns & {_fmt(audit['shape']['funds'], 0)} \\
Observations with $|r|>100\%$ & {_fmt(audit['legacy_returns']['abs_gt_1_count'], 0)} \\
Flagged below $-120\%$ & {_fmt(audit.get('outlier_profile', {}).get('negative_below_lower_count', 0), 0)} \\
Flagged above $100\%$ & {_fmt(audit.get('outlier_profile', {}).get('positive_above_upper_count', audit['return_bounds']['outlier_count']), 0)} \\
Excluded primary-matrix observations & {_fmt(audit['return_bounds']['outlier_count'], 0)} \\
Excluded-observation funds & {_fmt(audit.get('outlier_profile', {}).get('unique_funds'), 0)} \\
Most extreme excluded return & {_fmt(audit.get('outlier_profile', {}).get('max_excluded'), 3)} \\
Clean funds with $\geq 60$ months & {_fmt(audit['obs_per_fund']['clean_ge_60'], 0)} \\
Fund identifiers recovered & No \\
\bottomrule
\end{{tabular}}
""",
    )

    _write(
        out / "ols_summary.tex",
        rf"""\begin{{tabular}}{{lr}}
\toprule
Statistic & Value \\
\midrule
Baseline funds & {_fmt(data['n_baseline_funds'], 0)} \\
Valid OLS $t$-statistics & {_fmt(ols['n_valid'], 0)} \\
Mean alpha (\% monthly) & {_fmt(ols['mean_alpha_monthly_pct'], 3)} \\
Mean alpha (\% annualized) & {_fmt(ols['mean_alpha_annual_pct'], 2)} \\
Mean $t$-statistic & {_fmt(ols['mean_t'], 3)} \\
Median $t$-statistic & {_fmt(ols['median_t'], 3)} \\
Max $t$-statistic & {_fmt(ols['max_t'], 3)} \\
Min $t$-statistic & {_fmt(ols['min_t'], 3)} \\
Funds with $t>2$ & {_fmt(ols['n_t_gt_2'], 0)} \\
Funds with $|t|>1.96$ & {_fmt(ols['n_abs_t_gt_196'], 0)} \\
\bottomrule
\end{{tabular}}
""",
    )

    cs = r["cross_sectional"]
    idx_99 = _index(labels, "99%", 2)
    idx_95 = _index(labels, "95%", 5)
    _write(
        out / "main_bootstrap.tex",
        "\\begin{tabular}{lrrr}\n\\toprule\nStatistic & Observed $t$ & $p$-value & MC s.e. \\\\\n\\midrule\n"
        + _rows(labels, cs["observed"], cs["pvalues"], cs["mcse"])
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    filter_rows = []
    for name, fr in r.get("filter_sensitivity", {}).items():
        if fr.get("skipped"):
            filter_rows.append(
                f"{latex_escape(name)} & {_fmt(fr['min_obs'],0)} & {_fmt(fr['n_funds'],0)} & -- & -- & -- & -- \\\\"
            )
            continue
        filter_rows.append(
            f"{latex_escape(name)} & {_fmt(fr['min_obs'],0)} & {_fmt(fr['n_funds'],0)} & "
            f"{_fmt(fr['observed'][0])} & {_fmt(fr['pvalues'][0],4)} & "
            f"{_fmt(fr['pvalues'][idx_99],4)} & {_fmt(fr['pvalues'][idx_95],4)} \\\\"
        )
    _write(
        out / "filter_sensitivity.tex",
        "\\begin{tabular}{lrrrrrr}\n\\toprule\nFilter & Min months & Funds & Max $t$ & Max $p$ & 99\\% $p$ & 95\\% $p$ \\\\\n\\midrule\n"
        + "\n".join(filter_rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    factor_rows = []
    for name, fr in r.get("factor_sensitivity", {}).items():
        factors_used = ", ".join(fr["factor_names"])
        factor_rows.append(
            f"{latex_escape(name)} & {latex_escape(factors_used)} & {_fmt(fr['n_funds'],0)} & "
            f"{_fmt(fr['observed'][0])} & {_fmt(fr['pvalues'][0],4)} & "
            f"{_fmt(fr['pvalues'][idx_99],4)} & {_fmt(fr['pvalues'][idx_95],4)} \\\\"
        )
    _write(
        out / "factor_sensitivity.tex",
        "\\begin{tabular}{llrrrrr}\n\\toprule\nModel & Factors & Funds & Max $t$ & Max $p$ & 99\\% $p$ & 95\\% $p$ \\\\\n\\midrule\n"
        + "\n".join(factor_rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    unique = r["cross_sectional_unique_dof"]
    block = r["block_bootstrap"]
    _write(
        out / "bootstrap_robustness.tex",
        "\\begin{tabular}{lrrr}\n\\toprule\nStatistic & Primary CS & Unique-dof CS & Block CS \\\\\n\\midrule\n"
        + "\n".join(
            f"{_latex_label(lbl)} & {_fmt(a,4)} & {_fmt(b,4)} & {_fmt(c,4)} \\\\"
            for lbl, a, b, c in zip(labels, cs["pvalues"], unique["pvalues"], block["pvalues"])
        )
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    wild_rows = []
    for name, wr in r["wild"].items():
        wild_rows.append(
            f"{latex_escape(name.replace('_', ' '))} & {_fmt(wr['observed'][0])} & {_fmt(wr['pvalues'][0],4)} & {_fmt(wr['mcse'][0],4)} \\\\"
        )
    _write(
        out / "wild_robustness.tex",
        "\\begin{tabular}{lrrr}\n\\toprule\nWild bootstrap & Max $t$ & Max $p$-value & MC s.e. \\\\\n\\midrule\n"
        + "\n".join(wild_rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    full_wild_rows = []
    for name, wr in r.get("full_sample_wild", {}).items():
        fund_summary = wr.get("fund_pvalue_summary", {})
        counts = fund_summary.get("counts_below", {})
        expected = fund_summary.get("expected_below_uniform", {})
        full_wild_rows.append(
            f"{latex_escape(name)} & {_fmt(wr['n_funds'],0)} & {_fmt(wr['observed'][0])} & "
            f"{_fmt(wr['pvalues'][0],4)} & {_fmt(wr['mcse'][0],4)} & "
            f"{_fmt(counts.get('0.05'),0)} & {_fmt(expected.get('0.05'),1)} \\\\"
        )
    _write(
        out / "full_sample_wild.tex",
        "\\begin{tabular}{lrrrrrr}\n\\toprule\nFull-sample wild run & Funds & Max $t$ & Max $p$ & MC s.e. & Fund $p<0.05$ & Uniform exp. \\\\\n\\midrule\n"
        + "\n".join(full_wild_rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    robust_rows = []
    for name, rr in r["robust_covariances"].items():
        robust_rows.append(
            f"{latex_escape(name)} & {_fmt(rr['n_valid'],0)} & {_fmt(rr['observed'][0])} & {_fmt(rr['observed'][idx_99])} & {_fmt(rr['observed'][idx_95])} \\\\"
        )
    _write(
        out / "robust_covariances.tex",
        "\\begin{tabular}{lrrrr}\n\\toprule\nCovariance & Funds & Max & 99\\% & 95\\% \\\\\n\\midrule\n"
        + "\n".join(robust_rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    sub_rows = []
    for name, sr in r["subperiods"].items():
        sub_rows.append(
            f"{latex_escape(name)} & {latex_escape(sr['start'])}--{latex_escape(sr['end'])} & {_fmt(sr['n_months'],0)} & {_fmt(sr['n_funds'],0)} & {_fmt(sr['observed'][0])} & {_fmt(sr['pvalues'][0],4)} & {_fmt(sr.get('max_holm_pvalue'),4)} \\\\"
        )
    _write(
        out / "subperiods.tex",
        "\\begin{tabular}{llrrrrr}\n\\toprule\nPeriod & Dates & Months & Funds & Max $t$ & Raw max $p$ & Holm max $p$ \\\\\n\\midrule\n"
        + "\n".join(sub_rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    contrast_rows = []
    for name, cr in r.get("subperiod_contrasts", {}).items():
        sr = r["subperiods"][name]
        contrast_rows.append(
            f"{latex_escape(name)} & {latex_escape(sr['start'])}--{latex_escape(sr['end'])} & "
            f"{_fmt(cr['max']['excess_vs_null_mean'])} & {_fmt(cr['max']['null_p95'])} & "
            f"{_fmt(cr['max_pvalue'],4)} & {_fmt(cr['max_holm_pvalue'],4)} & "
            f"{_yes_no(bool(sr.get('max_raw_borderline') or sr.get('max_holm_borderline')))} \\\\"
        )
    _write(
        out / "subperiod_contrasts.tex",
        "\\begin{tabular}{llrrrrr}\n\\toprule\nPeriod & Dates & Max excess & Null 95\\% max & Raw max $p$ & Holm max $p$ & Borderline \\\\\n\\midrule\n"
        + "\n".join(contrast_rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    skipped_rows = []
    for sr in r.get("skipped_subperiods", []):
        skipped_rows.append(
            f"{latex_escape(sr['name'])} & {latex_escape(sr['start'])}--{latex_escape(sr['end'])} & {_fmt(sr['n_months'],0)} & {latex_escape(sr['reason'])} \\\\"
        )
    _write(
        out / "skipped_subperiods.tex",
        "\\begin{tabular}{llrl}\n\\toprule\nWindow & Dates & Months & Reason \\\\\n\\midrule\n"
        + "\n".join(skipped_rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    _write(
        out / "metadata_gate.tex",
        latex_escape(data["metadata_gate"]),
    )

    print(f"Rendered LaTeX tables to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render LaTeX tables from results.json.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    render_tables(args.results, args.out)


if __name__ == "__main__":
    main()
