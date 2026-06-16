# Reproducibility Note

This repository treats the WRDS-derived mutual-fund returns and factor inputs in
`extended_data/` as the source inputs for the paper. The primary analysis audits
and cleans those inputs before inference.

## Runtime

Verified local runtime:

```bash
/opt/anaconda3/bin/python3
```

Install requirements only if needed:

```bash
/opt/anaconda3/bin/python3 -m pip install -r requirements.txt
```

Set `MPLCONFIGDIR=/private/tmp/mpl` when rendering figures because the default
Matplotlib cache under the home directory may not be writable.

## Commands

```bash
make test
make audit
make results
make tables
make figures
make paper
make verify
```

For a fast end-to-end smoke run and verification:

```bash
make smoke
make verify-smoke
```

The production config is `configs/baseline.yml` and uses 5,000 bootstrap
replications for primary cross-sectional results, wild results, filter
sensitivity, factor sensitivity, full-clean-sample wild results, and subperiod
results. The smoke config runs the same analysis graph with fewer replications
and is for code verification only; do not use smoke tables for empirical claims.

## Data Artifacts

- Raw WRDS-derived inputs: `extended_data/retmat_extended.npz`,
  `extended_data/ff4fac_extended.npz`, `extended_data/data_summary.json`.
- Audit outputs: `build/audit/audit_summary.json`,
  `build/audit/outlier_report.csv`, `build/audit/retmat_clean.npz`,
  `build/audit/months.csv`, `build/audit/fund_ids.csv`.
- Results: `build/results/results.json`.
- Generated manuscript assets: `paper/tables/*.tex`, `paper/figures/*.pdf`.
- New robustness outputs include filter-threshold sensitivity, factor-model
  sensitivity, full-clean-sample wild bootstrap, subperiod contrasts, and
  Holm-adjusted multiplicity diagnostics.

## Known Limitations

- Exact fund identifiers and CRSP portfolio identifiers are not bundled with the
  analysis matrix. The month index is recovered from the date range.
- Extreme WRDS-derived returns flagged by the audit are excluded from every
  reported inferential run.
- Alpha is benchmark-model dependent; the baseline model is Carhart four-factor.
- Wild-bootstrap variants answer different dependence questions and should not
  be interpreted as identical tests.
- Subperiod and regulatory-window checks are exploratory. The panel begins in
  1987, so a literal pre-ITSFEA anti-insider-trading-law test is too
  short for credible four-factor bootstrap inference.
- Production p-values have Monte Carlo error; the paper reports MC standard
  errors and treats borderline results conservatively.

## Knowledge Graph Use

The `Options_Portfolio_Model` knowledge graph was used as a methodological
routing aid for bootstrap validity, alpha/factor terminology, backtest hygiene,
and market-efficiency caveats. Academic claims in the paper cite underlying
published sources rather than the knowledge-graph summaries.
