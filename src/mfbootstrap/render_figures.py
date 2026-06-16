from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .io import ensure_dir, load_npz_array, read_json
from .regression import fit_factor_model


def _finite(values):
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def _label(label: str) -> str:
    return str(label).replace("\\%", "%")


def render_figures(results_path: str | Path, out_dir: str | Path) -> None:
    r = read_json(results_path)
    out = ensure_dir(out_dir)
    audit_dir = Path(r["config"]["audit_dir"])
    ret = load_npz_array(audit_dir / r["config"]["data_file"], "retmat")
    factors = load_npz_array(audit_dir / r["config"]["factor_file"], "ff4fac")
    obs = np.sum(np.isfinite(ret), axis=0)
    ret_base = ret[:, obs >= int(r["config"]["min_obs"])]
    fit = fit_factor_model(ret_base, factors, min_obs=8)
    tstats = fit.tstats[np.isfinite(fit.tstats)]

    plt.rcParams.update({"font.family": "serif", "axes.grid": True, "grid.alpha": 0.25})

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.hist(tstats, bins=80, density=True, color="#4C78A8", alpha=0.75, edgecolor="white", linewidth=0.3)
    x = np.linspace(-6, 6, 500)
    ax.plot(x, np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi), color="#D62728", lw=1.5, label="$N(0,1)$")
    ax.set_xlabel("$t$-statistic")
    ax.set_ylabel("Density")
    ax.set_title("Fund-level four-factor alpha $t$-statistics")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_tstat_histogram.pdf")
    plt.close(fig)

    cs = r["cross_sectional"]
    draws = np.asarray(cs["draws"], dtype=float)
    labels = cs["labels"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    for ax, idx in zip(axes.ravel(), [0, 2, 5, 6]):
        d = _finite(draws[:, idx])
        ax.hist(d, bins=35, density=True, color="#4C78A8", alpha=0.7, edgecolor="white", linewidth=0.3)
        ax.axvline(cs["observed"][idx], color="#D62728", ls="--", lw=1.4)
        ax.set_title(f"{_label(labels[idx])}: p={cs['pvalues'][idx]:.3f}")
        ax.set_xlabel("$t$")
    fig.tight_layout()
    fig.savefig(out / "fig_bootstrap_null.pdf")
    plt.close(fig)

    wild = r["wild"]["mammen_independent"]
    wdraws = np.asarray(wild["draws"], dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.hist(_finite(wdraws[:, 0]), bins=35, density=True, color="#59A14F", alpha=0.75, edgecolor="white", linewidth=0.3)
    ax.axvline(wild["observed"][0], color="#D62728", ls="--", lw=1.4, label=f"Observed={wild['observed'][0]:.2f}")
    ax.set_xlabel("Max $t$-statistic")
    ax.set_ylabel("Density")
    ax.set_title(f"Wild bootstrap max null, Mammen weights (p={wild['pvalues'][0]:.3f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_wild_null.pdf")
    plt.close(fig)

    if r.get("filter_sensitivity"):
        names = list(r["filter_sensitivity"].keys())
        max_p = [r["filter_sensitivity"][n]["pvalues"][0] for n in names]
        p99 = [r["filter_sensitivity"][n]["pvalues"][2] for n in names]
        x = np.arange(len(names))
        width = 0.35
        fig, ax = plt.subplots(figsize=(6.8, 4.0))
        ax.bar(x - width / 2, max_p, width, label="max", color="#4C78A8")
        ax.bar(x + width / 2, p99, width, label="99%", color="#F28E2B")
        ax.axhline(0.05, color="#D62728", ls="--", lw=1)
        ax.axhline(0.10, color="#B07AA1", ls="--", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15, ha="right")
        ax.set_ylabel("Bootstrap $p$-value")
        ax.set_title("Filter-threshold sensitivity")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "fig_filter_sensitivity.pdf")
        plt.close(fig)

    if r.get("factor_sensitivity"):
        names = list(r["factor_sensitivity"].keys())
        max_p = [r["factor_sensitivity"][n]["pvalues"][0] for n in names]
        p99 = [r["factor_sensitivity"][n]["pvalues"][2] for n in names]
        x = np.arange(len(names))
        width = 0.35
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        ax.bar(x - width / 2, max_p, width, label="max", color="#4C78A8")
        ax.bar(x + width / 2, p99, width, label="99%", color="#F28E2B")
        ax.axhline(0.05, color="#D62728", ls="--", lw=1)
        ax.axhline(0.10, color="#B07AA1", ls="--", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15, ha="right")
        ax.set_ylabel("Bootstrap $p$-value")
        ax.set_title("Factor-specification sensitivity")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "fig_factor_sensitivity.pdf")
        plt.close(fig)

    if r.get("full_sample_wild"):
        first_name = next(iter(r["full_sample_wild"]))
        full_wild = r["full_sample_wild"][first_name]
        fdraws = np.asarray(full_wild["draws"], dtype=float)
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.hist(_finite(fdraws[:, 0]), bins=35, density=True, color="#59A14F", alpha=0.75, edgecolor="white", linewidth=0.3)
        ax.axvline(full_wild["observed"][0], color="#D62728", ls="--", lw=1.4, label=f"Observed={full_wild['observed'][0]:.2f}")
        ax.set_xlabel("Max $t$-statistic")
        ax.set_ylabel("Density")
        ax.set_title(f"Full-sample wild max null ({first_name}, p={full_wild['pvalues'][0]:.3f})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "fig_full_sample_wild_null.pdf")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    names = list(r["subperiods"].keys())
    x = np.arange(len(names))
    max_p = [r["subperiods"][n]["pvalues"][0] for n in names]
    p99 = [r["subperiods"][n]["pvalues"][2] for n in names]
    width = 0.35
    ax.bar(x - width / 2, max_p, width, label="max", color="#4C78A8")
    ax.bar(x + width / 2, p99, width, label="99%", color="#F28E2B")
    ax.axhline(0.05, color="#D62728", ls="--", lw=1)
    ax.axhline(0.10, color="#B07AA1", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Bootstrap $p$-value")
    ax.set_title("Exploratory subperiod bootstrap evidence")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_subperiods.pdf")
    plt.close(fig)

    print(f"Rendered figures to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render paper figures from results.json.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    render_figures(args.results, args.out)


if __name__ == "__main__":
    main()
