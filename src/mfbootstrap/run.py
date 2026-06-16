from __future__ import annotations

import argparse

from .results import run_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mutual fund alpha bootstrap analysis.")
    parser.add_argument("--config", required=True, help="YAML config path.")
    parser.add_argument("--out", required=True, help="Output directory for results.json.")
    args = parser.parse_args()
    results = run_from_config(args.config, args.out)
    cs = results["cross_sectional"]
    print(
        "Results complete: "
        f"N={results['data']['n_baseline_funds']}, "
        f"CS max p={cs['pvalues'][0]:.4f}, "
        f"draws={cs['n_draws']}."
    )


if __name__ == "__main__":
    main()
