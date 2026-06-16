from __future__ import annotations

import argparse

from .audit import audit_extended_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and clean WRDS-derived mutual fund matrices.")
    parser.add_argument("--input", required=True, help="Input directory containing extended_data npz/json files.")
    parser.add_argument("--out", required=True, help="Output audit directory.")
    args = parser.parse_args()

    result = audit_extended_data(args.input, args.out)
    s = result.summary
    print(
        "Audit complete: "
        f"{s['shape']['months']} months x {s['shape']['funds']} funds; "
        f"{s['return_bounds']['outlier_count']} outliers excluded from clean matrix."
    )
    print(f"Metadata gate: {s['metadata']['hard_gate']}")


if __name__ == "__main__":
    main()
