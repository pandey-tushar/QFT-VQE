"""
CLI for statistical method comparison (paired tests, CIs, multiple-comparison
correction) on a raw per-seed results CSV.

Usage:
    python analyze_results.py --raw results/full_benchmark_raw.csv
    python analyze_results.py --raw results/controls_pilot_raw.csv --metric infidelity
    python analyze_results.py --raw results/x_raw.csv --baseline Hadamard-Before

Outputs results/<exp>_stats.csv and prints a markdown table. See
qft_vqe/analysis.py for the methodology (Wilcoxon signed-rank pairing by seed,
Wilson win-rate CIs, Holm-Bonferroni family-wise correction, bootstrap CIs on
the median log10 error ratio).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="QFT-VQE statistical method comparison",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--raw", type=Path, required=True,
                   help="Raw per-seed CSV (results/<exp>_raw.csv)")
    p.add_argument("--baseline", type=str, default="Standard",
                   help="Baseline method for all comparisons")
    p.add_argument("--metric", type=str, default="rel_error_pct",
                   help="Raw-CSV column to compare (e.g. rel_error_pct, "
                        "infidelity, abs_error_best, gap_normalized_error)")
    p.add_argument("--out", type=Path, default=None,
                   help="Output stats CSV (default: <raw dir>/<exp>_stats.csv)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.raw.exists():
        print(f"[ERROR] Raw CSV not found: {args.raw}")
        sys.exit(1)

    import pandas as pd

    from qft_vqe.analysis import method_comparison_table

    df = pd.read_csv(args.raw)
    if args.metric not in df.columns:
        print(f"[ERROR] Metric column {args.metric!r} not in {args.raw}")
        print(f"        Available: {sorted(df.columns)}")
        sys.exit(1)

    print(f"[STATS] {len(df)} runs | baseline = {args.baseline} | metric = {args.metric}")
    table = method_comparison_table(df, baseline=args.baseline, metric=args.metric)
    if table.empty:
        print("[STATS] Nothing to compare (no non-baseline methods found).")
        sys.exit(0)

    out = args.out or args.raw.with_name(
        args.raw.stem.replace("_raw", "") + "_stats.csv"
    )
    table.to_csv(out, index=False)
    print(f"[STATS] Written: {out}\n")

    display = table[[
        "method", "n_pairs", "win_rate", "win_ci_low", "win_ci_high",
        "median_log10_ratio", "p_holm", "significant_5pct",
    ]].copy()
    display["win_rate"] = display["win_rate"].map("{:.2f}".format)
    display["win_ci"] = (
        "[" + display["win_ci_low"].map("{:.2f}".format)
        + ", " + display["win_ci_high"].map("{:.2f}".format) + "]"
    )
    display["median_log10_ratio"] = display["median_log10_ratio"].map("{:+.3f}".format)
    display["p_holm"] = display["p_holm"].map("{:.2e}".format)
    display = display[[
        "method", "n_pairs", "win_rate", "win_ci",
        "median_log10_ratio", "p_holm", "significant_5pct",
    ]]
    print(display.to_string(index=False))
    print(
        "\n[STATS] win_rate: fraction of paired (model,size,ansatz,optimizer,seed)\n"
        "        runs where the method beats the baseline; CI = Wilson 95%.\n"
        "        median_log10_ratio < 0 means the method's metric is smaller\n"
        "        (better); p_holm = Holm-corrected Wilcoxon signed-rank p."
    )


if __name__ == "__main__":
    main()
