"""
CLI entry point for generating all QFT-VQE result plots.

Usage:
    python plot_results.py --results results/quick_test.csv
    python plot_results.py --results results/full_benchmark.csv --output-dir plots/full
    python plot_results.py --results results/quick_test.csv --convergence-dir results/convergence
    python plot_results.py --results results/quick_test.csv --model TightBinding --n-sites 4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="QFT-VQE Plot Generator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--results", type=Path, required=True,
        help="Path to aggregated summary CSV (e.g. results/quick_test.csv)",
    )
    p.add_argument(
        "--output-dir", type=Path, default=Path("plots"),
        help="Directory to save plot PNG/PDF files",
    )
    p.add_argument(
        "--convergence-dir", type=Path, default=None,
        help="Directory containing per-run convergence JSON files",
    )
    p.add_argument(
        "--model", type=str, default=None,
        help="Filter convergence plots to a specific model",
    )
    p.add_argument(
        "--n-sites", type=int, default=None,
        help="Filter convergence plots to a specific chain size",
    )
    p.add_argument(
        "--no-show", action="store_true",
        help="Do not call plt.show(); useful for headless servers",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.results.exists():
        print(f"[ERROR] Results file not found: {args.results}")
        sys.exit(1)

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")

    import pandas as pd

    from qft_vqe.plotting import load_results, plot_convergence_curves, save_all_plots

    df = load_results(args.results)
    print(f"Loaded {len(df)} rows from {args.results}")
    print(f"Methods  : {sorted(df['method'].unique())}")
    print(f"Models   : {sorted(df['model'].unique())}")
    print(f"Sizes    : {sorted(df['n_sites'].unique())}")
    print(f"Ansatze  : {sorted(df['ansatz'].unique())}")
    print(f"Max seeds: {df['n_seeds'].max()}")

    # Sibling raw CSV (results/<exp>_raw.csv) enables the per-seed statistical
    # figures (win-rate CIs, cost-fair convergence).
    raw_path = args.results.with_name(args.results.stem + "_raw.csv")
    df_raw = None
    if raw_path.exists():
        df_raw = pd.read_csv(raw_path)
        print(f"Raw data : {len(df_raw)} runs from {raw_path}")

    save_all_plots(df, output_dir=args.output_dir,
                   convergence_dir=args.convergence_dir, df_raw=df_raw)

    # Extra convergence plot if model/n_sites specified
    if args.convergence_dir and (args.model or args.n_sites):
        plot_convergence_curves(
            df, args.convergence_dir,
            model_filter=args.model,
            n_sites_filter=args.n_sites,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
