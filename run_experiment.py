"""
CLI entry point for running QFT-VQE benchmark experiments.

Usage:
    python run_experiment.py                          # quick_test.yaml, results/
    python run_experiment.py --config configs/full_benchmark.yaml
    python run_experiment.py --dry-run                # list jobs without running
    python run_experiment.py --hpc                    # sequential, for SLURM nodes
    python run_experiment.py --n-workers 4            # override thread count
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="QFT-VQE Benchmark Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--config", type=Path, default=Path("configs/quick_test.yaml"),
        help="Path to YAML experiment config",
    )
    p.add_argument(
        "--results-dir", type=Path, default=Path("results"),
        help="Directory for CSV results and convergence JSON files",
    )
    p.add_argument(
        "--n-workers", type=int, default=-1,
        help="Number of parallel threads (-1 = cpu_count - 1)",
    )
    p.add_argument(
        "--hpc", action="store_true",
        help="Sequential mode for HPC array jobs (disables threading)",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Print job count and first few run keys, then exit",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.config.exists():
        print(f"[ERROR] Config file not found: {args.config}")
        sys.exit(1)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    exp_name = config.get("experiment", {}).get("name", "experiment")
    print(f"Experiment : {exp_name}")
    print(f"Config     : {args.config}")
    print(f"Results dir: {args.results_dir}")
    print(f"Device     : {config.get('device', 'default.qubit')}")
    if args.hpc:
        print("Mode       : HPC sequential")
    else:
        workers = args.n_workers if args.n_workers != -1 else "auto"
        print(f"Workers    : {workers} threads")

    if args.dry_run:
        from qft_vqe.runner import build_job_list
        jobs = build_job_list(config)
        print(f"\nDry run: {len(jobs)} total jobs would be submitted.")
        for j in jobs[:10]:
            print(f"  {j.run_key}")
        if len(jobs) > 10:
            print(f"  ... and {len(jobs) - 10} more")
        return

    from qft_vqe.runner import run_experiment
    run_experiment(
        config=config,
        results_dir=args.results_dir,
        n_workers=args.n_workers,
        hpc_mode=args.hpc,
    )


if __name__ == "__main__":
    main()
