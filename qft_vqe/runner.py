from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pennylane as qml

from .ansatze import count_params
from .circuits import build_qnode
from .hamiltonians import (
    HAMILTONIAN_BUILDERS,
    build_pl_hamiltonian,
    exact_ground_state_energy,
)
from .optimizers import run_optimization

CHECKPOINT_EVERY = 5  # Aggregate and save summary every N completed runs


# ---------------------------------------------------------------------------
# Run specification
# ---------------------------------------------------------------------------

@dataclass
class RunSpec:
    model: str
    n_sites: int
    ansatz: str
    method: str
    optimizer: str
    seed: int
    reps: int
    max_iter: int
    exact_energy: float
    ham_params: dict
    device_name: str
    shots: int | None = None
    init_scale: float = np.pi  # init params ~ uniform(-init_scale, init_scale)

    def __post_init__(self):
        self.run_key = (
            f"{self.model}__{self.n_sites}q__{self.ansatz}"
            f"__{self.optimizer}__{self.method}__seed{self.seed}"
        )
        if self.init_scale != np.pi:  # keep default keys unchanged
            self.run_key += f"__init{self.init_scale:g}"

    @property
    def config_key(self) -> str:
        """Unique key for the (model, n_sites, ansatz, optimizer, method) group."""
        return (
            f"{self.model}__{self.n_sites}q__{self.ansatz}"
            f"__{self.optimizer}__{self.method}"
        )


# ---------------------------------------------------------------------------
# Single trial execution  (safe for concurrent threads)
# ---------------------------------------------------------------------------

def execute_single_run(spec: RunSpec) -> dict:
    try:
        term_list = HAMILTONIAN_BUILDERS[spec.model](spec.n_sites, **spec.ham_params)
        H = build_pl_hamiltonian(spec.n_sites, term_list)

        n_params = count_params(spec.ansatz, spec.n_sites, spec.reps)
        # Seed controls only initial parameters
        init_params = np.random.default_rng(spec.seed).uniform(-spec.init_scale, spec.init_scale, n_params)

        circuit = build_qnode(
            spec.n_sites, H, spec.method, spec.ansatz, spec.reps, spec.device_name,
            shots=spec.shots, device_seed=spec.seed,
        )
        opt = run_optimization(
            circuit, init_params, spec.optimizer, spec.max_iter, seed=spec.seed
        )

        # Shot-noise protocol: the optimizer sees noisy energies, but we SCORE the
        # final parameters exactly (shots=None) so the recorded error reflects
        # optimization quality, not residual measurement noise on the final eval.
        if spec.shots is not None and opt.final_params is not None:
            exact_circuit = build_qnode(
                spec.n_sites, H, spec.method, spec.ansatz, spec.reps, spec.device_name,
                shots=None,
            )
            final_energy = float(exact_circuit(opt.final_params))
        else:
            final_energy = opt.final_energy

        abs_err = abs(final_energy - spec.exact_energy)
        rel_err = (
            abs_err / abs(spec.exact_energy) * 100.0
            if abs(spec.exact_energy) > 1e-10
            else abs_err
        )

        return {
            "run_key": spec.run_key,
            "model": spec.model,
            "n_sites": spec.n_sites,
            "ansatz": spec.ansatz,
            "method": spec.method,
            "optimizer": spec.optimizer,
            "seed": spec.seed,
            "reps": spec.reps,
            "max_iter": spec.max_iter,
            "n_params": n_params,
            "final_energy": final_energy,
            "exact_energy": spec.exact_energy,
            "abs_error": abs_err,
            "rel_error_pct": rel_err,
            "n_steps": opt.n_steps,
            "wall_time_s": opt.wall_time_s,
            "success": True,
            "error_msg": "",
            "pennylane_version": qml.version(),
            "convergence": opt.convergence,
        }

    except Exception as exc:
        n_params = count_params(spec.ansatz, spec.n_sites, spec.reps)
        return {
            "run_key": spec.run_key,
            "model": spec.model,
            "n_sites": spec.n_sites,
            "ansatz": spec.ansatz,
            "method": spec.method,
            "optimizer": spec.optimizer,
            "seed": spec.seed,
            "reps": spec.reps,
            "max_iter": spec.max_iter,
            "n_params": n_params,
            "final_energy": float("nan"),
            "exact_energy": spec.exact_energy,
            "abs_error": float("nan"),
            "rel_error_pct": float("nan"),
            "n_steps": 0,
            "wall_time_s": 0.0,
            "success": False,
            "error_msg": str(exc),
            "pennylane_version": qml.version(),
            "convergence": [],
        }


# ---------------------------------------------------------------------------
# Job list builder
# ---------------------------------------------------------------------------

def build_job_list(config: dict) -> list[RunSpec]:
    vqe = config["vqe"]
    ham_params_map: dict = config.get("hamiltonian_params", {})
    device_name: str = config.get("device", "default.qubit")
    shots = config.get("shots", None)

    print("Computing exact ground state energies...")
    exact_cache: dict[tuple, float] = {}
    for model in config["models"]:
        params = ham_params_map.get(model, {})
        for n in config["chain_sizes"]:
            term_list = HAMILTONIAN_BUILDERS[model](n, **params)
            e = exact_ground_state_energy(term_list, n)
            exact_cache[(model, n)] = e
            print(f"  {model:22s} | {n:2d}q | E_exact = {e:.6f}")

    specs: list[RunSpec] = []
    for model in config["models"]:
        for n in config["chain_sizes"]:
            for ansatz in config["ansatze"]:
                for optimizer in config["optimizers"]:
                    for method in config["methods"]:
                        for seed in vqe["seeds"]:
                            specs.append(RunSpec(
                                model=model,
                                n_sites=n,
                                ansatz=ansatz,
                                method=method,
                                optimizer=optimizer,
                                seed=seed,
                                reps=vqe["reps"],
                                max_iter=vqe["max_iter"],
                                exact_energy=exact_cache[(model, n)],
                                ham_params=ham_params_map.get(model, {}),
                                device_name=device_name,
                                shots=shots,
                                init_scale=float(vqe.get("init_scale", np.pi)),
                            ))
    return specs


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

_RAW_COLUMNS = [
    "run_key", "model", "n_sites", "ansatz", "method", "optimizer", "seed",
    "reps", "max_iter", "n_params", "final_energy", "exact_energy",
    "abs_error", "rel_error_pct", "n_steps", "wall_time_s",
    "success", "error_msg", "pennylane_version",
]


def load_completed_keys(raw_path: Path) -> set[str]:
    if not raw_path.exists():
        return set()
    try:
        df = pd.read_csv(raw_path, usecols=["run_key"])
        return set(df["run_key"].tolist())
    except Exception:
        return set()


def _append_raw_row(row: dict, raw_path: Path, lock: threading.Lock) -> None:
    flat = {k: row[k] for k in _RAW_COLUMNS if k in row}
    with lock:
        write_header = not raw_path.exists()
        pd.DataFrame([flat]).to_csv(raw_path, mode="a", header=write_header, index=False)


def _save_convergence(row: dict, convergence_dir: Path) -> None:
    if row.get("convergence"):
        path = convergence_dir / f"{row['run_key']}.json"
        with open(path, "w") as f:
            json.dump(row["convergence"], f)


def aggregate_raw_to_summary(raw_path: Path, summary_path: Path) -> pd.DataFrame:
    """
    Read the raw per-seed CSV, aggregate to one row per (config), store
    per-seed arrays as JSON strings alongside mean/std/min/max statistics.
    """
    if not raw_path.exists():
        return pd.DataFrame()

    df_raw = pd.read_csv(raw_path)
    df_raw = df_raw[df_raw["success"].astype(bool)]
    if df_raw.empty:
        return pd.DataFrame()

    group_cols = ["model", "n_sites", "ansatz", "method", "optimizer"]
    records = []

    for key, grp in df_raw.groupby(group_cols, sort=True):
        grp = grp.sort_values("seed")
        rel_errs = grp["rel_error_pct"].tolist()
        abs_errs = grp["abs_error"].tolist()
        final_es = grp["final_energy"].tolist()
        times = grp["wall_time_s"].tolist()

        n = len(rel_errs)
        records.append({
            "model": key[0],
            "n_sites": key[1],
            "ansatz": key[2],
            "method": key[3],
            "optimizer": key[4],
            "reps": int(grp["reps"].iloc[0]),
            "max_iter": int(grp["max_iter"].iloc[0]),
            "n_params": int(grp["n_params"].iloc[0]),
            "exact_energy": float(grp["exact_energy"].iloc[0]),
            "n_seeds": n,
            "seeds": json.dumps(grp["seed"].tolist()),
            "rel_errors_pct": json.dumps(rel_errs),
            "abs_errors": json.dumps(abs_errs),
            "final_energies": json.dumps(final_es),
            "wall_times_s": json.dumps(times),
            "mean_rel_error": float(np.mean(rel_errs)),
            "std_rel_error": float(np.std(rel_errs, ddof=1)) if n > 1 else 0.0,
            "min_rel_error": float(np.min(rel_errs)),
            "max_rel_error": float(np.max(rel_errs)),
            "mean_abs_error": float(np.mean(abs_errs)),
            "std_abs_error": float(np.std(abs_errs, ddof=1)) if n > 1 else 0.0,
            "mean_wall_time_s": float(np.mean(times)),
            "pennylane_version": grp["pennylane_version"].iloc[0],
            "last_updated": pd.Timestamp.now().isoformat(),
        })

    df_summary = pd.DataFrame(records)
    df_summary.to_csv(summary_path, index=False)
    return df_summary


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    config: dict,
    results_dir: Path,
    n_workers: int = -1,
    hpc_mode: bool = False,
) -> pd.DataFrame:
    """
    Run all VQE trials defined by config.

    Args:
        config:      Loaded YAML config dict.
        results_dir: Directory for raw CSV, summary CSV, and convergence JSON files.
        n_workers:   Thread count. -1 = cpu_count - 1. Ignored when hpc_mode=True.
        hpc_mode:    Sequential execution — use this inside SLURM array jobs.

    Returns:
        Aggregated summary DataFrame (one row per config group).
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    convergence_dir = results_dir / "convergence"
    convergence_dir.mkdir(exist_ok=True)

    exp_name: str = config.get("experiment", {}).get("name", "experiment")
    raw_path = results_dir / f"{exp_name}_raw.csv"
    summary_path = results_dir / f"{exp_name}.csv"

    # Build jobs and skip already-completed runs
    all_specs = build_job_list(config)
    completed_keys = load_completed_keys(raw_path)
    pending = [s for s in all_specs if s.run_key not in completed_keys]

    total = len(all_specs)
    n_done_before = len(completed_keys)
    t_start = time.time()
    start_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(
        f"\nStart: {start_iso}\n"
        f"Jobs: {total} total | {n_done_before} already done | {len(pending)} pending\n"
        + "=" * 70
    )

    if not pending:
        print("Nothing to run. Loading existing summary.")
        return aggregate_raw_to_summary(raw_path, summary_path)

    if n_workers == -1:
        n_workers = max(1, (os.cpu_count() or 2) - 1)

    write_lock = threading.Lock()
    completed_count = n_done_before
    since_checkpoint = 0

    def process_result(row: dict) -> None:
        nonlocal completed_count, since_checkpoint
        _append_raw_row(row, raw_path, write_lock)
        _save_convergence(row, convergence_dir)
        completed_count += 1
        since_checkpoint += 1

        elapsed = time.time() - t_start
        done_this_session = completed_count - n_done_before
        rate = done_this_session / elapsed if elapsed > 0 else 1.0
        eta_s = (total - completed_count) / rate if rate > 0 else 0.0

        status = "OK  " if row["success"] else "FAIL"
        tag = "+" if row["method"] != "Standard" else " "
        ts = datetime.now().strftime("%H:%M:%S")
        print(
            f"  [{ts} | elapsed {elapsed/60:6.1f}m] "
            f"[{completed_count:4d}/{total}] {tag} {row['method']:18s} | "
            f"{row['model']:18s} {row['optimizer']:8s} {row['n_sites']:2d}q | "
            f"err={row['rel_error_pct']:7.2f}% | {row['wall_time_s']:.1f}s | "
            f"ETA {eta_s / 60:.1f}m [{status}]",
            flush=True,
        )

        if since_checkpoint >= CHECKPOINT_EVERY:
            aggregate_raw_to_summary(raw_path, summary_path)
            since_checkpoint = 0

    if hpc_mode or n_workers <= 1:
        for spec in pending:
            process_result(execute_single_run(spec))
    else:
        # ProcessPoolExecutor: each worker is an isolated process, safe for
        # lightning.qubit/lightning.gpu whose C++ backends are not thread-safe.
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(execute_single_run, s): s for s in pending}
            for future in as_completed(futures):
                try:
                    row = future.result()
                except Exception as exc:
                    spec = futures[future]
                    row = {
                        "run_key": spec.run_key,
                        "model": spec.model, "n_sites": spec.n_sites,
                        "ansatz": spec.ansatz, "method": spec.method,
                        "optimizer": spec.optimizer, "seed": spec.seed,
                        "reps": spec.reps, "max_iter": spec.max_iter,
                        "n_params": count_params(spec.ansatz, spec.n_sites, spec.reps),
                        "final_energy": float("nan"), "exact_energy": spec.exact_energy,
                        "abs_error": float("nan"), "rel_error_pct": float("nan"),
                        "n_steps": 0, "wall_time_s": 0.0,
                        "success": False, "error_msg": str(exc),
                        "pennylane_version": qml.version(), "convergence": [],
                    }
                process_result(row)

    # Final save
    df_summary = aggregate_raw_to_summary(raw_path, summary_path)
    total_time = time.time() - t_start
    end_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(
        f"\n{'=' * 70}\n"
        f"  Started : {start_iso}\n"
        f"  Ended   : {end_iso}\n"
        f"  Duration: {total_time:.1f}s ({total_time / 60:.1f} min, {total_time / 3600:.2f} h)\n"
        f"  Done    : {completed_count}/{total} runs\n"
        f"  Raw     : {raw_path}\n"
        f"  Summary : {summary_path}\n"
        f"{'=' * 70}"
    )
    return df_summary
