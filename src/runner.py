from __future__ import annotations

import json
import math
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

from .ansatze import SUPPORTED_ANSATZE, count_params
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
    sweep_param: str = ""              # e.g. "mu"; "" = not swept
    sweep_value: float | None = None
    shots: int | None = None           # finite shots for NISQ optimization; None = exact
    shots_swept: bool = False          # True only when shots is a swept dimension

    @property
    def _sweep_tag(self) -> str:
        # Empty when not swept, so legacy run_keys are byte-identical and
        # existing raw CSVs stay resumable.
        return f"__{self.sweep_param}{self.sweep_value:g}" if self.sweep_param else ""

    @property
    def _shots_tag(self) -> str:
        # Empty unless shots is a swept dimension, mirroring _sweep_tag: keeps
        # fixed-shots and exact run_keys byte-identical to legacy.
        return f"__shots{self.shots}" if self.shots_swept else ""

    def __post_init__(self):
        self.run_key = (
            f"{self.model}{self._sweep_tag}{self._shots_tag}__{self.n_sites}q__{self.ansatz}"
            f"__{self.optimizer}__{self.method}__seed{self.seed}"
        )

    @property
    def config_key(self) -> str:
        """Unique key for the (model, sweep, n_sites, ansatz, optimizer, method) group."""
        return (
            f"{self.model}{self._sweep_tag}{self._shots_tag}__{self.n_sites}q__{self.ansatz}"
            f"__{self.optimizer}__{self.method}"
        )


# ---------------------------------------------------------------------------
# Single trial execution  (safe for concurrent threads)
# ---------------------------------------------------------------------------

def execute_single_run(spec: RunSpec) -> dict:
    try:
        term_list = HAMILTONIAN_BUILDERS[spec.model](spec.n_sites, **spec.ham_params)
        H = build_pl_hamiltonian(spec.n_sites, term_list)

        n_params = count_params(spec.ansatz, spec.n_sites, spec.reps, model=spec.model)
        # Seed controls only initial parameters. HVA starts near its reference
        # state by design (small angles); other ansaetze keep the legacy +-pi.
        init_scale = 0.01 * np.pi if spec.ansatz == "HVA" else np.pi
        init_params = np.random.default_rng(spec.seed).uniform(
            -init_scale, init_scale, n_params
        )

        circuit = build_qnode(
            spec.n_sites, H, spec.method, spec.ansatz, spec.reps, spec.device_name,
            model=spec.model,
            # adjoint only for the gradient consumer on EXACT runs; COBYLA/SPSA
            # keep the numpy-interface QNode so archived runs reproduce bit-for-bit.
            # Under finite shots adjoint is unavailable, so L_BFGS_B drops it and
            # finite-differences the noisy circuit (collapses — the NISQ control).
            diff_method="adjoint" if (spec.optimizer == "L_BFGS_B" and spec.shots is None) else None,
            shots=spec.shots, device_seed=spec.seed,
        )
        opt = run_optimization(
            circuit, init_params, spec.optimizer, spec.max_iter,
            seed=spec.seed, shots=spec.shots,
        )

        # Shot-noise protocol: the optimizer sees noisy energies, but we SCORE the
        # final parameters exactly (shots=None) so the recorded error reflects
        # optimization quality, not residual measurement noise on the final eval.
        if spec.shots is not None and opt.final_params is not None:
            exact_circuit = build_qnode(
                spec.n_sites, H, spec.method, spec.ansatz, spec.reps, spec.device_name,
                model=spec.model, shots=None,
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
            "sweep_param": spec.sweep_param,
            "sweep_value": spec.sweep_value,
            "shots": spec.shots,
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
        try:
            n_params = count_params(spec.ansatz, spec.n_sites, spec.reps, model=spec.model)
        except Exception:
            n_params = -1  # the failure being reported happened in/before param counting
        return {
            "run_key": spec.run_key,
            "model": spec.model,
            "sweep_param": spec.sweep_param,
            "sweep_value": spec.sweep_value,
            "shots": spec.shots,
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


def _resolve_reps(vqe: dict, ansatz: str, n_sites: int) -> int:
    """reps = ceil(factor * n_sites) if the ansatz is listed in the optional
    ``vqe.reps_scaling`` block, else the fixed ``vqe.reps``. Fixed shallow
    depth cannot represent long chains (and HVA's parameter count does not
    grow with n at all), hence size scaling for large campaigns.
    """
    scaling: dict = vqe.get("reps_scaling") or {}
    if ansatz in scaling:
        return max(1, math.ceil(float(scaling[ansatz]) * n_sites))
    return int(vqe["reps"])

def build_job_list(config: dict) -> list[RunSpec]:
    vqe = config["vqe"]
    ham_params_map: dict = config.get("hamiltonian_params", {})
    sweeps_map: dict = config.get("sweeps", {})
    device_name: str = config.get("device", "default.qubit")
    # Fixed shots (scalar `shots:`) by default; an optional `shots_sweep:` list
    # turns shots into a swept dimension (one run set per shot count), tagged in
    # the run_key and grouped in the summary — analogous to the Hamiltonian sweeps.
    shots = config.get("shots")
    shots_sweep = config.get("shots_sweep")
    shots_values = shots_sweep if shots_sweep else [shots]

    # A misplaced or typo'd reps_scaling would otherwise be silently ignored
    # (the ansatz would run at the fixed `reps`) — fail loudly before any jobs.
    if "reps_scaling" in config and "reps_scaling" not in vqe:
        raise ValueError("reps_scaling must be nested under vqe:, not top-level")
    scaling: dict = vqe.get("reps_scaling") or {}
    unknown = sorted(set(scaling) - set(SUPPORTED_ANSATZE))
    if unknown:
        raise ValueError(
            f"vqe.reps_scaling has unknown ansatz key(s) {unknown}; "
            f"choose from {SUPPORTED_ANSATZE}"
        )
    bad_factors = {
        k: v for k, v in scaling.items()
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0
    }
    if bad_factors:
        raise ValueError(
            f"vqe.reps_scaling factors must be positive numbers "
            f"(reps = ceil(factor * n_sites)); got {bad_factors}"
        )

    def variants(model: str) -> list[tuple[str, float | None, dict]]:
        """[(sweep_param, sweep_value, full_params), ...]; one entry if not swept.

        The not-swept sentinel is ("", None) — None, not NaN, because these
        tuples are exact_cache keys and NaN != NaN would break the lookup.
        """
        base = ham_params_map.get(model, {})
        sweep = sweeps_map.get(model)
        if not sweep:
            return [("", None, base)]
        return [
            (sweep["param"], float(v), {**base, sweep["param"]: float(v)})
            for v in sweep["values"]
        ]

    print("Computing exact ground state energies...")
    exact_cache: dict[tuple, float] = {}
    for model in config["models"]:
        for sweep_param, sweep_value, params in variants(model):
            for n in config["chain_sizes"]:
                term_list = HAMILTONIAN_BUILDERS[model](n, **params)
                e = exact_ground_state_energy(term_list, n)
                exact_cache[(model, n, sweep_param, sweep_value)] = e
                tag = f" {sweep_param}={sweep_value:g}" if sweep_param else ""
                print(f"  {model:22s}{tag} | {n:2d}q | E_exact = {e:.6f}")

    specs: list[RunSpec] = []
    for model in config["models"]:
        for sweep_param, sweep_value, params in variants(model):
            for n in config["chain_sizes"]:
                for ansatz in config["ansatze"]:
                    for optimizer in config["optimizers"]:
                        for method in config["methods"]:
                            for seed in vqe["seeds"]:
                                for shots_val in shots_values:
                                    specs.append(RunSpec(
                                        model=model,
                                        n_sites=n,
                                        ansatz=ansatz,
                                        method=method,
                                        optimizer=optimizer,
                                        seed=seed,
                                        reps=_resolve_reps(vqe, ansatz, n),
                                        max_iter=vqe["max_iter"],
                                        exact_energy=exact_cache[
                                            (model, n, sweep_param, sweep_value)
                                        ],
                                        ham_params=params,
                                        sweep_param=sweep_param,
                                        sweep_value=sweep_value,
                                        device_name=device_name,
                                        shots=shots_val,
                                        shots_swept=bool(shots_sweep),
                                    ))
    return specs


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

_RAW_COLUMNS = [
    "run_key", "model", "sweep_param", "sweep_value", "shots", "n_sites", "ansatz",
    "method", "optimizer", "seed", "reps", "max_iter", "n_params",
    "final_energy", "exact_energy", "abs_error", "rel_error_pct", "n_steps",
    "wall_time_s", "success", "error_msg", "pennylane_version",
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
    # Pin the column set with `columns=_RAW_COLUMNS` so a row dict missing a key
    # (e.g. a hard worker-process death building a partial fallback row) writes an
    # explicit NaN in that column rather than shifting every later column left in
    # the appended header-less line — which previously slid `error_msg` into the
    # `success` slot and silently mislabelled the crashed run as a success.
    flat = {k: row.get(k) for k in _RAW_COLUMNS}
    with lock:
        write_header = not raw_path.exists()
        pd.DataFrame([flat], columns=_RAW_COLUMNS).to_csv(
            raw_path, mode="a", header=write_header, index=False
        )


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
    for col in ("sweep_param", "sweep_value", "shots"):
        if col not in df_raw.columns:  # raw CSVs from before sweep/shots support
            df_raw[col] = np.nan
    df_raw = df_raw[df_raw["success"].astype(bool)]
    if df_raw.empty:
        return pd.DataFrame()

    group_cols = ["model", "sweep_param", "sweep_value", "shots",
                  "n_sites", "ansatz", "method", "optimizer"]
    records = []

    # dropna=False is load-bearing: non-swept rows have NaN sweep columns and
    # pandas silently drops NaN group keys by default.
    for key, grp in df_raw.groupby(group_cols, sort=True, dropna=False):
        grp = grp.sort_values("seed")
        rel_errs = grp["rel_error_pct"].tolist()
        abs_errs = grp["abs_error"].tolist()
        final_es = grp["final_energy"].tolist()
        times = grp["wall_time_s"].tolist()

        n = len(rel_errs)
        records.append({
            **dict(zip(group_cols, key)),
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

        status = "OK" if row["success"] else "FAIL"
        tag = "+" if row["method"] != "Standard" else " "
        model_label = (
            f"{row['model']}({row['sweep_param']}={row['sweep_value']:g})"
            if row.get("sweep_param") else row["model"]
        )
        ts = datetime.now().strftime("%H:%M:%S")
        print(
            f"  [{ts} | elapsed {elapsed/60:6.1f}m] "
            f"[{completed_count:4d}/{total}] {tag} {row['method']:18s} | "
            f"{model_label:18s} {row['optimizer']:8s} {row['n_sites']:2d}q | "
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
                    try:
                        n_params = count_params(
                            spec.ansatz, spec.n_sites, spec.reps, model=spec.model
                        )
                    except Exception:
                        n_params = -1
                    row = {
                        "run_key": spec.run_key,
                        "model": spec.model,
                        "sweep_param": spec.sweep_param,
                        "sweep_value": spec.sweep_value,
                        "shots": spec.shots,
                        "n_sites": spec.n_sites,
                        "ansatz": spec.ansatz, "method": spec.method,
                        "optimizer": spec.optimizer, "seed": spec.seed,
                        "reps": spec.reps, "max_iter": spec.max_iter,
                        "n_params": n_params,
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
