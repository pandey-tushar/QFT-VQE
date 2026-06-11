from __future__ import annotations

import functools
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml

from .ansatze import get_ansatz
from .circuits import (
    DEFAULT_ENTANGLER_SEED,
    METHOD_REGISTRY,
    build_grad_fn,
    build_qnode,
    build_state_qnode,
)
from .hamiltonians import (
    HAMILTONIAN_BUILDERS,
    build_pl_hamiltonian,
    exact_ground_state,
)
from .optimizers import run_optimization

# Aggregate the summary CSV at most this often (seconds). Time-based instead
# of count-based: aggregation re-reads the whole raw CSV, so doing it every
# few completions was O(N^2) over a long campaign. Override via the config key
# experiment.checkpoint_every_s.
DEFAULT_CHECKPOINT_EVERY_S = 60.0


def _ham_hash(ham_params: dict) -> str:
    """Order-independent 8-hex-char fingerprint of the Hamiltonian parameters."""
    blob = json.dumps(sorted((str(k), v) for k, v in ham_params.items()))
    return hashlib.sha1(blob.encode()).hexdigest()[:8]


@functools.lru_cache(maxsize=1)
def _code_version() -> str:
    """git short hash (+ '-dirty' when the working tree has changes)."""
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
        if not rev:
            return "unknown"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
        return f"{rev}-dirty" if dirty else rev
    except Exception:
        return "unknown"


def collect_metadata() -> dict:
    """Reproducibility metadata recorded with every experiment (finding F9)."""
    import scipy

    return {
        "code_version": _code_version(),
        "pennylane_version": qml.version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pd.__version__,
        "python_version": sys.version.split()[0],
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "timestamp": datetime.now().isoformat(),
    }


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
    # Optional cost-fairness knob: caps objective evaluations across optimizers
    # (see qft_vqe.optimizers). None -> legacy per-optimizer iteration caps.
    eval_budget: int | None = None
    # Per-optimizer hyperparameter overrides (config key: optimizer_params).
    opt_params: dict = field(default_factory=dict)
    # Seed of the fixed random-entangler control layer (config: controls.entangler_seed).
    entangler_seed: int = DEFAULT_ENTANGLER_SEED
    # Exact spectral gap and ground-state vector (computed once per (model, n)
    # in build_job_list; the vector enables free ground-state fidelity).
    gap: float = float("nan")
    exact_state: np.ndarray | None = None

    def __post_init__(self):
        # run_key v2 (F9): includes reps, eval budget, and a Hamiltonian-params
        # hash so resume cannot silently skip runs that differ only in those
        # (the v1 key collided across reps/max_iter/h/boundary). "bL" = legacy
        # iteration caps (no eval budget). Resuming a pre-v2 raw CSV is
        # unsupported by design — use a fresh experiment name after upgrades.
        budget_tag = f"b{self.eval_budget}" if self.eval_budget is not None else "bL"
        self.run_key = (
            f"{self.model}__{self.n_sites}q__{self.ansatz}"
            f"__{self.optimizer}__{self.method}"
            f"__r{self.reps}__{budget_tag}__h{_ham_hash(self.ham_params)}"
            f"__seed{self.seed}"
        )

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

def _circuit_resources(spec: RunSpec, init_params: np.ndarray) -> tuple[int, int]:
    """(depth, two-qubit gate count) after decomposing to <=2-wire gates.

    Cost-fairness metric (F6): QFT layers add O(n^2) controlled phases that
    iteration counts hide; default.qubit executes qml.QFT natively so plain
    qml.specs would count it as ONE n-wire gate. Dense ``QubitUnitary``
    methods (TrueFracQFT-*) are kept whole — they are <=12-qubit diagnostics,
    no compiled hardware cost is claimed for them.
    """
    from .circuits import build_state_prep

    tape = qml.tape.make_qscript(build_state_prep)(
        init_params, spec.n_sites, spec.reps, spec.ansatz, spec.method,
        model=spec.model, ham_params=spec.ham_params,
        entangler_seed=spec.entangler_seed,
    )
    # Explicit <=2-wire gate set: composite ops (qml.QFT, BasisState, ...) get
    # decomposed; QubitUnitary stays whole at any width (see docstring).
    gate_set = {
        qml.RX, qml.RY, qml.RZ, qml.PhaseShift, qml.Hadamard,
        qml.PauliX, qml.PauliY, qml.PauliZ, qml.S, qml.T,
        qml.CNOT, qml.CZ, qml.SWAP, qml.ControlledPhaseShift,
        qml.SingleExcitation, qml.IsingXX, qml.IsingYY, qml.IsingZZ,
        qml.QubitUnitary,
    }
    decomposed_tapes, _ = qml.transforms.decompose(tape, gate_set=gate_set)
    resources = decomposed_tapes[0].specs["resources"]
    return int(resources.depth), int(resources.gate_sizes.get(2, 0))


def _total_params(spec: RunSpec) -> int:
    """Ansatz parameters + trainable method parameters (e.g. trainable alpha)."""
    ansatz = get_ansatz(
        spec.ansatz, spec.n_sites, spec.reps,
        model=spec.model, ham_params=spec.ham_params,
    )
    return ansatz.n_params + METHOD_REGISTRY[spec.method].extra_params


def execute_single_run(spec: RunSpec) -> dict:
    try:
        term_list = HAMILTONIAN_BUILDERS[spec.model](spec.n_sites, **spec.ham_params)
        H = build_pl_hamiltonian(spec.n_sites, term_list)

        ansatz = get_ansatz(
            spec.ansatz, spec.n_sites, spec.reps,
            model=spec.model, ham_params=spec.ham_params,
        )
        extra = METHOD_REGISTRY[spec.method].extra_params
        n_params = ansatz.n_params + extra
        # Seed controls only initial parameters; ansatz angles use the spec's
        # init scale (pi for hardware-efficient, 0.01*pi for HVA warm starts),
        # trainable method params (alpha) start at 0.5.
        rng = np.random.default_rng(spec.seed)
        init_params = rng.uniform(-ansatz.init_scale, ansatz.init_scale, ansatz.n_params)
        if extra:
            init_params = np.concatenate([init_params, np.full(extra, 0.5)])

        circuit = build_qnode(
            spec.n_sites, H, spec.method, spec.ansatz, spec.reps, spec.device_name,
            model=spec.model, ham_params=spec.ham_params,
            entangler_seed=spec.entangler_seed,
        )
        # Analytic adjoint gradient only where a gradient-based optimizer uses it.
        grad_fn = build_grad_fn(circuit) if spec.optimizer == "L_BFGS_B" else None
        opt = run_optimization(
            circuit,
            init_params,
            spec.optimizer,
            spec.max_iter,
            grad_fn=grad_fn,
            eval_budget=spec.eval_budget,
            seed=spec.seed,
            opt_params=spec.opt_params,
        )

        abs_err = abs(opt.final_energy - spec.exact_energy)
        rel_err = (
            abs_err / abs(spec.exact_energy) * 100.0
            if abs(spec.exact_energy) > 1e-10
            else abs_err
        )
        abs_err_best = abs(opt.best_energy - spec.exact_energy)

        # Ground-state fidelity |<psi_exact|psi(best)>|^2 — free in statevector
        # simulation; far more informative than energy error alone (F6).
        fidelity = float("nan")
        if spec.exact_state is not None:
            state_qnode = build_state_qnode(
                spec.n_sites, spec.method, spec.ansatz, spec.reps,
                spec.device_name, model=spec.model, ham_params=spec.ham_params,
                entangler_seed=spec.entangler_seed,
            )
            best = opt.best_params if opt.best_params is not None else init_params
            psi = np.asarray(state_qnode(best))
            fidelity = float(np.abs(np.vdot(spec.exact_state, psi)) ** 2)

        circuit_depth, n_2q_gates = _circuit_resources(spec, init_params)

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
            "final_energy": opt.final_energy,
            "exact_energy": spec.exact_energy,
            "abs_error": abs_err,
            "rel_error_pct": rel_err,
            "best_energy": opt.best_energy,
            "abs_error_best": abs_err_best,
            "fidelity": fidelity,
            "infidelity": 1.0 - fidelity,
            "gap": spec.gap,
            "gap_normalized_error": (
                abs_err_best / spec.gap if spec.gap > 0 else float("nan")
            ),
            "abs_error_per_site": abs_err_best / spec.n_sites,
            "circuit_depth": circuit_depth,
            "n_2q_gates": n_2q_gates,
            "n_circuit_evals": opt.n_circuit_evals,
            "n_grad_evals": opt.n_grad_evals,
            "final_alpha": (
                float(opt.best_params[-1])
                if extra and opt.best_params is not None
                else float("nan")
            ),
            "n_steps": opt.n_steps,
            "wall_time_s": opt.wall_time_s,
            "success": True,
            "error_msg": "",
            "pennylane_version": qml.version(),
            "device_name": spec.device_name,
            "code_version": _code_version(),
            "convergence": opt.convergence,
            "eval_indices": opt.eval_indices,
        }

    except Exception as exc:
        return _failure_row(spec, exc)


def _safe_total_params(spec: RunSpec) -> int:
    """_total_params, but never raises (used inside the failure-row path)."""
    try:
        return _total_params(spec)
    except Exception:
        return -1


def _failure_row(spec: RunSpec, exc: Exception) -> dict:
    """Row schema for a failed run (NaN metrics, error message preserved)."""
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
        "n_params": _safe_total_params(spec),
        "final_energy": float("nan"),
        "exact_energy": spec.exact_energy,
        "abs_error": float("nan"),
        "rel_error_pct": float("nan"),
        "best_energy": float("nan"),
        "abs_error_best": float("nan"),
        "fidelity": float("nan"),
        "infidelity": float("nan"),
        "gap": spec.gap,
        "gap_normalized_error": float("nan"),
        "abs_error_per_site": float("nan"),
        "circuit_depth": 0,
        "n_2q_gates": 0,
        "n_circuit_evals": 0,
        "n_grad_evals": 0,
        "final_alpha": float("nan"),
        "n_steps": 0,
        "wall_time_s": 0.0,
        "success": False,
        "error_msg": str(exc),
        "pennylane_version": qml.version(),
        "device_name": spec.device_name,
        "code_version": _code_version(),
        "convergence": [],
    }


# ---------------------------------------------------------------------------
# Job list builder
# ---------------------------------------------------------------------------

def _atomic_write_json(path: Path, data: dict) -> None:
    """Write-then-rename so concurrent writers can never corrupt the file."""
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def _load_or_compute_ground_state(
    model: str, n: int, params: dict, results_dir: Path | None
):
    """Disk-cached exact ground state, keyed by (model, n, ham-params hash).

    Energies/gaps live in results/exact_cache.json; eigenvectors in
    results/exact_states/<key>.npy (~1 MB at 16 qubits). Cache misses fall
    back to (sparse-aware) diagonalization and write back atomically.
    """
    from .hamiltonians import GroundStateResult

    key = f"{model}__{n}q__h{_ham_hash(params)}"

    if results_dir is not None:
        cache_path = results_dir / "exact_cache.json"
        state_path = results_dir / "exact_states" / f"{key}.npy"
        if cache_path.exists() and state_path.exists():
            try:
                entry = json.loads(cache_path.read_text()).get(key)
                if entry is not None:
                    return GroundStateResult(
                        energy=float(entry["energy"]),
                        gap=float(entry["gap"]),
                        vector=np.load(state_path),
                        degeneracy=int(entry.get("degeneracy", 1)),
                    ), True
            except Exception:
                pass  # unreadable cache -> recompute (graceful fallback)

    term_list = HAMILTONIAN_BUILDERS[model](n, **params)
    gs = exact_ground_state(term_list, n)

    if results_dir is not None:
        cache_path = results_dir / "exact_cache.json"
        state_path = results_dir / "exact_states" / f"{key}.npy"
        cache: dict = {}
        if cache_path.exists():
            try:
                cache = json.loads(cache_path.read_text())
            except Exception:
                cache = {}
        cache[key] = {
            "energy": gs.energy, "gap": gs.gap, "degeneracy": gs.degeneracy,
        }
        state_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(state_path, gs.vector)
        _atomic_write_json(cache_path, cache)
    return gs, False


def build_job_list(config: dict, results_dir: Path | None = None) -> list[RunSpec]:
    vqe = config["vqe"]
    ham_params_map: dict = config.get("hamiltonian_params", {})
    device_name: str = config.get("device", "default.qubit")

    from .hamiltonians import GroundStateResult

    print("[exact] Computing exact ground states (disk-cached)...")
    exact_cache: dict[tuple, GroundStateResult] = {}
    for model in config["models"]:
        params = ham_params_map.get(model, {})
        for n in config["chain_sizes"]:
            gs, from_cache = _load_or_compute_ground_state(
                model, n, params, results_dir
            )
            if gs.gap < 1e-9:
                # Fail loudly: energy-error/fidelity metrics are ill-defined
                # against a degenerate ground space (see assert_nondegenerate_gs).
                raise ValueError(
                    f"Degenerate ground state for {model} at n={n} "
                    f"(gap = {gs.gap:.3e}). Adjust chain size or parameters."
                )
            exact_cache[(model, n)] = gs
            tag = "cache" if from_cache else "eigh "
            print(
                f"  [{tag}] {model:22s} | {n:2d}q | E_exact = {gs.energy:.6f} "
                f"| gap = {gs.gap:.4f}"
            )

    eval_budget = vqe.get("eval_budget")  # None -> legacy iteration caps
    optimizer_params: dict = config.get("optimizer_params", {})
    entangler_seed: int = config.get("controls", {}).get(
        "entangler_seed", DEFAULT_ENTANGLER_SEED
    )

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
                                exact_energy=exact_cache[(model, n)].energy,
                                ham_params=ham_params_map.get(model, {}),
                                device_name=device_name,
                                eval_budget=eval_budget,
                                opt_params=optimizer_params.get(optimizer, {}),
                                entangler_seed=entangler_seed,
                                gap=exact_cache[(model, n)].gap,
                                exact_state=exact_cache[(model, n)].vector,
                            ))
    return specs


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

_RAW_COLUMNS = [
    "run_key", "model", "n_sites", "ansatz", "method", "optimizer", "seed",
    "reps", "max_iter", "n_params", "final_energy", "exact_energy",
    "abs_error", "rel_error_pct", "best_energy", "abs_error_best",
    "fidelity", "infidelity", "gap", "gap_normalized_error",
    "abs_error_per_site", "circuit_depth", "n_2q_gates",
    "n_circuit_evals", "n_grad_evals", "final_alpha", "n_steps", "wall_time_s",
    "success", "error_msg", "pennylane_version", "device_name", "code_version",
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
    """Persist the convergence trace; new format includes cumulative eval counts
    so energy-vs-cost curves can be reconstructed (legacy files are plain lists
    and remain readable by the plotting loader)."""
    if row.get("convergence"):
        path = convergence_dir / f"{row['run_key']}.json"
        payload: dict = {"energies": row["convergence"]}
        if row.get("eval_indices"):
            payload["eval_indices"] = row["eval_indices"]
        with open(path, "w") as f:
            json.dump(payload, f)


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
        record = {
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
            # Median/IQR are the headline statistics: VQE error distributions
            # are heavy-tailed, so means are dominated by outlier seeds (F5).
            "median_rel_error": float(np.median(rel_errs)),
            "iqr_rel_error": float(
                np.percentile(rel_errs, 75) - np.percentile(rel_errs, 25)
            ),
            "min_rel_error": float(np.min(rel_errs)),
            "max_rel_error": float(np.max(rel_errs)),
            "mean_abs_error": float(np.mean(abs_errs)),
            "std_abs_error": float(np.std(abs_errs, ddof=1)) if n > 1 else 0.0,
            "mean_wall_time_s": float(np.mean(times)),
            "pennylane_version": grp["pennylane_version"].iloc[0],
            "last_updated": pd.Timestamp.now().isoformat(),
        }
        # Post-upgrade columns — guarded so legacy raw CSVs still aggregate.
        if "fidelity" in grp.columns:
            fids = grp["fidelity"].astype(float)
            record["mean_fidelity"] = float(fids.mean())
            record["median_infidelity"] = float((1.0 - fids).median())
        if "n_circuit_evals" in grp.columns:
            record["mean_n_circuit_evals"] = float(grp["n_circuit_evals"].mean())
        if "circuit_depth" in grp.columns:
            record["circuit_depth"] = int(grp["circuit_depth"].iloc[0])
            record["n_2q_gates"] = int(grp["n_2q_gates"].iloc[0])
        records.append(record)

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
    checkpoint_every_s: float = float(
        config.get("experiment", {}).get(
            "checkpoint_every_s", DEFAULT_CHECKPOINT_EVERY_S
        )
    )

    # Reproducibility metadata blob (one per invocation; F9)
    meta = collect_metadata()
    meta["experiment"] = exp_name
    meta["config"] = config
    meta_tag = meta["slurm_job_id"] or datetime.now().strftime("%Y%m%d_%H%M%S")
    _atomic_write_json(results_dir / f"{exp_name}_meta.{meta_tag}.json", meta)
    print(f"[init] code={meta['code_version']} pennylane={meta['pennylane_version']} "
          f"host={meta['hostname']}")

    # Build jobs and skip already-completed runs
    all_specs = build_job_list(config, results_dir=results_dir)
    completed_keys = load_completed_keys(raw_path)
    pending = [s for s in all_specs if s.run_key not in completed_keys]

    total = len(all_specs)
    n_done_before = len(completed_keys)
    t_start = time.time()
    start_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(
        f"\n[run] Start: {start_iso}\n"
        f"[run] Jobs: {total} total | {n_done_before} already done | {len(pending)} pending\n"
        + "=" * 70
    )

    if not pending:
        print("[done] Nothing to run. Loading existing summary.")
        return aggregate_raw_to_summary(raw_path, summary_path)

    if n_workers == -1:
        n_workers = max(1, (os.cpu_count() or 2) - 1)

    write_lock = threading.Lock()
    completed_count = n_done_before
    last_checkpoint = time.time()

    def process_result(row: dict) -> None:
        nonlocal completed_count, last_checkpoint
        _append_raw_row(row, raw_path, write_lock)
        _save_convergence(row, convergence_dir)
        completed_count += 1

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

        if time.time() - last_checkpoint >= checkpoint_every_s:
            aggregate_raw_to_summary(raw_path, summary_path)
            last_checkpoint = time.time()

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
                    row = _failure_row(futures[future], exc)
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
