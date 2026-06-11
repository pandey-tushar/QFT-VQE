"""End-to-end smoke test of the experiment runner (sequential mode, tiny grid)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qft_vqe.runner import build_job_list, run_experiment


def _tiny_config() -> dict:
    return {
        "experiment": {"name": "smoke"},
        "device": "default.qubit",
        "vqe": {"reps": 1, "max_iter": 25, "eval_budget": 60, "seeds": [0, 1]},
        "models": ["TightBinding"],
        "chain_sizes": [4],
        "ansatze": ["RealAmplitudes"],
        "optimizers": ["COBYLA"],
        "methods": ["Standard", "QFT-Only-Before"],
        "hamiltonian_params": {"TightBinding": {"t": 1.0}},
    }


@pytest.mark.slow
def test_end_to_end_and_resume(tmp_path: Path) -> None:
    config = _tiny_config()
    results_dir = tmp_path / "results"

    df = run_experiment(config, results_dir, n_workers=1)
    raw = pd.read_csv(results_dir / "smoke_raw.csv")
    assert len(raw) == 4  # 2 methods x 2 seeds
    assert raw["success"].all()
    assert (raw["rel_error_pct"] < 100.0).all()
    assert len(df) == 2  # summary: one row per (model, n, ansatz, method, optimizer)

    # Phase 2 accounting columns: budget respected, best <= final
    assert (raw["n_circuit_evals"] > 0).all()
    assert (raw["n_circuit_evals"] <= 60 + 2).all()
    assert (raw["best_energy"] <= raw["final_energy"] + 1e-12).all()
    assert (raw["abs_error_best"] <= raw["abs_error"] + 1e-12).all()

    # Phase 4 physics metrics: fidelity in [0,1], gap-normalized error, resources
    assert ((raw["fidelity"] >= 0) & (raw["fidelity"] <= 1 + 1e-12)).all()
    np.testing.assert_allclose(raw["infidelity"], 1.0 - raw["fidelity"], atol=1e-12)
    assert (raw["gap"] > 0).all()
    np.testing.assert_allclose(
        raw["gap_normalized_error"], raw["abs_error_best"] / raw["gap"], rtol=1e-10
    )
    np.testing.assert_allclose(
        raw["abs_error_per_site"], raw["abs_error_best"] / raw["n_sites"], rtol=1e-10
    )
    assert (raw["circuit_depth"] > 0).all()
    assert (raw["n_2q_gates"] > 0).all()
    # QFT-Only-Before carries O(n^2) extra gates vs Standard
    by_method = raw.groupby("method")["n_2q_gates"].first()
    assert by_method["QFT-Only-Before"] > by_method["Standard"]

    convergence_files = list((results_dir / "convergence").glob("*seed*.json"))
    assert len(convergence_files) == 4
    payload = json.loads(convergence_files[0].read_text())
    energies, evals = payload["energies"], payload["eval_indices"]
    assert len(energies) > 1 and all(isinstance(x, float) for x in energies)
    assert len(evals) == len(energies)
    assert all(evals[i] <= evals[i + 1] for i in range(len(evals) - 1))

    # Resume: a second invocation must skip everything (raw row count unchanged)
    run_experiment(config, results_dir, n_workers=1)
    raw_again = pd.read_csv(results_dir / "smoke_raw.csv")
    assert len(raw_again) == 4


def test_build_job_list_grid_size() -> None:
    config = _tiny_config()
    specs = build_job_list(config)
    assert len(specs) == 4
    keys = {s.run_key for s in specs}
    assert len(keys) == 4  # run keys unique
