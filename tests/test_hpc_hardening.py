"""Palmetto-hardening: run_key v2 collision fix, sparse ED, exact-state cache,
reproducibility metadata (findings F9, Decision 4)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qft_vqe.hamiltonians import (
    HAMILTONIAN_BUILDERS,
    exact_ground_state,
)
from qft_vqe.runner import RunSpec, collect_metadata


def _spec(**overrides) -> RunSpec:
    base = dict(
        model="TightBinding", n_sites=4, ansatz="RealAmplitudes",
        method="Standard", optimizer="COBYLA", seed=0, reps=1, max_iter=100,
        exact_energy=-2.0, ham_params={"t": 1.0}, device_name="default.qubit",
    )
    base.update(overrides)
    return RunSpec(**base)


# ---------------------------------------------------------------------------
# run_key v2: specs differing in reps / budget / ham_params must NOT collide
# ---------------------------------------------------------------------------

def test_run_key_distinguishes_reps() -> None:
    assert _spec(reps=1).run_key != _spec(reps=2).run_key


def test_run_key_distinguishes_eval_budget() -> None:
    assert _spec(eval_budget=500).run_key != _spec(eval_budget=1000).run_key
    assert _spec(eval_budget=None).run_key != _spec(eval_budget=500).run_key


def test_run_key_distinguishes_ham_params() -> None:
    a = _spec(model="TransverseIsing", ham_params={"J": 1.0, "h": 1.0})
    b = _spec(model="TransverseIsing", ham_params={"J": 1.0, "h": 3.0})
    assert a.run_key != b.run_key


def test_run_key_distinguishes_boundary() -> None:
    a = _spec(ham_params={"t": 1.0})
    b = _spec(ham_params={"t": 1.0, "boundary": "pbc"})
    assert a.run_key != b.run_key


def test_run_key_stable_under_param_ordering() -> None:
    a = _spec(model="XXZModel", ham_params={"Jxy": 1.0, "Jz": 0.5})
    b = _spec(model="XXZModel", ham_params={"Jz": 0.5, "Jxy": 1.0})
    assert a.run_key == b.run_key


def test_run_key_contains_identifying_fields() -> None:
    key = _spec(seed=3).run_key
    for fragment in ["TightBinding", "4q", "RealAmplitudes", "COBYLA",
                     "Standard", "seed3"]:
        assert fragment in key


# ---------------------------------------------------------------------------
# Sparse exact diagonalization (14-16q path)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model", ["TightBinding", "HeisenbergXXX", "TransverseIsing"])
@pytest.mark.parametrize("n", [6, 8])
def test_sparse_matches_dense(model: str, n: int) -> None:
    term_list = HAMILTONIAN_BUILDERS[model](n)
    dense = exact_ground_state(term_list, n)
    sparse = exact_ground_state(term_list, n, sparse_threshold=2)  # force sparse
    np.testing.assert_allclose(sparse.energy, dense.energy, atol=1e-9)
    np.testing.assert_allclose(sparse.gap, dense.gap, atol=1e-7)
    # eigenvectors agree up to global phase
    overlap = abs(np.vdot(sparse.vector, dense.vector))
    np.testing.assert_allclose(overlap, 1.0, atol=1e-8)


@pytest.mark.slow
def test_sparse_handles_12q() -> None:
    term_list = HAMILTONIAN_BUILDERS["TightBinding"](12)
    dense = exact_ground_state(term_list, 12)
    sparse = exact_ground_state(term_list, 12, sparse_threshold=2)
    np.testing.assert_allclose(sparse.energy, dense.energy, atol=1e-8)


# ---------------------------------------------------------------------------
# Exact-state disk cache
# ---------------------------------------------------------------------------

def test_exact_cache_roundtrip(tmp_path: Path, monkeypatch) -> None:
    """Second build_job_list call must hit the disk cache (no diagonalization)."""
    from qft_vqe import runner as runner_mod

    config = {
        "experiment": {"name": "cache_test"},
        "vqe": {"reps": 1, "max_iter": 10, "seeds": [0]},
        "models": ["TightBinding"],
        "chain_sizes": [4],
        "ansatze": ["RealAmplitudes"],
        "optimizers": ["COBYLA"],
        "methods": ["Standard"],
        "hamiltonian_params": {"TightBinding": {"t": 1.0}},
    }

    calls = {"n": 0}
    real = runner_mod.exact_ground_state

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "exact_ground_state", counting)

    specs1 = runner_mod.build_job_list(config, results_dir=tmp_path)
    assert calls["n"] == 1
    specs2 = runner_mod.build_job_list(config, results_dir=tmp_path)
    assert calls["n"] == 1  # cache hit — no second diagonalization
    np.testing.assert_allclose(specs1[0].exact_energy, specs2[0].exact_energy)
    np.testing.assert_allclose(specs1[0].gap, specs2[0].gap)
    np.testing.assert_allclose(specs1[0].exact_state, specs2[0].exact_state)
    assert (tmp_path / "exact_cache.json").exists()


def test_exact_cache_distinguishes_params(tmp_path: Path) -> None:
    from qft_vqe.runner import build_job_list

    base = {
        "experiment": {"name": "cache_test"},
        "vqe": {"reps": 1, "max_iter": 10, "seeds": [0]},
        "models": ["TransverseIsing"],
        "chain_sizes": [4],
        "ansatze": ["RealAmplitudes"],
        "optimizers": ["COBYLA"],
        "methods": ["Standard"],
    }
    s1 = build_job_list({**base, "hamiltonian_params": {"TransverseIsing": {"h": 1.0}}},
                        results_dir=tmp_path)
    s2 = build_job_list({**base, "hamiltonian_params": {"TransverseIsing": {"h": 3.0}}},
                        results_dir=tmp_path)
    assert abs(s1[0].exact_energy - s2[0].exact_energy) > 0.1


# ---------------------------------------------------------------------------
# Reproducibility metadata
# ---------------------------------------------------------------------------

def test_collect_metadata_keys() -> None:
    meta = collect_metadata()
    for key in ["code_version", "pennylane_version", "numpy_version",
                "scipy_version", "python_version", "hostname", "platform"]:
        assert key in meta, f"missing metadata key {key}"
        assert meta[key]  # non-empty
