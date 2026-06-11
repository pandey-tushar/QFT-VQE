# CLAUDE.md — QFT-VQE Project Standards

Project-specific rules; the global `~/.claude/CLAUDE.md` physics-computing
standards apply on top of these.

## Ground rules

- **Branch:** all work happens on `valentine` as uncommitted edits; Valentine
  reviews and commits. **Never `git add/commit/push`.**
- **`Oussama Benchmarking/` is a collaborator's artifact — never modify it.**
- Every behavior-affecting change gets a dated entry in `CHANGELOG.md`
  (Added/Changed/Fixed/Deprecated, referencing findings F1–F10 where
  relevant) — this is the audit trail Valentine reviews.
- Phase status and the decision log live in `docs/PLAN_STATUS.md`.
- Stack is **PennyLane** (0.45, pinned in `requirements.txt`); do not migrate
  frameworks. Existing CSVs under `results/` are never mutated — new runs use
  new experiment names.

## Layout

| Path | Contents |
|---|---|
| `qft_vqe/hamiltonians.py` | term-list builders (OBC/PBC), dense+sparse exact diagonalization, degeneracy guard |
| `qft_vqe/ansatze.py` | EfficientSU2/RealAmplitudes/HVA via `AnsatzSpec` (`get_ansatz`) |
| `qft_vqe/circuits.py` | `METHOD_REGISTRY` (22 methods), QFT/AQFT/FracQFT layers, `apply_mode_rotation` Givens network, energy/state QNodes |
| `qft_vqe/transforms.py` | DST-I / ring eigenbases, `adjacent_givens_decomposition`, true QFT^α |
| `qft_vqe/optimizers.py` | COBYLA/SPSA(Spall)/L-BFGS-B with eval accounting + `eval_budget` |
| `qft_vqe/runner.py` | job grid, resume by run_key v2, exact-state cache, fidelity/resources, metadata |
| `qft_vqe/analysis.py` | paired Wilcoxon, Wilson CIs, Holm, bootstrap (pure pandas/scipy) |
| `tests/` | 330+ tests — run before claiming anything works |

## Commands

```bash
source .venv/bin/activate            # local (Python 3.14); Palmetto: conda activate qft-vqe
make test-fast                       # pytest -m "not slow"  (~2 min)
make check                           # ruff + mypy + fast tests
python run_experiment.py --config configs/quick_test.yaml   # 320-run smoke (~1 min)
python analyze_results.py --raw results/<exp>_raw.csv
python plot_results.py --results results/<exp>.csv --no-show
```

SLURM (Palmetto 2): `run.sh` (CPU, env-var overridable), `run_gpu.sh` (A100),
`run_tests.sh`. One job per `EXP_NAME`; resume = resubmit the same name.
No job arrays / sharding — deliberate simplicity (user decision).

## Physics conventions (validated in tests — do not change silently)

- TightBinding `−(t/2)Σ(XX+YY)` (JW of `−tΣc†c+h.c.`); Heisenberg `+J` =
  **antiferromagnetic**; TFIM `−JΣZZ−hΣX`, J>0 **ferromagnetic**, critical
  h/J=1; XXZ Δ=Jz/Jxy=0.5 planar. OBC default; `boundary: pbc` adds the
  spin-level wraparound bond.
- **Known identities that shape interpretation:** `QFT|0…0⟩ = |+⟩ⁿ` exactly
  (QFT-Only-Before ≡ Hadamard-Before); "FracQFT" = gate-angle interpolation,
  NOT the matrix power (that is `TrueFracQFT-*`); the qubit QFT ≠ the
  fermionic Fourier transform (that is `FFT-*`). See REFERENCE.md.
- The runner **aborts on degenerate ground states** (gap < 1e-9) — that is a
  feature; pick different sizes/parameters instead of weakening the guard.
- Seeds: `seed` fixes initial ansatz parameters (same seed ⇒ same start
  across methods — the basis for paired statistics); SPSA perturbations use
  `default_rng([42, seed])`; the RandomEntangler control circuit is fixed by
  `controls.entangler_seed` (default 1234).

## Editing policy

- Physics modules (`hamiltonians`, `circuits`, `transforms`, `ansatze`)
  follow TDD: failing test first, watch it fail, then fix. Method gate
  sequences are frozen by statevector regression tests — a deliberate change
  there must update the regression and the CHANGELOG together.
- Comparisons across optimizers must hold `eval_budget` fixed; never compare
  iteration counts.
- New methods: register a `MethodSpec` (never re-introduce an if/elif
  dispatch); new metrics: append-only CSV columns, guarded in
  `aggregate_raw_to_summary` so legacy CSVs still load.
- `qml.BasisRotation` is banned for mode rotations (verified unfaithful for
  some orthogonal inputs — CHANGELOG Phase 3); use `apply_mode_rotation`.

## Results policy

Only summary CSVs are tracked in git (raw CSVs, convergence JSONs, caches,
plots, slurm logs are gitignored). Pre-2026-06 FracQFT-Sandwich/Only-After
results are **deprecated** (F1 bug); do not mix pre- and post-fix data in one
analysis — the `code_version` column distinguishes them.
