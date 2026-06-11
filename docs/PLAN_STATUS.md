# QFT-VQE Research-Readiness — Plan Status

Working branch: **`valentine`** (all changes land here as uncommitted edits;
Valentine reviews and commits). Full plan:
`~/.claude/plans/do-a-full-review-virtual-dream.md`. Change audit trail:
[CHANGELOG.md](../CHANGELOG.md).

## Review findings (the "F" numbers referenced everywhere)

| ID | Finding | Status |
|----|---------|--------|
| F1 | `fractional_qft(inverse=True)` was not the adjoint (forward gate order, negated angles); FracQFT-Sandwich/Only-After data mislabeled | **Fixed + regression test** (Phase 1) |
| F2 | `QFT\|0..0> = \|+>^n` exactly ⇒ QFT-Only-Before ≡ Hadamard layer; "53% win rate" measures initialization | **Test pins identity**; controls in Phase 3; docs in Phase 6 |
| F3 | Qubit QFT conflated with fermionic Fourier transform (free fermions are diagonalized by FFFT/DST, not qubit QFT) | Phase 3 (BasisRotation methods) |
| F4 | SPSA without Spall gains + shared seed; L-BFGS-B on finite differences; unequal optimizer budgets | Phase 2 |
| F5 | No CIs / paired tests / multiple-comparison correction | Phase 4 |
| F6 | No fidelity, per-site or gap-normalized error, gate counts | Phase 4 |
| F7 | Missing controls (Hadamard, random entangler) and baselines (HVA, fermionic FT) | Phase 3 |
| F8 | Zero tests | **Done** (Phase 1: 163 tests) |
| F9 | run_key collisions, no exact-energy cache, no sparse ED, thin metadata, unpinned deps | Phase 5 |
| F10 | No PBC, TFIM only at h=3, name hardcodes h | Phase 3 |

## Phase status

| Phase | Scope | Status |
|-------|-------|--------|
| 1 | Correctness fixes + physics validation suite | **DONE** — 163/163 tests pass; F1 red→green verified |
| 2 | Optimizer & measurement rigor (Spall SPSA, analytic gradients, eval budgets) | **DONE** — 178 tests; FD→adjoint benchmark: 70%→5.8% rel err at equal budget |
| 3 | Methods/controls/baselines/models (registry, Hadamard + random-entangler controls, HVA, fermionic FT, TrueFracQFT, trainable-α, PBC, TFIM h-sweep) | **DONE** — 22 methods, 4 ansätze; legacy sequences frozen by regression; in-house Givens network (qml.BasisRotation found unreliable, documented in CHANGELOG) |
| 4 | Metrics & statistics (fidelity, gate counts, paired Wilcoxon, bootstrap/Wilson CIs) | **DONE** — legacy-data verdict: QFT-Only-Before p=0.13 (coin flip), Sandwich/After significantly worse |
| 5 | Palmetto hardening (run_key v2, exact cache, sparse ED 14–16q, metadata, env pinning, simple SLURM polish) | **DONE** — lint+mypy clean; quick_test end-to-end verified incl. resume + cache hits |
| 6 | Documentation (README reframing, REFERENCE citations, project CLAUDE.md) | **DONE** — README/REFERENCE rewritten with corrected claims + stats; project CLAUDE.md added |

## User decisions (locked)

1. FracQFT bug → **fix + rerun affected**; old Sandwich/Only-After tables deprecated.
2. Science scope → **everything** (controls + HVA + FFT + TrueFracQFT + trainable-α + PBC + h-sweep).
3. Git policy → **track summary CSVs only**; user runs `git rm --cached` themselves.
4. Size ceiling → **14–16 qubits** (sparse ED + lightning.qubit adjoint).
5. SLURM scripts stay **simple** (mzm-visibility pattern; no arrays/sharding).
6. NO git add/commit/push by Claude; `Oussama Benchmarking/` untouched.

## Resume pointer (cold-session start here)

- **All six code phases are DONE** (2026-06-10). What remains is the Palmetto
  campaign + user actions:
  1. Valentine: review the working-tree diff on `valentine`, commit.
  2. Valentine: run the git untrack commands (README "Git policy" section).
  3. Palmetto: `module load anaconda3 && conda env create -f environment.yml`,
     then `sbatch run_tests.sh` (suite must be green on the cluster).
  4. Pilot: `EXP_NAME=controls_v1 CONFIG_NAME=configs/controls_pilot.yaml sbatch run.sh`
     → verify `Hadamard-Before` ties `QFT-Only-Before` per seed (F2 in-data check)
     → `python analyze_results.py --raw results/controls_v1_raw.csv`.
  5. Full sweep `EXP_NAME=full_v2 sbatch run.sh`; 14–16q via
     `EXP_NAME=scaling16 DEVICE=lightning.qubit CHAIN_SIZES="14 16" sbatch run.sh`.
  6. TFIM h-sweep + PBC configs; then update README/REFERENCE result tables
     with the post-fix, CI-annotated numbers.
- Local env: `.venv/` (Python 3.14, PennyLane 0.45.0 + lightning).
  `make check` = ruff + mypy + fast tests. Full suite: `pytest tests/ -v`.
- Existing results in `results/` are PRE-FIX legacy: FracQFT-Sandwich/After
  rows mislabeled (F1); `code_version` column distinguishes runs after commit.
