# QFT-VQE — Complete Experimental History (archival report)

**Audited repository:** `pandey-tushar/QFT-VQE`, branch `master`
**Commit audited:** `f9fdcc093139a7d36fe68efadf8eb32beed8f78f`
**History span:** 2026-05-11 → 2026-09-14 (87 commits)
**Analysis date:** 2026-09-21

This folder is a complete, self-contained reconstruction of every experiment in the project. It is an
**archival record first and an interpretation second**: superseded runs, partial grids, negative
results and abandoned lines are all preserved rather than filtered out. Missing information is left
visibly missing (`Not available in repository` / `Could not be established`) and is never inferred.

---

## Two documents

- **`QFT_VQE_experiments_methods_results.pdf`** — the 13-page scientific paper: what was designed,
  how it was measured, what came out, and what to run next. Start here.
- **`QFT_VQE_complete_experimental_report.pdf`** — the 65-page archival record: every experiment,
  every artifact, chronology, traceability and completeness audit. Reference material.

## Start here

| If you want… | Read |
|---|---|
| **The science: design, methods, results** | **`QFT_VQE_experiments_methods_results.pdf`** (13 pages) |
| The whole archival record | `QFT_VQE_complete_experimental_report.pdf` (65 pages) |
| Just the findings | Executive summary of the full report, pp. 3–4 |
| What each experiment was | `experiment_inventory.csv` (29 experiments × 45 fields) |
| Where a file came from | `result_traceability.csv` (4,572 artifacts) |
| To re-derive every number | `scripts/` (see below) |

---

## Headline findings

1. **No Fourier wrapper improved VQE accuracy** in any campaign run under matched conditions.
   In the largest 1D campaign (EXP-001, 3,769 runs), paired against the untransformed baseline:
   `QFT-Only-Before` wins 53.0% of 945 pairs, median Δ = −0.0000 pp (95% CI [−0.096, +0.000]),
   Cliff's δ = −0.020; `QFT-Only-After` and `QFT-Sandwich` are **worse** by +1.20 and +1.10 pp.
2. **In 2D the result is stronger and negative.** In EXP-018 (375 runs, Hubbard 2×3) the
   untransformed arm is best at every U/t; three of four transform arms win **0 of 75** matched
   cells (δ = +1.000, maximal, adverse).
3. **Only two distinct θ=0 reference states exist** among the exact QFT/AQFT variants, verified to
   1.3×10⁻¹⁵: every `-Sandwich` starts at |0…0⟩ (identical to baseline), every `-Only-Before` and
   `-Only-After` starts at |+⟩^⊗n. The 2D campaign reproduces this independently.
4. **The largest clean effect in the project involves no transform at all.** Varying only the
   reference state (EXP-020, 300 runs) moves the median error across three decades:
   ρ(rel_init, rel_error) = **+0.764**, p = 1.1×10⁻⁵⁸.
5. **The one big positive result is about an optimizer.** Under 1024 shots QUIVER reaches 2.99%
   median error vs 34.20% (COBYLA) and 102.10% (L-BFGS-B), non-overlapping CIs — but **noiselessly
   the advantage reverses** (wins 7 of 60 pairs, δ = +0.413).

---

## Correction, 2026-10-04

The first version of this report described Oussama's 1D analysis (EXP-013,
`Oussama Benchmarking/1D_RESULTS.md`) as **a re-analysis of committed data that added no new runs.
That was wrong.** It analyses a separate **1,010-run sweep**, now catalogued as **EXP-029**, with a
model (KitaevChain), a transform (AQFT2Frac) and two ansätze (HEA, HVA) found nowhere else in the
repository. Its data (`qft_vqe_results_quiver.csv`) and generating notebook were **never committed**;
everything about it was verified against a local copy (SHA-256 prefix `a1ab67525b0eb4a2`) and every
point estimate reproduces the committed analysis exactly.

What EXP-029 shows — now Chapter 14 of the report:

- It is the **only dataset in the project where a transform arm beats Standard** with a confidence
  interval separated from zero: `AQFT2Frac-Only-Before` wins 61% of 242 matched pairs, Wilcoxon
  p = 0.045, Cliff's δ = −0.125 (**negligible** overall).
- The gain is **model-specific** (TFIM, KitaevChain; Heisenberg, XXZ and XY lose) and **not
  QUIVER-specific** (stronger under COBYLA).
- **On TFIM it is mostly the starting state.** The transform maps |0…0⟩ to exactly |+…+⟩. The HVA
  ansatz opens with its own Hadamard layer, which cancels the transform — and HVA is the only
  ansatz whose verdict flips with the field (wins 11.5× at h = 0.5, loses 277× at h = 3).
  On KitaevChain part of the gain is unexplained.
- **It is not free:** the winning arm uses a median 31 two-qubit gates against Standard's 14.
  EXP-029 is the only dataset in the project that records circuit cost.
- Effectively single-seed (974 of 1,010 runs share one seed): trust the directions, not the
  multipliers.

The headline conclusions are qualified, not reversed. To reproduce: `python3 scripts/exp029.py
path/to/qft_vqe_results_quiver.csv`. **Committing that CSV is the one step that would make EXP-029
verifiable from the repository.**

## What the audit found that was not previously recorded

- **A forgotten experiment (EXP-028).** `QFT_Helps_VQE_Example_2.ipynb` is an independent 900-job
  reimplementation, uncatalogued anywhere in the project. Its stored log was parsed for the first
  time here: **54 runs and 25 exact ground energies recovered**
  (`data/EXP-028_recovered_*.csv`). Its energies agree with the committed package to 4.8×10⁻⁷.
- **EXP-001 is complete, not incomplete.** The configured grid (`chain_sizes: [4,6,8,10]`,
  720 conditions, 3,600 runs) is 100% present. The additional 169 runs at n=12 come from **no
  committed configuration**, cover one model, and stop mid-condition.
- **The FracQFT defect's exact blast radius**, measured rather than assumed: of 330 rows rerun after
  the fix, exactly 90 changed — all FracQFT. The other 240 reproduce **bit-for-bit** across four
  months, which is also the project's strongest determinism check.
- **2,402 convergence traces were silently overwritten**, because the run key omits `max_iter`,
  `reps` and `shots`. All 1,156 numerical disagreements between duplicated keys are accounted for.
- **Two implemented methods were never run**: `FFFT-Sandwich` and `QFT-HRotated` appear in no 1D
  result file.
- **EXP-019's data was never committed** (the report states it lives on Google Drive). Its numbers
  were recovered from the committed PDF and are flagged as unverifiable.

---

## Deliverables

```
QFT_VQE_experiments_methods_results.pdf    short paper (13 pp): design, methods, results, discussion
QFT_VQE_complete_experimental_report.pdf   full archival record (65 pp, 7 parts, 19 chapters, 4 appendices)
README_REPORT.md                           this file
experiment_inventory.csv / .json           29 experiments × 45 fields
result_traceability.csv                    4,572 artifacts → experiment, config, code, commit, SHA-256
tex/main.tex                               complete LaTeX source
tex/tables/table{A..N}.tex                 14 generated tables
figures/R1..R7.{pdf,png}                   7 generated figures
scripts/                                   every extraction and analysis script (see below)
data/                                      intermediate extractions + recovered EXP-028 data
```

### Scripts

| Script | Purpose |
|---|---|
| `profile_csv.py` | schema, row counts, conditions and statistics for every result CSV |
| `reconcile.py` | grid completeness, duplicate detection, convergence-JSON census |
| `reconcile2.py` | run-key union across campaigns, start-error reconciliation |
| `structural_checks.py` | θ=0 reference identities, Spearman tests, duplicate accounting |
| `stats_1d.py` | 1D bootstrap CIs, Cliff's δ, paired comparisons |
| `stats_2d.py` | 2D paired analysis for EXP-015…EXP-020 |
| `init_check.py` | initialisation-scale paired analysis |
| `crossval.py` | exact-energy cross-validation across implementations |
| `recover_example2.py` | recovers EXP-028 from notebook outputs |
| `exp029.py` | recomputes EXP-029 from the (uncommitted) quiver CSV and writes its report chapter |
| `pdftext.py` | recovers EXP-019 from its committed report PDF |
| `build_inventory.py` | builds `experiment_inventory.csv` / `.json` |
| `build_traceability.py` | builds `result_traceability.csv` |
| `make_tables.py` | generates the 14 tables of the full report |
| `make_short_tables.py` | generates the 4 tables of the short paper |
| `final_audit.py` | re-verifies all 25 headline counts against the data |
| `make_report_figures.py` | generates all 7 figures |

### Regenerating

Requires Python 3.9+ with `pandas`, `numpy`, `scipy`, `matplotlib`, `pyyaml`, and a LaTeX engine
(`tectonic` was used). Run from this directory with the repository checked out around it:

```bash
for s in profile_csv reconcile reconcile2 structural_checks stats_1d stats_2d \
         crossval recover_example2 build_inventory build_traceability \
         make_tables make_short_tables make_report_figures final_audit; do
  python3 scripts/$s.py
done
tectonic tex/main.tex  && cp tex/main.pdf  QFT_VQE_complete_experimental_report.pdf
tectonic tex/short.tex && cp tex/short.pdf QFT_VQE_experiments_methods_results.pdf
```

`final_audit.py` prints `ALL CONSISTENT` when every count stated in the documents matches the data.

Every statistic in the report is recomputed by these scripts from committed data. None was
transcribed from a prior write-up; where the repository and an earlier write-up disagreed, the
repository was taken as authoritative and the disagreement recorded.

---

## Scope and honesty notes

- All simulations are exact statevector, ≤12 qubits (1D) and ≤16 (2D). **Nothing here speaks to the
  regime where VQE is actually needed.**
- Most cells carry 5 seeds; VQE errors are heavy-tailed, so medians, IQRs, bootstrap CIs and paired
  designs are used throughout, and **no winner is declared from a single seed**.
- 27 of 29 experiments have **no recorded execution date** (26 have a commit date; EXP-029 has none); all dates in the report are git commit
  dates and are labelled as such.
- 3,800 planned 1D runs were configured and never executed, including the only configuration that
  would have exercised `FFFT-Sandwich`/`QFT-HRotated` and the pre-registered disorder falsification
  test.
- Chapter 19 (Completeness audit) lists ten items that remain unresolved from repository evidence.
