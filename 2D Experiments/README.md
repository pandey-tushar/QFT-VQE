# `benchmark_2d` — QFT/FFFT-Assisted VQE on 2D Lattice Models

Second campaign of the QFT-VQE project: extending the 1D benchmark suite to **two
dimensions**, where entanglement grows faster, fermionic sign structure becomes
non-local, and 1D intuition stops being reliable.

**Status:** **Phase 0 validated; Phase 1 RQ1 first pass done.** FFFT + Givens VQE
reaches the exact 2D tight-binding ground energy (`rel_error ≤ 1e-11`), the QUIVER
optimiser is wired in, and the RQ1 test has been run on 2×2 and the smallest
non-degenerate lattice, **2×3**. **Headline result so far: with references matched,
FFFT gives *no* VQE advantage — plain `none` wins at every `U/t`, on both lattices —
so RQ1 looks NULL** (a legitimate negative result, by design; see [§Honest scope
note](#honest-scope-note)). Everything runs from one notebook,
[`code/phase0.ipynb`](code/phase0.ipynb); full write-up in
[`RESULTS.md`](RESULTS.md) and [`2D_phase0_hubbard_report.pdf`](2D_phase0_hubbard_report.pdf).
Roadmap in [`PLAN.md`](PLAN.md).

---

## The headline finding (before any VQE has run)

The premise of the 1D campaign — that a Fourier transform helps VQE by rotating toward
the eigenbasis — **does not survive contact with the fermionic sign structure.**
Measured, not asserted ([`code/verify_ffft_vs_qft.py`](code/verify_ffft_vs_qft.py)):

Off-diagonal Frobenius weight of the tight-binding Hamiltonian
(`0` = the transform *is* the eigenbasis, `1` = it achieves nothing):

| System (PBC) | raw *H* | **FFFT** | **QFT** |
|---|---:|---:|---:|
| 2D 2×2 (4 qubits) | 1.0000 | **1.3e-15** | 0.9354 |
| 2D 2×3 (6 qubits) | 1.0000 | **2.3e-15** | 0.9718 |
| 2D 3×2 (6 qubits) | 1.0000 | **1.9e-15** | 0.9129 |
| 1D N=4 | 1.0000 | **8.0e-16** | 0.9014 |
| 1D N=6 | 1.0000 | **4.4e-15** | 0.8898 |

**The FFFT diagonalises free fermions to machine precision. The textbook QFT leaves
89–97% of the weight off-diagonal — it is not even an approximate eigenbasis.**

Why: the *n*-qubit QFT is the DFT over ℤ<sub>2<sup>n</sup></sub> acting on the **amplitudes** of the
computational basis. Under Jordan-Wigner, fermionic occupations live in the basis
**labels**. The transform that diagonalises hopping is the fermionic mode transform
`c†_r ↦ Σ_k U_kr c†_k` — a Gaussian/matchgate circuit (the FFFT), not Hadamard +
controlled-phase.

**Three consequences:**

1. Fermionic 2D models **require FFFT** (plus fermionic swap networks). The QFT is not a
   substitute.
2. **The 1D results need reinterpreting.** `QFT-Only-Before` genuinely helped on 1D
   TightBinding/TFIM in our data — but *not* by diagonalising anything (it leaves ~90% off
   the diagonal). The mechanism was a landscape/optimiser effect: a fixed entangling change
   of variables that improved robustness. Still a real finding; the *explanation* was wrong.
   This campaign keeps the FFFT and QFT arms strictly separate so the two mechanisms can
   never be conflated again.
3. Off-diagonal weight is a **cheap classical predictor** of whether a transform can help —
   computable before any VQE run. That becomes an experimental axis of its own (RQ3).

Reproduce in ~5 seconds:

```bash
cd benchmark_2d/code
python verify_ffft_vs_qft.py     # needs only numpy + scipy
```

---

## Layout

```
benchmark_2d/
├── README.md                       <- you are here
├── MODELS.md                       <- literature review: ~35 candidate 2D models
├── PLAN.md                         <- roadmap, research questions, timeline, feasibility
├── RESULTS.md                      <- full results write-up (Phase 0 → 2×3 RQ1)
├── 2D_phase0_hubbard_report.pdf    <- report with all tables + figures
├── code/
│   ├── phase0.ipynb                <- THE notebook: Phase 0, QUIVER, Hubbard, fair-baseline,
│   │                                  matched-reference (2×2), and 2×3 RQ1 (Sections 1–6)
│   └── verify_ffft_vs_qft.py       <- the FFFT-vs-QFT proof (runs standalone)
├── configs/                        <- phase0–5 YAMLs (QUIVER listed in each)
└── results/                        <- raw CSVs + figures
    ├── phase0_tightbinding.csv
    ├── phase1_hubbard_2x2.csv
    ├── phase1_hubbard_2x3_matched.csv
    └── phase1_2x3_rq1.png
```

---

## The six-model core

[`MODELS.md`](MODELS.md) surveys ~35 models across six families (fermionic, spin, lattice
gauge, bosonic, disordered, experimental-platform). Breadth is the enemy of depth, so the
defensible publication core is **six**:

| Model | Role | Qubits | Transform |
|---|---|---|---|
| **2D tight-binding** | validation / positive control | 4–20 | FFFT (exact) |
| **2D Fermi-Hubbard** | the central `U/t` experiment | 8–32 | FFFT |
| **2D TFIM** | criticality knob (`h_c = 3.044`) | 16–25 | QFT (heuristic) |
| **2D Heisenberg** | best-calibrated baseline (sign-free QMC) | 16–25 | QFT (heuristic) |
| **Kitaev honeycomb** | only 2D *spin* model with an exact FFFT arm | 8–18 | FFFT (Majorana) |
| **Disordered Hubbard** | falsification / negative control | 8–20 | FFFT → should fail |

This spans exactly-solvable → strongly-correlated → critical → topological → disordered,
with **both** a positive control (where the transform *must* help) and a negative control
(where it *must not*).

---

## Research questions

| # | Question | Prediction |
|---|---|---|
| RQ1 | Does FFFT help on 2D fermionic models? | Yes at small `U/t`, dying by `U/t ≈ 8` |
| RQ2 | Does the 1D "QFT-Before helps" effect survive in 2D? | **No** |
| RQ3 | Does off-diagonal weight predict VQE gain? | Yes, monotonically |
| RQ4 | Where does the FFFT advantage vanish? | Crossover at `U/t ≈ 2–4` |
| RQ5 | Does disorder destroy it? | **Yes** — Fourier needs translation invariance |

Predictions are recorded **before** the runs. RQ2 and RQ5 are designed so that "the
transform doesn't help" is a publishable outcome, not a failure.

---

## Relationship to the 1D campaign

Inherited: registry-driven architecture, `ExperimentSpec` / `ExperimentManager`, resumable
CSV runner, exact-diagonalisation ground truth, the optimizer and ansatz registries, and the
statistical protocol (≥5 seeds, median + IQR, bootstrap CIs, Cliff's δ vs baseline).

New in 2D:
- `transform` axis replaces `qft_variant` (QFT | FFFT | AQFT | AFFFT | Bogoliubov | none)
- `lattice`, `Lx`, `Ly` fields; **snake** Jordan-Wigner ordering
- **fSWAP networks** — mandatory for vertical hopping; `fswap_count` is a first-class metric
- `grid` entangler alongside `linear` (a 1D→2D confound if left unchecked)
- Off-diagonal weight as an a-priori diagnostic

**Carry-over worth testing early:** AQFT2 matched full QFT bit-for-bit on several 1D models
while halving the 2-qubit gate count. The analogous **approximate FFFT** (dropping
small-angle Givens rotations) is untested and could be the campaign's best efficiency result.

---

## Getting started

1. Read [`MODELS.md §1`](MODELS.md#1-the-transform-question) — the transform question decides the architecture.
2. Run `code/verify_ffft_vs_qft.py` to confirm the premise locally.
3. Read [`PLAN.md §2`](PLAN.md#2-implementation-order) — Phase 0 gates everything.
4. Hit **M1**: 2D tight-binding + FFFT + Givens ansatz → `rel_error < 1e-8`.
   Nothing downstream means anything until M1 passes.

---

## Honest scope note

This campaign is designed to be publishable **if the central hypothesis fails**.
"We implemented the physically correct fermionic transform, mapped exactly where its
advantage lives and dies across interaction strength and disorder, and showed the QFT
heuristic does not generalise from 1D to 2D" is a solid, defensible contribution — and
more useful to the field than a positive result built on a mechanism that turns out to be
mis-stated.

The main risk is not failure. It is **scope creep**: `MODELS.md` lists ~35 models, and
attempting more than six will produce a broad, shallow, unpublishable survey.
