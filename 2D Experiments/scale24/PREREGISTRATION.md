# Scale-up of the reference-vs-basis test to the 3x4 Fermi-Hubbard lattice (24 qubits)

Written 21 Dec 2026, **before any 3x4 VQE run**. Nothing in this file is changed after results exist;
later decisions go in a dated "Amendments" section at the end, with the reason.

## Why

The paper's interacting evidence for "the FFFT helps through the reference state, not the basis" is the
12-qubit 2x3 Hubbard lattice (its limitations paragraph says so and names the 3x4 lattice as a next step).
This test repeats the same protocol on 3x4: 12 sites, 24 qubits, half filling (6 up, 6 down).

## Model and engine

- H = H_hop + U sum_i (n_i,up - 1/2)(n_i,dn - 1/2), t = 1, periodic in both directions. On 3x4 no
  direction has length 2, so there are no double bonds: the lattice is **isotropic**, unlike the
  anisotropic 2x3 `pbc_multi` lattice. Lx = 3 is odd, so the lattice is not bipartite (frustrated).
- Unique free Fermi sea at half filling: single-particle gap 1.0 (computed, `build_engine`).
- Engine: `hubbard_sector.py`, exact in the (6, 6) particle-number sector (924 x 924 amplitudes).
  Validated against the dense 12-qubit code on 2x3 (`gate_2x3.py`): energies, gradients and ground
  energies agree to about 1e-13; 376 of 450 stored runs reproduce to about 1e-14; 71 of the other 74 hit
  the iteration cap, where round-off changes the optimizer path (the two original scripts already disagree
  with each other on 9 of 75 identical runs, by up to 0.045). The 2x3 headline (sandwich worse than hf in
  12 of 12 cells with U > 0) reproduces.
- E0 = lowest eigenvalue in the (6, 6) sector (Lanczos), the sector the HVA cannot leave.

## Ansatz, optimizer, initialization (identical to 2x3)

HVA, L layers of exp(-i phi H_int) exp(-i theta H_hop), 2L parameters. L-BFGS-B with the analytic
(adjoint) gradient, maxiter 200, ftol 1e-13, gtol 1e-10. Initial parameters uniform(-0.5, 0.5),
numpy default_rng(seed). Seeds 0-4.

## Arms

| arm | reference | transform |
|---|---|---|
| `product` | clustered product state, sites 0-5 doubly occupied ("plain VQE" start) | none |
| `random` | Haar-random state in the (6, 6) sector, rng(10000 + seed) | none |
| `neel` | one electron per site, spin (x + y) mod 2 | none |
| `hf` | free-fermion Fermi sea **prepared by the FFFT** (FFFT applied to the product state that it maps to the 6 lowest plane waves; equal to the Slater determinant, checked) | none (FFFT discarded after state prep) |
| `sandwich` | same Fermi sea | FFFT wrapped around the ansatz (F A F^dag on the Fermi sea), as phase 1 |

Note: on 3x4 the FFFT applied to the *clustered* state is **not** the Fermi sea (on 2x3 it was, by the
order of the momentum labels). "FFFT as state preparation" therefore means the FFFT applied to the
product state that it maps to the Fermi sea, as stated in the table.

## Grid and priority

U in {0, 1, 2, 4, 8}, L in {2, 4, 6}, 5 seeds. Priority if compute runs short, in this order:
1. `hf`, `product`, `sandwich` at all U and L (the two claims of the paper);
2. `random`;
3. `neel`.
Whatever is not run is reported as not run.

## Metric

rel_error = |E_vqe - E0| / |E0| per run; per (arm, U, L) cell the median over the 5 seeds.
Each run also records nfev, nit, whether L-BFGS-B converged or hit the cap, and wall time.
Because unconverged runs are path-sensitive (see the 2x3 gate), the fraction of runs at the cap is reported
next to every claim.

## Predictions (fixed now)

- **P1.** `hf` has a lower median rel_error than `product` in all 15 (U, L) cells.
- **P2.** `hf` has a lower median rel_error than `random` in all 15 cells.
- **P3.** `sandwich` has a higher median rel_error than `hf` in all 12 cells with U > 0.
- **P4 (descriptive, no pass mark).** The `hf` advantage over `product` shrinks with L and with U (spec H2).
- Sanity (must hold or the run is void): at U = 0 and theta = 0, `hf` and `sandwich` are exact (rel_error < 1e-10).

A prediction **holds** only if it holds in every cell named. Otherwise the result is reported as the count of
cells (for example "P1 in 13 of 15 cells"), with the failing cells listed. All results go into the paper
whatever they are.

## Amendments

### Note on dating (25 Dec 2026)

This file was written on 21 Dec 2026 before any 3x4 run (local file time 21:10 UTC; the Kaggle jobs were pushed from
21:13 UTC), but it was first committed to the repository on 25 Dec 2026, after all 375 runs had finished. It is
therefore not a public pre-registration, and the paper does not call the 3x4 test pre-registered.

### Amendment 1 (25 Dec 2026, after the 375 runs, before any rerun)

Reason: 64 of the 375 runs stopped at the 200-iteration cap, among them all 20 sandwich runs at L = 6 with U > 0, so at
L = 6 P3 compared a fixed budget. At the co-author's request every capped run is rerun with maxiter = 1000.

- Nothing else changes: same engine, arms, initial angles, ftol, gtol and E0 (`rerun_capped.py` imports them from
  `run_scale24.py`, which stays byte-identical). Shards: `results/rerun_plan.json`; jobs: `kaggle/make_rerun_kernel.py`
  (sandwich, FF and Neel U = 8 runs on GPU with PyTorch; the other capped runs on CPU with NumPy).
- Each rerun records its energy after 200 iterations. Where the rerun uses the backend of the original run, this must
  equal the stored capped result; any difference is reported.
- The 200-iteration results stay the analysis fixed before the runs. The paper reports both.
- Expected now, before any rerun result: P1, P2 and P3 still hold in every cell when each capped run is replaced by its
  rerun. Reruns that reach 1000 iterations are reported as such.

Outcome of amendment 1 (25 Dec 2026; `analyze_reruns.py` -> `results/rerun_verdict.txt`):

- All 64 capped runs were rerun (7 Kaggle jobs, every gate passed). 59 stopped on the tolerance after a median of
  318 iterations; 5 reached 1000 (2 Neel at U = 8, 3 sandwich at U = 1, 2).
- Energy after 200 iterations: the 41 reruns on the same backend as the original equal the stored result exactly.
  23 reruns ran on the other backend (22 GPU -> CPU, 1 CPU -> GPU); 9 of them agree to better than 1e-6, the other 14
  left the original optimizer path within the first 200 iterations (round-off differences between backends).
- With every capped run replaced by its rerun: P1, P2 and P3 hold in every cell, with Cliff's delta -1 (P1, P2) and +1
  (P3) in all 15 and 12 cells. No cell median moves by more than 4.7 % (sandwich 1.3 %, FF 0.3 %). The expectation
  above is met.
