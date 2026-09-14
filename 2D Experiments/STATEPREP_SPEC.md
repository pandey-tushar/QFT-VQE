# State-Prep Spec: FFFT as State Preparation, Not Basis Rotation

(Renamed from PHASE2_SPEC.md so it doesn't clash with the campaign's Phase 2,
the spin models in PLAN.md.)

Executable spec. Phase 1 killed FFFT as a change of variables around the ansatz
(none wins at every U, Cliff's delta = -1, and none is cheaper). Phase 1's own
takeaway points at the fix: the FFFT's real job is **building a good reference
state**, not wrapping the ansatz. This phase tests exactly that.

## Hypothesis

H1. A Gaussian (Slater-determinant) reference built by the FFFT gives a better
VQE starting point than a real-space product state, and that advantage survives
into the interacting regime because the *ansatz still works in real space* where
the on-site U term stays local.

H2. The advantage is a reference-quality effect, so it should shrink as HVA depth
grows (depth can eventually recover a bad reference) and shrink as U grows (the
Fermi sea gets further from the true ground state).

Kill criterion: if the FFFT-prepared reference gives no improvement over a
plain Hartree-Fock product reference at U/t <= 2 and low depth, the state-prep
framing is dead too and we stop pursuing FFFT entirely.

## Design

Model: 2D Fermi-Hubbard, half filling, particle number conserved. Same lattice
convention as Phase 1 (`pbc multi`, 2x3, 12 qubits). Report as anisotropic 2x3,
same caveat as Phase 1.

Ansatz: real-space HVA (the Phase 1 winner). **The ansatz never changes.** Only
the reference state changes. This is the whole point, it isolates reference
quality from basis rotation.

Reference arms (4):
1. `product` — real-space product state, e.g. |111000> clustered filling. The
   deliberately bad baseline from Phase 1's first sweep.
2. `hf` — Hartree-Fock / Fermi sea prepared by the FFFT applied to the product
   state, then the FFFT is **discarded** (state prep only, nothing wraps the
   ansatz). This is the arm under test.
3. `hf_givens` — same Fermi sea, but prepared by a Givens rotation network
   instead of the dense FFFT. Control: does the *state* matter, or the *circuit
   that made it*? These two should agree, and if they do it means the FFFT is
   just a convenient state-prep compiler, not magic.
4. `random` — random particle-conserving state at the right filling. Floor
   control, tells us how much of any gain is just "not being pathological".

Sweeps:
- `U/t`: 0, 1, 2, 4, 8
- HVA depth `L`: 2, 4, 6
- seeds: 5 (report median + bootstrap 95% CI, same as Phase 1)

Optimizer: L-BFGS-B with analytic gradients (exact, matches Phase 1 so numbers
are directly comparable).

Total: 3 swept arms (product, hf, random) x 5 U x 3 depths x 5 seeds = 225 runs.
A fourth arm, `neel` (checkerboard product state, one electron per site), was added after
review as a physically reasonable product baseline: 300 runs in total.
`hf_givens` is not swept: in a state-vector simulator it gives the same vector as
`hf`, so the sanity gate asserts the two are equal (overlap 1) instead.

## Metrics

Per run, record what Phase 1 recorded so results are comparable:
- `rel_error` against exact diagonalization
- `rel_init` (error at theta=0, i.e. the reference state itself, before any
  optimization). **This is the key new column** — it separates "good starting
  point" from "good optimization".
- fraction of correlation energy recovered
- optimizer function evaluations and wall time
- `<N>` check (particle number conservation)

## Analysis

1. Table + plot: `rel_error` vs U at each depth, one line per reference arm.
2. Table: `rel_init` per arm (should show hf and hf_givens far better than
   product/random before optimization even starts).
3. The decisive plot: improvement `rel_init - rel_final` per arm. If hf wins on
   `rel_init` but all arms converge to the same `rel_final` at L=6, the reference
   only buys you depth, which is still a useful, publishable claim.
4. Cliff's delta of hf vs product, and hf vs hf_givens, at each U.
5. Cost comparison, same as Phase 1 Fig 7.

## Success criteria

- Strong result: hf beats product at every U, and the gap persists at L=6.
- Moderate result: hf beats product at low depth but the gap closes by L=6.
  Framing becomes "FFFT state prep saves circuit depth".
- Null: hf ~= product everywhere. Then FFFT gives nothing at all here and we
  report the complete negative and move to the dispersion/excited-state target.

## Implementation notes

- Reuse `2D Experiments/code/phase1.ipynb` machinery wholesale. Only the
  reference-state construction changes; do not touch the Hamiltonian, ansatz, or
  ED baseline.
- `hf` and `hf_givens` must produce the same state up to global phase. Assert
  this in a unit test before running the sweep, it catches most bugs.
- Keep the Fermi-level degeneracy self-check gate from Phase 1.
- Runner: `code/stateprep.py`. Raw results go to `results/stateprep_hubbard.csv`,
  one row per run.
- `hf` uses the same reference, init params and L-BFGS-B settings as Phase 1's
  matched `none` arm, so its rows should reproduce Phase 1 exactly.
