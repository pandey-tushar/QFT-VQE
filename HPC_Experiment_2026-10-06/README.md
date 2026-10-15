# HPC Experiment — does the Hadamard start survive at larger sizes? (2026-10-06)

**Report:** [`report/Hadamard_start_scaling_report.pdf`](report/Hadamard_start_scaling_report.pdf) (7 pages; figures, tables and numbers generated from the result files).

## Why this experiment

Across the 29 experiments catalogued in `Complete_Experimental_Report_2026-09-21/`, the only
reliable gain over "no transform" was **QFT/AQFT applied *before* the ansatz** on **TFIM** and
**KitaevChain** with a small initialisation (EXP-029, EXP-010). Four facts, all verified
before this experiment was designed, explain what that gain really is:

1. **QFT-Before is a Hadamard layer.** Acting on |0…0⟩, every controlled phase in the QFT
   circuit involves a qubit still in |0⟩, so QFT|0…0⟩ = |+…+⟩ for the standard and approximate QFT and
   for AQFT2Frac (phase-rescaled). *Correction 2026-10-14:* NOT for the benchmark package's gate-interpolated
   fractional QFT (`FracQFT-*-a05`, replaces H by H^½; fidelity (3/4)^n with |+…+⟩). In the EXP-029 data the five
   "before" variants give **identical final energies to every printed digit**.
2. **For RealAmplitudes, a Hadamard start equals shifting the first layer of angles by π/2**
   (H|0⟩ = RY(π/2)|0⟩). Verified state-by-state at 20 random points. The effect is
   therefore an *initialisation* effect, not a new circuit.
3. **KitaevChain with t = Δ = 1 is TFIM in another basis** (a Hadamard on every qubit maps
   −XX − μZ to −ZZ − μX). Its exact energies equal TFIM's at h = μ. To also test a genuinely
   different model this experiment adds **KitaevChain with Δ = 0.5**.
4. **Both models are free-fermion models**, so the exact ground energy is available at any size
   from a 2n×2n Majorana matrix (n = 1000 in 18 s). It matches every stored exact energy in
   EXP-029 to 2e-14 and direct diagonalisation at n = 6–14 to 2e-13.

## Design (fixed before any run started)

| Item | Choice |
|---|---|
| Question | Does the Hadamard start keep beating the normal start as the number of qubits grows? |
| Problems (11) | TFIM h = 0.5, 1, 1.5, 2, 3 · KitaevChain t = Δ = 1, μ = 0.5, 1, 2 (TFIM in another basis; control) · KitaevChain t = 1, Δ = 0.5, μ = 0.5, 1, 2 (new model) — all open chains |
| Ansatz | RealAmplitudes, 2 layers, linear CNOT ladder (EXP-029 notebook definition) |
| Optimiser | L-BFGS-B (scipy), exact gradients, `maxiter = 150` |
| Initial angles | `default_rng(seed).uniform(−π, π) × 0.1` (EXP-029 rule); **identical for both arms** |
| Seeds | 0–9 |
| Arms | **A = normal start** (|0…0⟩) · **B = Hadamard start** (H on every qubit, then the ansatz) |
| Check 1 | n = 8: AQFT2Frac-Before (approx_k = 2, α = 0.5) must reproduce B exactly — links this run to EXP-029 |
| Check 2 | n = 12, 16: arm A with 1000 iterations — does the normal start just need more time? |
| Stage 1 | n = 8, 12, 16, 20 — statevector (`lightning.qubit`, adjoint gradients), laptop |
| Stage 2 | n = 32, 64, 100 (+ 16, 20 as overlap) — exact MPS simulator, Hetzner `ccx33` |
| Error | \|E_VQE − E_exact\| / \|E_exact\| × 100, E_exact from the free-fermion formula |
| **Success rule** | At a given (problem, n) the Hadamard start counts as better if it **wins in ≥ 8 of 10 seeds** and its **median error is ≥ 2× lower**. A tie is a difference below 1 % (relative) or 1e-9. |

Run counts: Stage 1 = 880 main + 110 (check 1) + 220 (check 2) = 1,210; Stage 2 = 1,100.

## Simulators and their validation

**Stage 1** uses PennyLane 0.38 `lightning.qubit` with adjoint differentiation.

**Stage 2** uses an exact matrix-product-state simulator written for this ansatz
(`code/mps_vqe.py`). The linear CNOT ladder maps |x⟩ to the running parity
y_k = x_0 ⊕ … ⊕ x_k, which is a matrix product operator of bond dimension 2. RY and Hadamard
gates act on single sites. After two entangling layers the state is therefore an MPS of bond
dimension 4, stored **exactly — nothing is truncated**. The energy is contracted with a
Hamiltonian MPO and the gradient comes from reverse-mode automatic differentiation
(autograd), so it is exact as well. This is why 100 qubits are cheap here: the compression is
lossless because the circuit is shallow, not because information is thrown away.

Validation (`code/validate_mps.py` → `results/validation_mps.json`):
- energy and gradient against `lightning.qubit` at random angles, all 11 problems, both starts,
  n = 6, 10, 14 (66 checks): max energy difference 1.6e-14, max gradient difference 2.2e-14;
- variational check at n = 100: no energy below the exact ground energy.
- Laptop (Apple) vs server (x86): energy and gradient at a fixed point agree to 15 digits and a
  converged run agrees to 10 digits. Runs that stop at the 150-iteration cap can differ in the
  third significant digit (e.g. 0.01154 % vs 0.01160 %), because rounding differences steer
  L-BFGS-B along slightly different paths. The overlap sizes (16, 20) quantify this.

## How to run

```bash
cd code
python validate_mps.py                                   # simulator validation
OMP_NUM_THREADS=2 python stage1_statevector.py --workers 4      # Stage 1 (resumable)
OMP_NUM_THREADS=1 python stage2_mps.py --workers 8              # Stage 2 (resumable)
python analyze.py                                        # tables + figures
```
`hetzner_watch.sh <ip> <server-id>` waits for Stage 2, copies the results back and deletes the
server.

## Files

| Path | Content |
|---|---|
| `code/common.py` | problems, exact energies, initial angles, run keys |
| `code/stage1_statevector.py` | Stage 1 runner |
| `code/mps_vqe.py` | exact MPS simulator with gradients |
| `code/stage2_mps.py` | Stage 2 runner |
| `code/validate_mps.py` | simulator validation |
| `code/analyze.py` | paired analysis, success rule, figures |
| `results/stage1_statevector.csv`, `results/stage2_mps.csv` | one row per run |
| `results/summary_table.csv`, `results/summary.json` | analysis output |
| `figures/` | F1 error vs qubits, F2 gain vs qubits, F3 iterations, F4 check 2 |
| `report/` | LaTeX report, its figure/table generator and the compiled PDF |

## Results (2026-10-07)

Stage 2: 1,100 / 1,100 runs (finished 2026-10-06 23:00 UTC; the server snapshotted itself and
self-deleted while the laptop slept; results restored from the snapshot, which was then deleted).
Stage 1: all 8-, 12- and 16-qubit runs complete; its 20-qubit runs only duplicate Stage 2's
20-qubit runs (overlap check) and were still finishing at write-up. **Primary data: statevector
for 8–16 qubits, exact MPS for 20–100 qubits.**

### Checks
- **Check 1:** AQFT2Frac-Before and the Hadamard start gave identical final energies in all
  110 pairs (max |ΔE| = 0). The EXP-029 "transform" effect is the Hadamard start.
- **Statevector vs MPS** (288 matched runs at 16 and 20 qubits): runs that converged agree
  within 1.7e-6 percentage points; the median difference over all matched runs is 9e-9.

### Success rule (Hadamard start wins ≥ 8/10 seeds and median error ≥ 2× lower)

| Problem | 8 | 12 | 16 | 20 | 32 | 64 | 100 |
|---|---|---|---|---|---|---|---|
| TFIM h=0.5 | PASS | – | – | – | – | – | – |
| TFIM h=1 | – | PASS | PASS | PASS | PASS | PASS | PASS |
| TFIM h=1.5 | – | PASS | PASS | PASS | PASS | PASS | PASS |
| TFIM h=2 | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| TFIM h=3 | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| Kitaev Δ=1 μ=0.5 | – | PASS | PASS | PASS | PASS | PASS | PASS |
| Kitaev Δ=1 μ=1 | – | – | – | PASS | PASS | PASS | PASS |
| Kitaev Δ=1 μ=2 | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| Kitaev Δ=0.5 μ=0.5 | – | PASS | PASS | PASS | PASS | PASS | PASS |
| Kitaev Δ=0.5 μ=1 | PASS | – | – | – | PASS | PASS | PASS |
| Kitaev Δ=0.5 μ=2 | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| **passes** | **6/11** | **8/11** | **8/11** | **9/11** | **10/11** | **10/11** | **10/11** |

### Median error at 100 qubits (10 seeds, 150 iterations)

| Problem | Normal start | Hadamard start | Gain | Hadamard wins |
|---|---|---|---|---|
| TFIM h=0.5 | 0.102 % | 0.096 % | 1.06× | 9 (1 tie) |
| TFIM h=1 | 1.88 % | 0.50 % | 3.8× | 10/10 |
| TFIM h=1.5 | 5.85 % | 0.034 % | 170× | 10/10 |
| TFIM h=2 | 5.40 % | 0.0060 % | 902× | 10/10 |
| TFIM h=3 | 2.49 % | 0.00053 % | 4,739× | 10/10 |
| Kitaev Δ=1 μ=0.5 | 8.34 % | 0.0080 % | 1,047× | 10/10 |
| Kitaev Δ=1 μ=1 | 5.64 % | 0.62 % | 9.1× | 10/10 |
| Kitaev Δ=1 μ=2 | 5.65 % | 0.0060 % | 943× | 10/10 |
| Kitaev Δ=0.5 μ=0.5 | 8.16 % | 0.124 % | 66× | 10/10 |
| Kitaev Δ=0.5 μ=1 | 1.69 % | 0.243 % | 6.9× | 10/10 |
| Kitaev Δ=0.5 μ=2 | 1.57 % | 0.0029 % | 541× | 10/10 |

With the Hadamard start the error stays almost flat as the chain grows (TFIM h=3: 0.00033 % at
8 qubits, 0.00053 % at 100); with the normal start it grows (0.0096 % → 2.49 %). See
`figures/F1_error_vs_qubits.png` and `F2_gain_vs_qubits.png`.

### Speed versus final quality

- **Iterations** (`F3`): the Hadamard start needs a median of **26 iterations at every size**
  and hit the 150 limit in 0.5 % of runs; the normal start hit the limit in 87 % of runs
  (95 % at 100 qubits).
- **Check 2** (`F4`, normal start given 1,000 iterations at 12 and 16 qubits):
  - it **catches up** on TFIM h = 1, 1.5, 2 and Kitaev μ = 2 (both Δ) — there the Hadamard
    start reaches the *same* answer about 6× faster;
  - it **does not catch up** on TFIM h = 3 (0.013 % vs 0.00043 % at 16 qubits), Kitaev Δ=0.5
    μ=0.5 (0.98 % vs 0.13 %) and Kitaev Δ=0.5 μ=1 (0.70 % vs 0.51 %) — there the Hadamard start
    reaches a *better* answer; Kitaev Δ=1 μ=0.5 is partial (0.067 % vs 0.018 %), Kitaev Δ=1
    μ=1 is close (1.12 % vs 1.08 %), and TFIM h=0.5 converges either way (0.12 % vs 0.08 %).
- **Not a "closer start":** at 100 qubits, Kitaev Δ=0.5 μ=2 starts *further* from the answer
  with the Hadamard start (68 % vs 64 % error before optimising) and still ends 541× lower.

### Conclusions

1. The only gain found in the earlier experiments, "QFT/AQFT before the ansatz", is exactly a
   Hadamard start, which for RealAmplitudes is a π/2 shift of the first layer of angles.
2. At a fixed budget of 150 L-BFGS-B iterations, this start beats the normal start for
   10 of 11 problems at 32, 64 and 100 qubits, by 3.8× to 4,739×, in every seed. The
   advantage grows with size. It holds on the genuinely different model (Kitaev Δ = 0.5) and
   not only on TFIM and its rotated twin.
3. Much of it is speed: about 26 iterations at every size, while the normal start runs out of
   iterations. In 3 of 11 problems (tested at 12–16 qubits) the normal start does not catch up
   even with 1,000 iterations, so there the final answer is also better.
4. TFIM h = 0.5 is the exception: both starts converge to about the same error.

### Limitations

- The 1,000-iteration check was run only at 12 and 16 qubits. At 32–100 qubits it is **not
  yet known** how much of the gap is speed and how much is final quality.
- One ansatz (RealAmplitudes, 2 layers), one optimiser, noiseless simulation, open chains.
- Both models are exactly solvable on a classical computer (free fermions). This experiment
  tests how the VQE optimisation behaves as size grows; it makes no quantum-advantage claim.
- The effect comes from where the optimisation starts, not from a Fourier transform.

## Follow-up experiments (design fixed 2026-10-07, before their results)

### Stage 3 — Check 2 at large sizes
Normal start with **1000** L-BFGS-B iterations at n = 32, 64, 100 (11 problems × 10 seeds =
330 runs, exact MPS), compared with the Stage-2 Hadamard-start runs (150 iterations). Same
verdict rule as Check 2 at 16 qubits: ratio r = median(normal, 1000) / median(Hadamard, 150);
"catches up" if r ≤ 1.1, "does not catch up" if r ≥ 2, "partial" otherwise.
Runner: `stage2_mps.py --stage S3 --arms plain --max-iter 1000 --sizes 32 64 100`.

### Stage 4 — deeper circuits and MPS compression
Simulator `code/mps_compress.py`: RealAmplitudes with L layers; after each CNOT ladder the
MPS can be compressed with
- **exact** — no truncation (bond 2^L);
- **svd** — optimal SVD truncation of every bond to at most χ;
- **cutoff** — adaptive: per bond, drop the smallest singular values whose total weight is
  ≤ ε (bond capped);
- **fit** — SVD result refined by 2 sweeps of variational fitting (accuracy study only).

Gradients: exact autodiff for `exact`; for compressed runs an **adjoint** gradient (forward
states and the backward state H|ψ⟩ compressed separately, backward cap 2χ). Validation
(n = 16, L = 6): without truncation it equals autodiff to 7e-15; at χ = 32 its error is
7e-5 (VQE-like angles) to 6e-3 (random angles). A first attempt with "frozen projectors" was
rejected: its gradient error was 15–56 % even when almost nothing was discarded.

**Part A — compression accuracy** (`stage4_accuracy.py`): each technique at χ = 4–32 or
ε = 1e-4–1e-8, on VQE start angles, random angles and optimised angles; L = 6 (n = 32, 100)
and L = 8 (n = 32); energy error and infidelity against the exact state, bond size, time.

**Part B — VQE with deeper circuits** (`stage4_depth.py`): 4 problems with the largest
remaining Hadamard-start error (TFIM h = 0.5, 1; Kitaev Δ = 0.5, μ = 0.5, 1), n = 32 and 100,
both starts, seeds 0–4, 500 iterations; L = 2, 4, 6 exact; L = 6 with svd χ = 16, 32 and
cutoff ε = 1e-6 (cap 64); L = 8 with svd χ = 32 (exact bond 256). Compressed runs are
re-evaluated with the exact simulator, so every reported error is that of the true circuit.

Questions and rules (5 seeds per cell):
1. **Depth:** does L = 4 or 6 give a median error ≥ 2× lower than L = 2 (same start)?
2. **Hadamard start with depth:** at each L, does the Hadamard start win in ≥ 4/5 seeds with a
   median error ≥ 2× lower?
3. **Compressed VQE:** at L = 6, is the median true error of each compressed setting within
   a factor 1.1 of exact simulation ("matches"), or worse?
4. **Beyond exact cost:** does L = 8 (svd χ = 32) give a median error ≥ 2× lower than L = 6?

### Stage 5 — closed chains (rings) (design fixed 2026-10-07, before any Stage-5A result)
**5A** (`code/stage5_ring.py`): the same 11 problems with the ring bond (n−1, 0) added;
n = 8, 16, 32, 64, 100; normal vs Hadamard start; seeds 0–9; 150 L-BFGS-B iterations; same
ansatz (linear CNOT ladder, no ring gate — only the Hamiltonian changes). Success rule as in the
main experiment (Hadamard start wins ≥ 8/10 seeds **and** median error ≥ 2× lower). Added beyond
the plan agreed in conversation: the normal start with 1000 iterations at n = 32 and 100, judged
with the Check-2 rule. Exact ring energies: `common.exact_energy_ring` (Jordan–Wigner with both
fermion-parity sectors; the ring bond's sign depends on the parity). 1320 runs.
**5B** (`code/ring_fft_check.py`, descriptive, no decision rule; run 2026-10-07): how far the
QFT and the fermionic Fourier transforms (periodic / antiperiodic momenta) untangle ring
Hamiltonians at n = 4, 6, 8.

## Independent verification and amendments (2026-10-07, before Stage-4/5A analysis)

Six independent verifiers (each writing its own tests) and a skeptic per reported issue checked
the new code and the Stage-3 numbers. **Not refuted:** exact ring energies (vs own diagonalisation
and an independent momentum-space solution, ≤ 1.5e-13 up to n = 128; the parity logic matters —
Kitaev Δ=0.5, μ=0.5 has its ring ground state in the odd sector at n = 8, 16); the ring MPO;
`compress`, the eps rule, variational fitting and the untruncated adjoint gradient; the runners'
task lists, seeds and pairing; every Stage-3 number; every Stage-5B number.

Confirmed issues and what was done:
1. *Fixed before it ran:* `stage4_accuracy.py` could not parse the seed from L = 8 file names.
2. *Fixed:* `stage5_ring.py` now retries runs recorded as errors; the `fit` rows no longer report
   the SVD step's discarded weight (their loss is the measured infidelity).
3. *Stage-4 interpretation (major):* at the shared start angles, compression is far less accurate
   for the **normal start** than for the Hadamard start (its intermediate states are much more
   entangled), and so is the adjoint gradient (n = 16, χ = 32: ~2–4 % vs ~1e-6–1e-4). Compressed
   comparisons **between the two starts** are therefore biased. **Question 2 (Hadamard start with
   depth) is answered from the exact arms only (L = 2, 4, 6)**; compressed arms are compared with
   exact simulation separately for each start (Question 3), and L = 8 is reported for each start
   without a between-start verdict.
4. *Stage-4 interpretation:* the `cutoff` arm's adjoint gradient is unreliable near convergence
   (its errors mix compression and gradient error); it is reported with that caveat.
5. *Wording:* the gradient-accuracy range quoted above was validated for the Hadamard start only;
   "exact without truncation" requires the backward state not to be capped; `compress` is
   quasi-optimal (sequential), not globally optimal; in compressed rows `E_init` is the
   compressed-state energy (only `E_true` is the true circuit energy).
6. *Stage-4 problem choice, stated precisely:* the four non-duplicate problems with the largest
   Hadamard-start error at 100 qubits (Kitaev Δ = 1, μ = 1, the largest, is TFIM h = 1 in another
   basis and is represented by TFIM h = 1).
7. *Stage 3 wording:* at 64 and 100 qubits most normal-start runs with 1000 iterations stop at the
   iteration cap, so the result is "does not catch up **within 1000 iterations**", not "reaches a
   worse final answer". Some normal-start runs that stop before the cap end at saddle points
   (L-BFGS-B's relative-reduction stop), not at minima.
8. *Stage 5B interpretation:* for TightBinding/XY the obstruction is the parity-dependent boundary
   (a parity-controlled FFFT diagonalises the ring exactly — which again amounts to solving it
   classically); for TFIM/Kitaev it is the pairing term, which no number-conserving transform removes.

### Amendment 9 — the better start depends on the direction of the CNOT ladder (2026-10-07, after the report review)
The independent review of the report found, and we confirmed, that the result is tied to the ladder
used here (CNOT(1,2) applied first). The reversed ladder (Qiskit's default `reverse_linear`) equals
R·H^{⊗n}·C·H^{⊗n}·R exactly (R = mirror of the chain; `code/check_identities.py` →
`results/identities.json`), so for these mirror-symmetric chains a reversed-ladder run is a forward-ladder
run on the Hadamard-rotated Hamiltonian. With the reversed ladder the |0…0⟩ start wins: direct runs at n = 12
(`code/reverse_ladder_check.py` → `results/reverse_ladder_n12.csv`) give |+⟩ wins 5/5 with the forward
ladder and 0/5 with the reversed ladder on all four problems tested. The general rule is to start in the
basis in which the CNOT ladder acts locally. Report: `report/Hadamard_start_scaling_report.pdf` (Stages 1–5);
estimated cloud cost: `results/hpc_costs.md`.

### Stage 6 — the colleague's requests (design fixed 2026-10-07, before any Stage-6 run)
**6A — catch-up to convergence.** In Stage 3 the normal start with 1000 iterations was still at the cap in
67 % / 73 % of runs at 64 / 100 qubits. Here it gets up to **5000** L-BFGS-B iterations at n = 64 and 100
(11 problems × 10 seeds = 220 runs, exact MPS, open chains). Compared with the Stage-2 Hadamard start
(150 iterations; it converges in a median of 26). Same catch-up rule (r ≤ 1.1 catches up, r ≥ 2 does not);
we also report the fraction of runs that stop before the cap and the final gradient norm.

**6B — is it the Hadamard, or just "not starting near zero"?** n = 16, 32, 64, 100; 11 problems × 10 seeds;
150 iterations (as in Stage 2); four new arms next to the existing normal (|0⟩, small angles) and Hadamard arms:
- `wide`: |0⟩ start, every angle U(−π, π) (the archival EXP-001 rule);
- `wide_had`: Hadamard start, every angle U(−π, π);
- `wide_first`: |0⟩ start, first-layer angles U(−π, π), the other layers as in Stage 2;
- `minus`: |0⟩ start with the first layer shifted by −π/2, i.e. the product state |−…−⟩, other angles as in Stage 2.
Rules: the Hadamard start is **specific** (not just "not near zero") at a size if it beats `wide` and
`wide_first` by the success rule (≥ 8/10 seeds and median ≥ 2× lower) on the problems where it beats the normal
start. Mechanism prediction, stated before the runs: `minus` (also an X-basis product state, around which the
ladder acts locally) behaves like the Hadamard start (median within 2×), while `wide` and `wide_first` do not.

### Stage 6 — results (2026-10-08; analysis `code/analyze_stage6.py` → `results/stage6_summary.json`)
1980 runs, no errors; the server snapshotted itself while the laptop slept, results restored, server and snapshot deleted.

**6A — catch-up within 5000 iterations (normal start, default L-BFGS-B tolerances).** 0 % (64 qubits) and 7 %
(100 qubits) of the runs reached the cap. Every other run stopped on L-BFGS-B's default relative-reduction test
(ftol ≈ 2.2e-9), none on the gradient test: median final gradient norms are 4.5e-4 to 9.9e-3, so **these stops are
not stationary points**. With the catch-up rule: at 64 qubits 6 catch up, 1 partial, 4 do not; at 100 qubits 3, 1, 7
(with 1000 iterations it was 1/0/10 at both sizes). Where it catches up, the normal start needs 178–4,288 iterations,
1.9×–172× more than the Hadamard start in the same cell (59–172× except on TFIM h = 0.5). Where it does not, its median
error at the stop is 4.8×–1,045× higher.
*Caveat found by the independent review:* 11 of these stopped normal-start runs were continued with tight tolerances
(ftol 1e-15, gtol 1e-10). Six reached the Hadamard answer (TFIM h = 3 at 64 qubits, two seeds; TFIM h = 2, Kitaev
Δ = 1 μ = 2 and Kitaev Δ = 0.5 μ = 2 at 100 qubits; Kitaev Δ = 1 μ = 0.5 at 64 qubits, seed 4); five stayed at a worse
stationary point (Kitaev Δ = 0.5 μ = 0.5, two seeds; Kitaev Δ = 0.5 μ = 1; Kitaev Δ = 1 μ = 0.5 at 64 and 100 qubits,
seed 0). So in 6A "does not catch up" means "stops at a worse point under the default tolerances", not "converges to
a worse minimum". Stage 6C repeats 6A with tight tolerances.

**6B — start controls (150 iterations, as in Stage 2).** Pre-registered rule, per size: the Hadamard start is
specific if it beats `wide` and `wide_first` on every problem where it beats the normal start. It beats `wide` on
7/8 such problems at n = 16 and 10/10 at n = 32, 64, 100; `wide_had` on 8/8 and 10/10; but `wide_first` only on
1/8, 6/10, 7/10 and 8/10. **So by the rule as written it is specific at no size.** Counted per cell (post hoc, n ≥ 32):
it beats `wide` in 30/30 cells (by 2.4×–7,200×; under 10× in 9 cells), `wide_had` in 30/30 and `wide_first` in
21/30. On Kitaev μ = 2 about half of the random first layers land on the Hadamard answer. The prediction for
`minus` held (within 2× of the Hadamard start in 33/33 cells at n ≥ 32 and 11/11 at n = 16), but the `minus` start is
the Hadamard start up to a sign flip of the boundary terms (U(θ)|−⟩ = Z_{n−1}Z_n U(sθ)|+⟩), so it is a consistency
check, not an independent test. The prediction that `wide_first` would not come within 2× failed in 7/33 cells.
Caveat: 52–86 % of the `wide`, `wide_had` and `wide_first` runs hit the 150-iteration cap at n ≥ 32, so these are
fixed-budget comparisons (the same budget as Stage 2), not comparisons at convergence.

### Stage 6C — Stage 6A with tight tolerances (design fixed 2026-10-08, before any Stage-6C run)
**Why.** The review showed that the 6A stops are not stationary points (above).
**Runs.** Normal start (|0⟩, small angles) and Hadamard start, n = 64 and 100, 11 problems × 10 seeds = 440 runs,
exact MPS, open chains, the same starting angles as Stages 2 and 6A. L-BFGS-B with ftol = 1e-15, gtol = 1e-10, up to
20000 iterations (maxfun 60000). L-BFGS-B's iterates do not depend on ftol/gtol, so each run follows the Stage-2/6A
path and simply continues (checked: identical error after 150 iterations). Errors after 150, 1000 and 5000
iterations are recorded. Runner `code/stage6c.py` → `results/stage6c.csv`, final angles in `results/stage6c_x.jsonl`.
**Rules.**
- Catch-up at convergence: r_c = median error (normal) / median error (Hadamard), both with tight tolerances;
  catches up if r_c ≤ 1.1, does not if r_c ≥ 2, partial otherwise (the Stage-3 rule).
- Per seed, the normal start *reaches the Hadamard answer* if its error is ≤ 1.1× the same seed's Hadamard error.
- A run is *stationary* if it stopped before the cap with gradient 2-norm ≤ 1e-5. A *worse local minimum* is a
  stationary normal-start run with ≥ 2× the same seed's Hadamard error.
- Speed: per cell, median iterations (normal) / median iterations (Hadamard).
**Prediction (from the 11 continuation runs, written before the runs).** More cells catch up than in 6A; worse local
minima remain on Kitaev Δ = 0.5 μ = 0.5, Kitaev Δ = 0.5 μ = 1 and, for some seeds, Kitaev Δ = 1 μ = 0.5.
Stages 1–3, 6A and 6B stand as fixed-budget results.

### Stage 6C extension — iterations to the tight stop versus size (design fixed 2026-10-08, before any of these runs)
Requested by the colleague after reading the Stage-6C design ("plot iterations to a fixed tight tolerance vs n for both
starts and log |g| at every stop; if the speed-up grows with n, that's the headline"). Written after the Stage-6C
results at 64 and 100 qubits were in (there the ratio grows from 64 to 100 qubits on all 11 problems) and before any
run at the smaller sizes.
**Runs.** The Stage-6C runner, unchanged (both starts, ftol 1e-15, gtol 1e-10, up to 20000 iterations, gradient norm
logged at every stop), at n = 8, 12, 16, 20, 32: 11 problems × 10 seeds × 2 starts × 5 sizes = 1100 runs, exact MPS,
open chains; `python stage6c.py --sizes 32,20,16,12,8 --tag small` → `results/stage6c_small.csv`.
**Rules.** For each problem and size, s(n) = median iterations (normal start) / median iterations (Hadamard start), both
to the tight stop. The speed-up *grows with n* on a problem if the least-squares slope of log s against log n over
n = 16, 20, 32, 64, 100 is positive and s(100) ≥ 2 s(16). It is a headline only if this holds on at least 8 of the
11 problems. s(n) is a pure speed-up only where both starts end at the same answer (catch-up rule); the other cells are
reported separately. The catch-up verdicts of Stage 6C are reported at the new sizes as well.

### Stage 6C — results (2026-10-08; analysis `code/analyze_stage6c.py` → `results/stage6c_summary.json`)
440 runs, no errors, none at the 20000-iteration cap; **every run is stationary** (largest final gradient norm 5.4e-6,
median 6.5e-7; `grad_norm` and `grad_max` are logged for every run in `results/stage6c.csv`). Same outcome at 64 and
100 qubits, in three groups:
- **Same answer, Hadamard start faster (6 of 11 problems):** TFIM h = 1, 1.5, 2, 3 and Kitaev μ = 2 (Δ = 1 and 0.5).
  r_c = 0.99–1.00; the Hadamard start needs 9–125× fewer iterations at 64 qubits and 16–188× fewer at 100. On these
  problems the whole 150-iteration gain of Stage 2 is speed. (At 100 qubits 3/10 normal-start seeds on TFIM h = 1.5 and
  4/10 on h = 3 still end at a worse stationary point.)
- **Hadamard start better (3 problems):** Kitaev Δ = 0.5 μ = 0.5 (r_c = 50, 57), Kitaev Δ = 1 μ = 0.5 (574, 550) and
  Kitaev Δ = 0.5 μ = 1 (3.0, 2.2): the normal start ends at a worse stationary point (50 of 60 runs ≥ 2× worse than the
  same seed's Hadamard run). Kitaev Δ = 1 μ = 1 is partial (1.12, 1.44).
- **Normal start better (1 problem):** TFIM h = 0.5, r_c = 0.075 — the normal start ends 13× lower in all 10 seeds at
  both sizes (0.0072 % vs 0.095 % at 100 qubits), after 12,410 iterations against 196.
Catch-up rule: 7 catch up / 1 partial / 3 do not at both sizes (6A with default tolerances: 6/1/4 and 3/1/7; it had
put 1 and 4 of the same-answer problems in "does not catch up"). The prediction held (more cells catch up; the three
problems with worse stationary points were named in advance), except that on Kitaev Δ = 1 μ = 0.5 the normal start ends
worse in 8 and 10 of 10 seeds rather than in "some"; the TFIM h = 0.5 reversal was not predicted.
**The key pair at convergence:** TFIM h = 0.5 → normal start 13× better; its rotated twin Kitaev Δ = 1 μ = 0.5 → Hadamard
start 550× better; the best error is the same (0.007 %). The ladder-local start (Hadamard) is the faster one in all 22
cells (3.6–188×), and this ratio is larger at 100 than at 64 qubits on all 11 problems.

### Stage 6C extension — results (2026-10-08)
1100 runs at n = 8–32, no errors, none capped, all stationary (largest gradient norm over all 1540 tight-tolerance
runs 5.4e-6). Iterations to the tight stop (pooled median over problems and seeds):

| n | 8 | 12 | 16 | 20 | 32 | 64 | 100 |
|---|---|---|---|---|---|---|---|
| Hadamard start | 161 | 192 | 184 | 204 | 223 | 210 | 219 |
| normal start | 384 | 598 | 818 | 1,030 | 1,603 | 3,242 | 5,383 |

The Hadamard start is flat (log–log slope 0.07 over 16–100 qubits); the normal start grows in proportion to n
(slope 1.02, about 51 iterations per qubit). **By the growth rule (fixed after the 64/100-qubit results were known,
before these runs) the ratio s grows with n on 11 of 11 problems** (slopes 0.51–1.59, median 1.06; s = 0.8–52× at 16 qubits, 6.0–188× at 100) → headline. At 8–16 qubits the
normal start is the faster one in five cells (three of them Kitaev Δ = 0.5 μ = 0.5). s is a pure speed-up only where
both starts end at the same answer. On the sizes run after the rule was fixed (8–32 qubits) s alone rises on 9 of 11
problems and is flat on the two Kitaev μ = 2 chains (growth only at 64–100 qubits). s counts iterations to the
machine-precision stop: after 150 iterations every Hadamard run at n ≥ 12 is within 1.1× of its final error.
Catch-up verdicts (catch up / partial / not): 10/1/0 at 8 qubits, 9/2/0 at 12 and 16, 8/1/2 at 20 and 32, 7/1/3 at 64
and 100: the worse stationary points of the normal start appear with size (Kitaev μ = 0.5 from 20 qubits on, Kitaev
Δ = 0.5 μ = 1 from 64). Key pair: on TFIM h = 0.5 the normal start ends lower from 12 qubits on (4.5× at 12, 13× at 100);
on Kitaev Δ = 1 μ = 0.5 the starts agree up to 16 qubits and the Hadamard start ends 267–574× lower from 20 on.
Figure `report/figures/fig_iters.pdf`; gradient norms of every run in `results/stage6c*.csv` (`grad_norm`, `grad_max`).

**Independent check of the Stage-6C text (2026-10-08).** One reviewer recomputed every Stage-6C number in the report
from the CSVs without this repository's analysis code; all reproduced. Wording corrected after it: "same answer" holds
for medians (at 100 qubits 3/10 normal-start seeds on TFIM h = 1.5 end 24× higher and 4/10 on h = 3 end 2,700–12,300×
higher); the growth rule was fixed after the 64/100 results were known; the ladder-local start stops sooner in all 44
cells from 20 qubits on but only in 28 of 33 at 8–16 qubits; 38 of the 440 stops (101 of 1540) are line-search
terminations at machine precision that satisfy the gradient criterion.
