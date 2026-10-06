# HPC Experiment — does the Hadamard start survive at larger sizes? (2026-10-06)

## Why this experiment

Across the 29 experiments catalogued in `Complete_Experimental_Report_2026-09-21/`, the only
reliable gain over "no transform" was **QFT/AQFT applied *before* the ansatz** on **TFIM** and
**KitaevChain** with a small initialisation (EXP-029, EXP-010). Four facts, all verified
before this experiment was designed, explain what that gain really is:

1. **QFT-Before is a Hadamard layer.** Acting on |0…0⟩, every controlled phase in the QFT
   circuit sees a control in |0⟩, so QFT|0…0⟩ = |+…+⟩ for the standard, approximate,
   fractional and AQFT2Frac variants. In the EXP-029 data the five "before" variants give
   **identical final energies to every printed digit**.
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
| `figures/` | F1 error vs qubits, F2 gain vs qubits |

## Results

*(filled in after both stages finished — see below)*
