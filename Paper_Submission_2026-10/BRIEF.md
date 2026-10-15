# Brief for writing the combined paper (internal; for authors and helpers)

Authors (order as in the existing draft): Tushar Pandey, Oussama Turki. Affiliations: placeholders until the authors fill them.

## Sources (repository root: /Users/t/projects/QFT-VQE, branch hpc-experiment)

| What | Where |
|---|---|
| Small-scale study (Tushar's 4-page APS draft, reviewed twice): reference vs basis, 1D chains n=4–10, 2D Hubbard 2x3 (12 qubits), preliminary 2D spin 4x4 | `paper/main.tex`, `paper/main.pdf`, `paper/make_figures.py` (prints every quoted number), `paper/references.bib` |
| Large-scale study (HPC experiment, 8–100 qubits, 18-page report, three independent reviews) | `HPC_Experiment_2026-10-06/report/main.tex` and `Hadamard_start_scaling_report.pdf`; design, amendments and results log in `HPC_Experiment_2026-10-06/README.md` |
| Per-run data of the large-scale study | `HPC_Experiment_2026-10-06/results/*.csv` (stage1_statevector, stage2_mps, stage3_check2_large, stage4_*, stage5_ring*, stage6.csv, stage6c.csv, stage6c_small.csv) and `*summary*.json` |
| Data of the small-scale study | `results/start_error_1d.csv`, `results/init_small_raw.csv`, `results/full_benchmark_raw.csv`, `2D Experiments/results/phase1_hubbard.csv`, `2D Experiments/results/stateprep_hubbard.csv` |
| Archival history of the 29 benchmark experiments | `Complete_Experimental_Report_2026-09-21/` (PDF + tex), `FINDINGS.md` |
| Generated numbers (LaTeX macros) and tables used by the manuscripts | `Paper_Submission_2026-10/shared/generated/*.tex` (copied from the HPC report generators by `sync_inputs.sh`) |
| Figures | `Paper_Submission_2026-10/shared/figures/*.pdf` |
| Venue requirements | `Paper_Submission_2026-10/VENUES.md` |

## Established facts and caveats that every version must respect

1. The QFT, QFT†, the approximate QFT and phase-rescaled variants (e.g. EXP-029's AQFT2Frac) map |0…0⟩ to |+…+⟩, so "QFT before the ansatz" is exactly a Hadamard layer. NOT the benchmark package's gate-interpolated fractional QFT (`FracQFT-*-a05`, replaces H by H^0.5; `qft_vqe/circuits.py`). The HPC report's phrase "approximate, fractional and AQFT2Frac variants" is wrong about "fractional"; for RealAmplitudes (and EfficientSU2, whose first gate per qubit is RY) it equals shifting the first RY layer by π/2.
2. TFIM(h) and Kitaev(t=Δ=1, μ=h) are related by conjugation with H^{⊗n} (identical spectra); they are different VQE problems because the ansatz is not rotated.
3. The benchmark's ladder applies CNOT(1,2) first (both RealAmplitudes and EfficientSU2 in `qft_vqe/ansatze.py`). In the Z basis it is a running-parity (non-local) map; in the X basis it is the local map x_k → x_k ⊕ x_{k+1}. The reversed ladder (Qiskit's default) equals R·H^{⊗n}·C·H^{⊗n}·R exactly (R = mirror). Direct reversed-ladder runs exist only at n=12 (4 problems, 5 seeds, 150 iterations).
4. At a fixed budget of 150 L-BFGS-B iterations the Hadamard start wins every seed on 10 of 11 problems at 32–100 qubits (median gains 3.8–4,739×); TFIM h=0.5 is the exception.
5. SciPy L-BFGS-B default tolerances are not convergence (Stage 6A stops had |g| ~ 1e-3). With tight tolerances (Stage 6C, ftol 1e-15, gtol 1e-10, all 1,540 runs stationary, |g| ≤ 5.4e-6) at 64/100 qubits: on 6 of 11 problems the median errors agree (speed only, 8.5–188× fewer iterations; 7 of 60 normal-start seeds at 100 qubits still end worse); on 3 Kitaev problems the Hadamard start ends lower (2.2–574×); on TFIM h=0.5 the normal start ends 13× lower.
6. Iterations to the tight stop: flat for the Hadamard start (pooled median 161–223 from 8 to 100 qubits), about 51 per qubit for the normal start; the ratio grows with n on 11/11 problems by a rule fixed after the 64/100-qubit results were known and before the 8–32-qubit runs (on 8–32 alone: 9/11, flat on Kitaev μ=2).
7. From 20 qubits on the ladder-local (Hadamard) start stops sooner in all 44 cells; at 8–16 qubits in 28 of 33.
8. Start controls (150 iterations, fixed budget; most control runs hit the cap): wide U(−π,π) angles are worse in all 30 cells where the Hadamard start beats the normal start, with or without the Hadamard layer; a random first layer alone matches the Hadamard answer in about half the seeds on Kitaev μ=2; the pre-registered specificity rule is not met at any size. The |−⟩^{⊗n} start equals the |+⟩^{⊗n} start up to boundary sign flips (exact identity), so it is a consistency check, not a test.
9. Never read a reference/start effect off a wide-initialisation median: a uniform draw on [−π,π] discards the reference before the first step.
10. Rings: from 32 qubits on the fixed-budget pattern holds (TFIM h=0.5 again the exception); at 8 qubits it reverses. Depth L=2–6 (exact): the Hadamard start still wins; extra layers do not lower the error within 500 iterations except on one problem. Compression: Hadamard-start states are compressible; normal-start states are nearly incompressible at the start.
11. Both models are free-fermion chains, exactly solvable classically. No quantum-advantage claim. Noiseless simulation, one ansatz family, one optimiser (L-BFGS-B, the best of COBYLA/SPSA/L-BFGS-B in the earlier 3,769-run benchmark sweep).
12. The small-scale study (EfficientSU2, n=4,6, init [−0.1,0.1] rad) found the TFIM gain at h/J=3 and a reversal at h=1 in a preliminary 2D sweep; the large-scale study (RealAmplitudes, init U(−0.1π,0.1π)) finds fixed-budget gains for h=1–3 from 12 qubits on and none at h=0.5. Different ansatz, initialisation scale and sizes: report both and do not merge them into one claim without saying so.
13. Several analysis choices were made after seeing some results (catch-up thresholds after Check 2; growth rule after 64/100; "same answer" two-sided band). State them.
14. Independent verification was done by AI-agent reviewers (separate Claude sessions) recomputing every number from the result files; disclose in the acknowledgments or methods as the authors decide.
