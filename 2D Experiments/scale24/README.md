# 3x4 Fermi-Hubbard scale-up (24 qubits)

Repeats the 2x3 reference-versus-basis test of the paper (Sec. "Hubbard at 24 qubits") on the periodic,
isotropic 3x4 lattice at half filling. Predictions: `PREREGISTRATION.md` (written 21 Dec 2026 before any 3x4 run,
first committed after the runs, so it is not a public pre-registration; see its notes and amendments).

| file | role |
|---|---|
| `hubbard_sector.py` | exact simulator in the (6 up, 6 down) particle-number sector, 924 x 924 amplitudes |
| `hva_torch.py` | the same energy and adjoint gradient in PyTorch (complex128), used on Kaggle T4 GPUs |
| `run_scale24.py` | gate checks and the 375 runs (5 arms x 5 U x 3 depths x 5 seeds, L-BFGS-B, at most 200 iterations) |
| `gate_2x3.py` | validates the sector engine against the dense 12-qubit code on 2x3 -> `results/gate_2x3_rerun.csv` |
| `analyze_scale24.py` | merges the Kaggle shards, evaluates the predictions -> `results/scale24_verdict.txt`, `scale24_summary.csv` |
| `paper_numbers_scale24.py OUTDIR` | writes the paper macros and table (`numbers_hub24.tex`, `table_hub24.tex`) |
| `rerun_capped.py` | reruns the runs that stopped at the 200-iteration cap with a higher limit (amendment 1) |
| `analyze_reruns.py` | checks the reruns (200-iteration reproduction) and re-evaluates the predictions with them -> `results/rerun_verdict.txt`, `rerun_summary.csv` |
| `kaggle/make_kernel.py`, `kaggle/make_rerun_kernel.py` | build the private Kaggle jobs; the code travels inside `job.py` as a tarball |
| `kaggle/<kernel>/job.py` | the exact job scripts that ran (probe, gpuA: U=1,2; gpuB: U=4,8; u0: U=0; rerun-g1,g2 on GPU and rerun-c1..c5 on CPU: amendment 1) |
| `results/kaggle/<kernel>/` | downloaded outputs: `runs.csv` (one row per run), `e0.json`, logs |

The engine files on disk are byte-identical to the copies bundled in the gpuA, gpuB and u0 jobs (the probe, a
single timing run outside the 375, used an earlier `run_scale24.py`).

Reproduce the analysis: `python analyze_scale24.py` and `python analyze_reruns.py`; the paper numbers:
`python paper_numbers_scale24.py ../../Paper_Submission_2026-10/shared/generated`.
