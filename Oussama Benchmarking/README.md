# QFT-VQE Benchmarking Against Published Baselines

**Author / maintainer of this benchmark module:** Oussama
**Parent project:** QFT-VQE - Benchmarking QFT-Sandwich circuit structure in VQE on 1D lattice Hamiltonians
**Last updated:** 2026-06-09

---

## 1. Overview

This module documents a reproducible benchmark that scores the QFT-assisted Variational Quantum Eigensolver (VQE) framework in this repository against a set of **published quantum VQE results** for 1D lattice Hamiltonians.

The benchmark is implemented as a self-contained Colab/Jupyter notebook (`qft_vqe_selfcontained_hpc.ipynb`). It defines the Hamiltonians, ansaetze, QFT compositions, optimizers, a resumable experiment runner, exact-diagonalization ground truth, and an analysis/comparison stage - with no external package imports beyond public PyPI dependencies.

> **Scope note.** Both this framework and every reference paper below use **quantum VQE**. The comparison is therefore quantum-vs-quantum. The classically computed exact ground-state energy (dense diagonalization for small systems, sparse Lanczos for larger ones) is used only as the shared *yardstick* that both sides measure their error against - it is not "the competing method".

---

## 2. Method summary

| Component | Choices implemented |
|---|---|
| Hamiltonians | TFIM, XXZ, Heisenberg XXX, XY, Tight-binding, Kitaev chain |
| Ansaetze | RealAmplitudes, EfficientSU2 (linear/circular), HEA, HVA |
| QFT compositions | none / before / after / sandwich (standard + approximate AQFT) |
| Optimizers | COBYLA, SPSA, L-BFGS-B, Adam, Powell, Nelder-Mead, GD, QNG |
| Ground truth | Exact diagonalization (dense for small n, sparse Lanczos above) |
| Reproducibility | Per-run RNG seeding; resumable CSV runner (skips completed runs) |

Each run records final VQE energy, exact energy, absolute error, relative error, circuit depth, two-qubit gate count, parameter count, wall-clock time, and a success flag.

---

## 3. What "comparison" means here

Different reference papers report **different accuracy metrics**. To keep the comparison fair (like-for-like), the benchmark computes the *same* metric that each paper reports, on our side:

| metric | definition |
|---|---|
| `rel_E` | relative ground-state energy error, `|E - E0| / |E0|` |
| `persite_E` | per-site absolute energy error, `|E - E0| / n_sites` |
| `fidelity` | state fidelity (paper metric); **not derivable** from an energy-only CSV |
| `exact` | qualitative target (exact recovery / system size only) |

Each target is tagged with a source flag:

- `src = paper` - the target is the qualitative claim stated by the paper.
- `src = proxy` - a **numeric tolerance chosen by us** because the paper's headline is qualitative. Proxy values are **not** numbers quoted by the authors.

---

## 4. Published references

| Hamiltonian | Reference | Paper type | Reported metric |
|---|---|---|---|
| TFIM | arXiv:2510.02428 | quantum VQE | exact GS recovery (gapped phase) |
| XY | arXiv:2410.21143 | quantum (1D XY on quantum computer) | exact (free-fermion equivalent) |
| Heisenberg XXX | arXiv:2509.13034 (Slice-wise VQE) | quantum VQE | fidelity |
| XXZ | arXiv:2511.16721 (Quasiparticle VQE) | quantum VQE | quasiparticle velocity vs Bethe ansatz |
| Tight-binding | arXiv:2510.08864 (Udalov 2025) | quantum VQE | per-site energy error |
| Fermi-Hubbard | arXiv:2408.00836 (Alvertis et al., Quantum 9, 1748, 2025) | quantum VQE | per-site energy error |
| Bose-Hubbard | arXiv:2406.09316 | quantum VQE | relative error |
| SSH | arXiv:2408.15179 | quantum VQE | system size (16 sites) |
| Kitaev | arXiv:2504.07499 | quantum VQE | system size (18 sites) |

> Several papers report their headline as a qualitative statement or via a figure/table rather than a single abstract-level number. Where this benchmark uses a numeric tolerance for such a paper, it is flagged `proxy` and should not be cited as the authors' stated threshold.

---

## 5. Results (QUICK validation run)

The results in [`results.md`](./results.md) come from the **`QUICK = True` validation configuration**: a single system size (n = 10), a single seed, 60 optimizer iterations, COBYLA only. This configuration exists to validate the pipeline end-to-end, **not** to produce competitive, publication-grade numbers.

### Headline outcome

- **Like-for-like quantitative targets reached: 1 of 3 scorable rows.**
- The single reached target (**TFIM**, rel_E approx 3.45e-3 vs a 5e-3 *proxy* tolerance) was reached against a tolerance **we** chose, not a paper-quoted value.
- **XXZ** and **Tight-binding** missed their targets in this run.
- **Heisenberg** could not be scored: the reference paper reports *fidelity*, which is not recoverable from an energy-only results CSV.
- **XY, Fermi-Hubbard, Bose-Hubbard, SSH, Kitaev** were not executed in the QUICK run and are left as configurable extensions.

### Honest interpretation

This benchmark does **not** demonstrate that the framework outperforms the published quantum results. It demonstrates that the pipeline runs correctly and that, in a minimal validation setting, the TFIM case lands within a reasonable tolerance of the exact ground state. A meaningful comparison requires the full sweep (`QUICK = False`: multiple seeds, more iterations, larger n, and the stronger ansaetze), after which this comparison cell should be re-run.

---

## 6. Reproducing the benchmark

1. Open `qft_vqe_selfcontained_hpc.ipynb`.
2. Run sections 1-3 (install + imports + registries).
3. For the validation run, leave `QUICK = True` in Section 2; for the full benchmark set `QUICK = False` (slower: minutes to tens of minutes per run at large n).
4. Run the sweep (Section 11) and the analysis (Section 12).
5. Run the **"Comparison against published baselines"** cell (also provided as `comparison_baselines.py`) to regenerate the table in [`results.md`](./results.md).

---

## 7. Files in this folder

- `README.md` - this document.
- `results.md` - the like-for-like comparison table from the QUICK validation run.
- `comparison_baselines.py` - the standalone comparison cell that reads the sweep results and scores them against the published baselines.
- `plots/` - rendered summary-plot images from the analysis stage (see Section 9).

---

## 8. Limitations

- Proxy tolerances are author-independent and chosen for convenience; treat `src = proxy` rows as indicative only.
- Fidelity-based targets are not scorable without saving the optimized statevector.
- QUICK-run numbers are single-seed and single-size; error bars are therefore absent (std = 0 by construction).
- Per-site comparisons assume `n_qubits == n_sites`, which holds for the spin and spinless-fermion models in this notebook but would need revisiting for models with internal/spin degrees of freedom.


---

## 9. Results plots

The following summary plots are produced by the analysis stage of the notebook (Section 12, "Summary plots"). They come from the same QUICK validation run as `results.md`, so they are diagnostic of the pipeline rather than publication-grade. Image files are stored in the `plots/` subfolder of this directory.

### 9.1 Mean relative error: ansatz x composition
Heatmap of mean relative error for each ansatz (HEA, HVA, RealAmplitudes) against each QFT composition (before, none, sandwich). Lower (darker) is better.

![Mean relative error: ansatz x composition](plots/01_ansatz_x_composition_heatmap.png)

### 9.2 Error scaling vs system size
Median relative error versus number of qubits, one line per composition (log y-axis).

![Error scaling vs system size](plots/02_error_scaling_vs_system_size.png)

### 9.3 Error distribution by ansatz
Boxplot of the relative-error distribution for each ansatz (clipped at 1.0).

![Error distribution by ansatz](plots/03_error_distribution_by_ansatz.png)

### 9.4 Mean relative error by optimizer
Bar chart comparing mean relative error per optimizer (QUIVER shown in red, COBYLA in blue).

![Mean relative error by optimizer](plots/04_mean_error_by_optimizer.png)

### 9.5 Mean relative error heatmaps (ansatz / optimizer / QFT technique)
Pairwise heatmaps of mean relative error across optimizer, ansatz, and QFT technique dimensions.

![Mean relative error heatmaps](plots/05_mean_error_heatmaps.png)

### 9.6 Optimizer x (ansatz x QFT) panels
Per-optimizer heatmaps (COBYLA and QUIVER) of mean relative error over ansatz x QFT technique.

![Optimizer ansatz x QFT panels](plots/06_optimizer_ansatz_x_qft_panels.png)

> Note: these images are screen captures of the notebook's rendered figure outputs for the QUICK run. Regenerate them at higher resolution by adding `fig.savefig(...)` to the plotting cells and re-running the full sweep (`QUICK = False`).
