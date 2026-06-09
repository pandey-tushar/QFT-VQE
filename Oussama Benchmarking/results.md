# Benchmark Results - QUICK Validation Run

**Configuration:** `QUICK = True` (n = 10, single seed, MAX_ITER = 60, optimizer = COBYLA).
**Generated:** 2026-06-09
**Ground truth:** exact diagonalization (dense at n = 10).

> This is a pipeline-validation run, not a competitive benchmark. See
> [`README.md`](./README.md) for methodology, caveats, and the distinction
> between `src = paper` and `src = proxy` tolerances.

---

## Like-for-like comparison table

For each Hamiltonian, "our_value" is computed with the **same metric the reference
paper reports** (relative energy error, per-site energy error, fidelity, or a
qualitative/system-size target). "our_value" is the best seed-averaged value over
all recorded configurations for that model.

| Model | Reference | Metric | src | Target (tol) | Our value | Seed std | Seeds | Config fail-rate | Status |
|---|---|---|---|---|---|---|---|---|---|
| TFIM | arXiv:2510.02428 | rel_E | proxy | 5e-3 | 3.453e-03 | 0.00e+00 | 1 | 98% | **REACHED** |
| XY | arXiv:2410.21143 | exact | paper | - | - | - | 0 | - | not run (configurable extension) |
| Heisenberg XXX | arXiv:2509.13034 (Slice-wise VQE) | fidelity | proxy | 1e-2 | - | - | 1 | - | metric unavailable (paper uses fidelity; CSV is energy-only) |
| XXZ | arXiv:2511.16721 (Quasiparticle VQE) | rel_E | proxy | 5e-3 | 5.328e-01 | 0.00e+00 | 1 | 100% | missed |
| Tight-binding | arXiv:2510.08864 (Udalov 2025) | persite_E | proxy | 1e-3 | 6.110e-03 | 0.00e+00 | 1 | 100% | missed |
| Fermi-Hubbard | arXiv:2408.00836 (Alvertis et al., Quantum'25) | persite_E | proxy | 1e-3 | - | - | 0 | - | not run (configurable extension) |
| Bose-Hubbard | arXiv:2406.09316 | rel_E | proxy | 1e-2 | - | - | 0 | - | not run (configurable extension) |
| SSH | arXiv:2408.15179 | exact | paper | - | - | - | 0 | - | not run (configurable extension) |
| Kitaev | arXiv:2504.07499 | exact | paper | - | 1.933e-02 | 0.00e+00 | 1 | - | ran (qualitative target) |

---

## Summary

- **Like-for-like quantitative targets REACHED: 1 / 3** scorable rows
  (same metric, seed-averaged best config within target tolerance).
- Reached: **TFIM** only, and only against a `proxy` tolerance (not a paper-quoted number).
- Missed: **XXZ**, **Tight-binding**.
- Not scorable: **Heisenberg XXX** (paper metric is fidelity; not derivable from an energy-only CSV).
- Not run in this QUICK config: **XY**, **Fermi-Hubbard**, **Bose-Hubbard**, **SSH**.

## Notes on fairness

- `src = proxy` tolerances were chosen by us because the corresponding paper's
  headline is qualitative; they are **not** numbers quoted by the authors and
  should not be cited as such.
- `fail-rate` is the fraction of all recorded configurations for that model whose
  metric exceeded the target tolerance (lower is better).
- Seed std is 0 by construction here because the QUICK run uses a single seed.
- A meaningful, competitive comparison requires the full sweep (`QUICK = False`)
  with multiple seeds, more iterations, larger system sizes, and the stronger
  ansaetze; this table should then be regenerated.
