# Performance Notes

> **Update (2026-06):** L-BFGS-B now uses analytic adjoint gradients instead
> of scipy finite differences — at a fixed 300-evaluation budget this changed
> an 8q Heisenberg run from 70% to 5.8% relative error (see CHANGELOG Phase 2).
> Optimizer cost is now governed by `vqe.eval_budget` (objective evaluations),
> not iteration counts; per-run `n_circuit_evals`/`n_grad_evals` are recorded.
> Exact ground states are disk-cached (`results/exact_cache.json`), and 14–16q
> references use sparse Lanczos automatically. Timing tables below predate
> these changes; the device guidance still holds.

## Device Choice

| Device | Best for | Avoid when |
|---|---|---|
| `default.qubit` | < 15 qubits, any worker count | Large systems |
| `lightning.qubit` | 15+ qubits, large batches | Small systems, few jobs |
| `lightning.gpu` | 20+ qubits | Small systems |

### Why lightning.qubit is slower for small qubit counts

`lightning.qubit` uses a C++ backend that takes **~15–20s per worker process to import**
(shared libraries, cuQuantum init, etc.). With `ProcessPoolExecutor`, this cost is paid
once per worker and amortized over all jobs that worker handles.

For 4–12 qubit circuits:
- Each circuit evaluation takes ~0.7–3s
- Worker startup costs ~15–20s
- Break-even: ~10–20 jobs per worker before lightning.qubit wins

For the current benchmark (4–12q, 800–4500 jobs, 15 workers):
- `default.qubit` + `ThreadPoolExecutor` → fast startup, decent per-job speed
- `lightning.qubit` + `ProcessPoolExecutor` → slow startup (~60s), then same speed

**Recommendation: use `default.qubit` for all runs ≤ 12 qubits.**
Switch to `lightning.qubit` only when you add 16+ qubit experiments.

## Parallelism

### ThreadPoolExecutor vs ProcessPoolExecutor

| | ThreadPoolExecutor | ProcessPoolExecutor |
|---|---|---|
| Startup | Instant | ~15–20s per worker (PennyLane import) |
| `default.qubit` | Safe (pure Python/NumPy) | Overkill |
| `lightning.qubit` | **NOT safe** (C++ not thread-safe) | Safe (isolated processes) |
| `lightning.gpu` | **NOT safe** | Safe |

The runner uses `ProcessPoolExecutor` for all parallel execution. This is safe for all
devices. The startup cost only matters for small job counts.

### Worker count

- Default: `cpu_count - 1` (leaves one core for the OS)
- For `lightning.qubit` with small jobs: consider `--n-workers 4` to reduce startup overhead
- For HPC/SLURM: use `--hpc` flag (sequential, no subprocesses)

## Optimizer Speed

From benchmarks on this machine (Windows, 16 cores):

| Optimizer | Approx time / job (4q, default.qubit) | Notes |
|---|---|---|
| COBYLA | 0.7–1.5s | Fastest, gradient-free |
| L_BFGS_B | 1.5–5s | Slower but converges better |
| SPSA | ~1s × max_iter / 3 | Two circuit calls per step |

## Recommendations by Run Type

| Scenario | Config |
|---|---|
| Smoke test / debugging | `quick_test.yaml`, `default.qubit`, default workers |
| Full local benchmark (≤12q) | `full_benchmark.yaml`, `default.qubit`, default workers |
| HPC cluster (SLURM array) | any config, `--hpc` flag, one job per node |
| Future 16q+ experiments | `lightning.qubit`, `--n-workers 4`, `ProcessPoolExecutor` |
