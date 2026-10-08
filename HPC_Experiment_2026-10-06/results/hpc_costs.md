# Cloud cost of the HPC experiment (estimate)

Hetzner Cloud, gross hourly prices from the API on 2026-10-07; billed per started hour. Lifetimes from
the launch/deletion logs in this folder (`hetzner_watch*.log`, `server_finish.log`) and the session log.

| Server | Type (€/h) | Job | Lifetime | Billed | Cost |
|---|---|---|---|---|---|
| 169117082 `qftvqe-hpc` | ccx33 (0.264) | Stage 2 | 2026-10-06 22:31 → 23:2x UTC (self-deleted) | 1 h | €0.26 |
| snapshot 440475621 | 0.9 GB | Stage 2 results while the laptop slept | ~15 h | — | < €0.01 |
| 169232447 `qftvqe-restore` | ccx33 (0.264) | restore the snapshot | ~10 min | 1 h | €0.26 |
| 169239383 `qftvqe-s3` | ccx33 (0.264) | Stage 3 | 2026-10-07 15:2x → 16:46 UTC | 2 h | €0.53 |
| 169241482 `qftvqe-dev` | cx53 (0.056) | Stage 4, Part A, Stage 5A | 2026-10-07 15:44 → 21:58 UTC | 7 h | €0.39 |
| 169287340 `qftvqe-s6` | cx53 (0.056) | Stage 6 | 2026-10-07 23:06 → 2026-10-08 02:52 UTC (self-deleted) | 4 h | €0.22 |
| snapshot 440919946 | — | Stage 6 results while the laptop slept | ~8 h | — | < €0.01 |
| 169370780 `qftvqe-restore6` | cx53 (0.056) | restore the Stage-6 snapshot | ~10 min | 1 h | €0.06 |
| 169391395 `qftvqe-s6c` | cx53 (0.056) | Stage 6C (tight tolerances, 440 runs) | 2026-10-08 13:28 → 20:15 UTC | 7 h | €0.39 |
| 169442178 `qftvqe-s6cs` | cx53 (0.056) | Stage 6C size extension (n = 8–32, 1100 runs) | 2026-10-08 22:33 → 23:21 UTC | 1 h | €0.06 |
| **Total** | | | | | **≈ €2.2** |

The exact amount is on the Hetzner usage page (https://accounts.hetzner.com/usage). All servers and
snapshots were deleted; nothing from this experiment is billing.
