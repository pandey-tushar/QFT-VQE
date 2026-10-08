# Checkpoint and resume instructions

Status 2026-10-07: Stage 2 complete (results restored from the snapshot; server and snapshot deleted). Stage 1 finishing its 20-qubit overlap runs.

Checkpoint taken 2026-10-06 22:48 UTC (15:48 PDT): Stage 1 had 732 / 1,210 runs,
Stage 2 had 213 / 1,100 runs. Both result files are append-only, and both runners skip
finished runs, so nothing done so far can be lost or repeated.


## Status 2026-10-07 (afternoon, UTC)

- Stage 3 (Check 2 at 32-100 qubits): **complete**, 330 rows in `results/stage3_check2_large.csv`;
  its server (169239383) was deleted after the results were copied.
- Stage 4 + Part A + Stage 5A run as a **queue** on the dev server **169241482** (`qftvqe-dev`,
  2.31.60.231, cx53). Queue file `~/hpc/queue.txt`, log `~/hpc/results/queue.log`.
  Safeguards: laptop watcher (`code/hetzner_watch.sh 2.31.60.231 169241482 queue ALL run_queue.sh`)
  copies the whole `~/hpc/results/` back and deletes the server when the queue says ALL DONE;
  the server-side fallback snapshots itself (label `project=qftvqe-dev`) and self-deletes if the
  laptop is asleep (20-min grace) or after 10 h at the latest.
- If the dev server is gone and `results/stage4_depth.csv` is missing or short, restore from the
  snapshot labelled `project=qftvqe-dev` (same steps as above, server type ccx33 or cx53) and
  copy `~/hpc/results/*`.

## What happens if the laptop is closed

| Part | Where | If the laptop sleeps |
|---|---|---|
| Stage 1 (8–20 qubits) | laptop | pauses, and continues by itself when the laptop wakes |
| Stage 2 (16–100 qubits) | Hetzner server 169117082 (49.13.90.235) | keeps running on the server |
| Server deletion | laptop watcher **or** server fallback | see below |

Server deletion, two independent safeguards:
1. **Laptop awake:** `code/hetzner_watch.sh` sees Stage 2 finish, copies
   `stage2_mps.csv` and `stage2.log` into `results/`, then deletes the server.
2. **Laptop asleep:** `code/server_finish.sh` (running on the server) waits for Stage 2 to
   finish (dead-man deadline 4 h after 22:48 UTC), gives the laptop 20 minutes, then saves the
   server disk as a **snapshot** described `qftvqe-stage2-results` (label `project=qftvqe-hpc`,
   with `rows` and `status` labels) and deletes the server. The snapshot costs a few cents per
   month until it is deleted.

## After waking the laptop

```bash
cd ~/projects/QFT-VQE/HPC_Experiment_2026-10-06
tail -2 results/stage1.log                  # Stage 1 progress ("ALL DONE" when finished)
TOK=$(cat ~/.config/classiq_hetzner)
curl -s -H "Authorization: Bearer $TOK" https://api.hetzner.cloud/v1/servers   # {"servers":[]} = nothing billing
```

**If Stage 1 is no longer running** (laptop was restarted) and the log has no "ALL DONE":
```bash
cd ~/projects/QFT-VQE/HPC_Experiment_2026-10-06/code
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 nohup caffeinate -is ~/qft-venv/bin/python -W ignore \
  stage1_statevector.py --workers 4 >> ../results/stage1.log 2>&1 < /dev/null &
```

**If the server still exists:** run the watcher again; it copies the results and deletes it.
```bash
code/hetzner_watch.sh 49.13.90.235 169117082
```

**If the server is gone but `results/stage2_mps.csv` has fewer than 1,100 rows**, the results
are in the snapshot:
```bash
TOK=$(cat ~/.config/classiq_hetzner)
curl -s -H "Authorization: Bearer $TOK" "https://api.hetzner.cloud/v1/images?type=snapshot&label_selector=project=qftvqe-hpc"
# note the image id, then create a small server from it:
curl -s -X POST -H "Authorization: Bearer $TOK" -H "Content-Type: application/json" \
  https://api.hetzner.cloud/v1/servers \
  -d '{"name":"qftvqe-restore","server_type":"cx22","location":"fsn1","image":<IMAGE_ID>,"ssh_keys":["mac"]}'
scp root@<NEW_IP>:~/hpc/results/{stage2_mps.csv,stage2.log} results/
curl -s -X DELETE -H "Authorization: Bearer $TOK" https://api.hetzner.cloud/v1/servers/<NEW_SERVER_ID>
curl -s -X DELETE -H "Authorization: Bearer $TOK" https://api.hetzner.cloud/v1/images/<IMAGE_ID>
curl -s -H "Authorization: Bearer $TOK" https://api.hetzner.cloud/v1/servers   # must be {"servers":[]}
```

## When both stages are complete

```bash
cd code && ~/qft-venv/bin/python analyze.py     # summary_table.csv, summary.json, figures
```

## Status 2026-10-08 — Stage 6C (Stage 6A with tight tolerances) running

- Server **169391395** (`qftvqe-s6c`, 2.31.60.231, cx53), started 13:33 UTC: `stage6c.py --workers 16`,
  440 runs, log `~/hpc/results/stage6c.log` ("ALL DONE" at the end).
- Laptop watcher: `code/hetzner_watch.sh 2.31.60.231 169391395 stage6c stage6c.csv stage6c.py 18 stage6c_x.jsonl`
  (log `results/hetzner_watch_s6c.log`) copies `stage6c.csv`, `stage6c.log`, `stage6c_x.jsonl`, then deletes the server.
- Server fallback: snapshot labelled `project=qftvqe-s6c`, then self-delete (20-min grace; 16 h deadline).
  To restore: create a cx53 server from that snapshot (steps above), copy `~/hpc/results/stage6c*`, delete server and snapshot.
- The runner skips finished runs, so a partial `stage6c.csv` can be resumed on a new server.

## Status 2026-10-08 (evening) — all runs complete
Stage 6C (440 runs) and its size extension (1100 runs) are done and copied to `results/`; both servers deleted, no
snapshots from this experiment, nothing billing. Analysis: `code/analyze_stage6c.py`; figures and numbers:
`report/make_figures_stage6c.py`.
