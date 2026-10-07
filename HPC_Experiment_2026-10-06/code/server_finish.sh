#!/bin/bash
# Runs ON the Hetzner server. Fallback for when the laptop is asleep:
# usage: server_finish.sh <server-id> <job-name> <label>   (job-name e.g. stage3: uses
#        ~/hpc/results/<job-name>.log, the CSV named in it, and the python pattern <job-name>)
# after the job ends (or a 4-hour dead-man deadline), wait 20 min for the laptop watcher
# to pull results and delete the server; if the server is still alive, snapshot the disk
# (results included) and delete the server. API token arrives via the ssh environment (LC_HTOKEN) into the process
# environment only (never written to disk).
T=$LC_HTOKEN; unset LC_HTOKEN; echo "token received: ${#T} characters"
ID=$1; JOB=${2:-stage2}; LABEL=${3:-qftvqe-hpc}
LOG=~/hpc/results/$JOB.log; CSV=$(ls -t ~/hpc/results/*.csv | head -1); PAT=${JOB_PATTERN:-stage2_mps.py}
DEADLINE=$(( $(date +%s) + ${DEADLINE_H:-4}*3600 )); gone=0; status=done
while true; do
  grep -q "ALL DONE" $LOG && break
  if [ "$(pgrep -c -f "[${PAT:0:1}]${PAT:1}")" -eq 0 ]; then gone=$((gone+1)); [ $gone -ge 2 ] && { status=stopped; break; }; else gone=0; fi
  [ $(date +%s) -gt $DEADLINE ] && { status=deadman; break; }
  sleep 60
done
echo "$(date -u +%FT%TZ) job $status; grace period" ; sleep 1200
rows=$(( $(wc -l < $CSV) - 1 )); sync
echo "$(date -u +%FT%TZ) laptop did not collect; snapshot ($rows rows) then delete"
act=$(curl -s -X POST -H "Authorization: Bearer $T" -H "Content-Type: application/json" \
  "https://api.hetzner.cloud/v1/servers/$ID/actions/create_image" \
  -d "{\"type\":\"snapshot\",\"description\":\"$LABEL-results\",\"labels\":{\"project\":\"$LABEL\",\"rows\":\"$rows\",\"status\":\"$status\"}}" \
  | python3 -c "import json,sys; print(json.load(sys.stdin)['action']['id'])")
for i in $(seq 1 90); do
  st=$(curl -s -H "Authorization: Bearer $T" "https://api.hetzner.cloud/v1/actions/$act" | python3 -c "import json,sys; print(json.load(sys.stdin)['action']['status'])")
  [ "$st" != "running" ] && break; sleep 20
done
echo "$(date -u +%FT%TZ) snapshot action $act: $st; deleting server"
curl -s -X DELETE -H "Authorization: Bearer $T" "https://api.hetzner.cloud/v1/servers/$ID"
