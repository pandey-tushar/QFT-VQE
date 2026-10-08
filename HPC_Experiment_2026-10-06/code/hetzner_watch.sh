#!/bin/bash
# Wait for Stage 2 on the Hetzner server, pull the results, then DELETE the server.
# Deletes only after the results file has been copied back. Hard cap: 6 hours.
IP=$1; ID=$2; JOB=${3:-stage2}; CSVNAME=${4:-stage2_mps.csv}; PAT=${5:-stage2_mps.py}; CAP_H=${6:-6}; EXTRA=${7:-}  # EXTRA: more files in results/
TOK=$(cat ~/.config/classiq_hetzner)
DEST=$(cd "$(dirname "$0")/../results" && pwd)
START=$(date +%s); gone=0
while true; do
  code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $TOK" "https://api.hetzner.cloud/v1/servers/$ID")
  if [ "$code" = "404" ]; then
    echo "$(date +%T) server $ID no longer exists: it snapshotted itself and self-deleted (laptop was asleep)."
    echo "Results are in the snapshot labelled project=qftvqe-hpc (see RESUME.md to retrieve)."
    exit 0
  fi
  out=$(ssh -o ConnectTimeout=15 -o BatchMode=yes root@$IP \
        "grep -c 'ALL DONE' ~/hpc/results/$JOB.log; pgrep -c -f '[${PAT:0:1}]${PAT:1}'; true" 2>/dev/null)
  if [ -n "$out" ]; then
    flag=$(echo "$out" | head -1); procs=$(echo "$out" | tail -1)
    [ "$flag" -ge 1 ] 2>/dev/null && { echo "$(date +%T) job finished"; break; }
    if [ "$procs" -eq 0 ] 2>/dev/null; then gone=$((gone+1)); [ $gone -ge 2 ] && { echo "$(date +%T) job stopped without ALL DONE"; break; }; else gone=0; fi
  fi
  [ $(( $(date +%s) - START )) -gt $(( CAP_H * 3600 )) ] && { echo "$(date +%T) ${CAP_H}-hour cap reached"; break; }
  sleep 120
done
for i in 1 2 3; do
  if [ "$CSVNAME" = "ALL" ]; then        # pull the whole results directory
    scp -q -r "root@$IP:~/hpc/results/*" "$DEST/" && break
  else
    scp -q root@$IP:~/hpc/results/$CSVNAME root@$IP:~/hpc/results/$JOB.log $(for f in $EXTRA; do echo root@$IP:~/hpc/results/$f; done) "$DEST/" && break
  fi
  sleep 20
done
CHECK=$CSVNAME; [ "$CHECK" = "ALL" ] && CHECK=stage4_depth.csv
rows=$(( $(wc -l < "$DEST/$CHECK" 2>/dev/null || echo 1) - 1 ))
echo "$(date +%T) pulled $rows result rows to $DEST"
if [ "$rows" -gt 0 ]; then
  curl -s -o /dev/null -w "$(date +%T) DELETE server $ID -> HTTP %{http_code}\n" -X DELETE \
       -H "Authorization: Bearer $TOK" "https://api.hetzner.cloud/v1/servers/$ID"
else
  echo "$(date +%T) PULL FAILED - server NOT deleted, still billing"
fi
curl -s -H "Authorization: Bearer $TOK" https://api.hetzner.cloud/v1/servers | \
  python3 -c "import json,sys; print('servers still on account:', [(s['id'],s['name']) for s in json.load(sys.stdin)['servers']])"
