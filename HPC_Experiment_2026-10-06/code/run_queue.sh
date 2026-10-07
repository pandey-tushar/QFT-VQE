#!/bin/bash
# Runs ON the server: execute the commands in ~/hpc/queue.txt one at a time (lines may be
# appended while it runs). Writes "ALL DONE" to ~/hpc/results/queue.log when the queue is empty.
cd ~/hpc/code
Q=~/hpc/queue.txt; LOG=~/hpc/results/queue.log
while true; do
  line=$(head -1 "$Q" 2>/dev/null)
  [ -z "$line" ] && break
  sed -i '1d' "$Q"
  echo "$(date -u +%FT%TZ) START $line" >> "$LOG"
  bash -c "$line"
  echo "$(date -u +%FT%TZ) END (exit $?) $line" >> "$LOG"
done
echo "$(date -u +%FT%TZ) ALL DONE" >> "$LOG"
