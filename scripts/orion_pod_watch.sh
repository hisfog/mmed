#!/usr/bin/env bash
# Improved rjob pod watcher: early boot gate, per-scheme progress, hang detection,
# terminal report. Usage: orion_pod_watch.sh <job_name> <showname> [report.csv]
set -uo pipefail
JOB="${1:?job name}"; SHOW="${2:?showname}"
REP="${3:-/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion/runs/podtest/report.csv}"
saw_running=0; prev_n=-1; stuck=0
for i in $(seq 1 480); do   # up to 8h
  st=$(rjob list 2>/dev/null | grep "showname=$SHOW" | grep -oE 'Inqueue|STARTING|Running|Stopped|Succeeded|Failed' | head -1)
  n=0; [ -f "$REP" ] && n=$(wc -l < "$REP")
  echo "[watch $(date +%H:%M:%S)] state=${st:-?} rows=$n stuck=$stuck"
  if [ "$st" = "Running" ]; then
    if [ "$saw_running" = "0" ]; then
      saw_running=1
      echo "=== EARLY BOOT LOG (first 60) ==="
      rjob logs job "$JOB" -n 60 2>/dev/null | tail -60
    fi
    if [ "$n" = "$prev_n" ]; then stuck=$((stuck+1)); else stuck=0; fi
    prev_n=$n
    if [ "$stuck" -ge 20 ]; then echo "=== STUCK ~20min no report progress ==="; break; fi
  else
    stuck=0
  fi
  case "$st" in Stopped|Succeeded|Failed) break;; esac
  sleep 60
done
echo "=== FINAL REPORT ($(date +%H:%M:%S)) ==="
cat "$REP" 2>/dev/null || echo "(no report.csv)"
echo "=== POD LOG TAIL (60) ==="
rjob logs job "$JOB" -n 60 2>/dev/null | tail -60