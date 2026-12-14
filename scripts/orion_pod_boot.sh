#!/usr/bin/env bash
# Boot script injected inline into the rjob command (base64). No files needed
# from any shared filesystem to start.
set -x

echo "=== mmed pod diagnostics ==="
hostname
nvidia-smi -L 2>&1 | head -4
for py in python3 python; do
  command -v "$py" >/dev/null && "$py" -V
done

echo "--- filesystem views ---"
ls /nfs 2>&1 | head
ls /nfs/data 2>&1 | head
ls /nfs/mnt 2>&1 | head
ls /nfs/mnt/shared-storage-gpfs2 2>&1 | head
ls /mnt 2>&1 | head
ls /mnt/shared-storage-gpfs2 2>&1 | head
mount 2>/dev/null | grep -Ei 'nfs|gpfs|shared|kubebrain' | head -20
df -h 2>/dev/null | head -20

echo "--- python stacks ---"
for py in python3 /root/miniconda3/bin/python /nfs/root/miniconda3/bin/python; do
  [ -x "$py" ] || continue
  echo "### $py"
  "$py" - <<'PY' 2>&1 | tail -8
import sys
print("python", sys.version.split()[0])
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          "devices", torch.cuda.device_count())
except Exception as e:
    print("torch missing:", e)
for m in ("numpy", "pandas", "PIL", "tifffile", "imagecodecs", "zarr", "transformers"):
    try:
        mod = __import__(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING")
PY
done

echo "--- GPFS visibility ---"
D=/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion
if [ -d "$D" ]; then
  echo "GPFS_VISIBLE"
  if echo pod-ok > "$D/pod-marker.txt" 2>/dev/null; then
    echo "GPFS_WRITABLE"
    rm -f "$D/pod-marker.txt"
  else
    echo "GPFS_READONLY"
  fi
  ls "$D" 2>&1 | head
  ls "$D/raw" 2>&1 | head
else
  echo "GPFS_NOT_VISIBLE"
fi

echo "--- repo at lav1 paths? ---"
ls -d /nfs/root/code_dev/mmed 2>&1
ls /nfs/data 2>&1 | head -5

echo "--- network egress ---"
timeout 10 curl -sI --noproxy '*' https://lin-2023-orion-crc.s3.amazonaws.com/data/CRC01/markers.csv 2>&1 | head -1
timeout 10 curl -sI https://lin-2023-orion-crc.s3.amazonaws.com/data/CRC01/markers.csv 2>&1 | head -1

echo "=== diagnostics done; entering job loop ==="
Q="$D/jobs/queue"
if [ -d "$D" ]; then
  mkdir -p "$D/jobs/queue" "$D/jobs/done" "$D/jobs/logs" "$D/jobs/status" 2>/dev/null
  echo "ready $(date -u +%FT%TZ)" > "$D/jobs/status/pod.status" 2>/dev/null
  idle=0
  while [ "$idle" -lt 180 ]; do   # ~6 h idle -> exit
    f=$(ls "$D/jobs/queue/"*.sh 2>/dev/null | head -1)
    if [ -n "$f" ]; then
      idle=0
      b=$(basename "$f")
      echo "running $b $(date -u +%FT%TZ)" > "$D/jobs/status/pod.status"
      bash "$f" > "$D/jobs/logs/$b.log" 2>&1
      rc=$?
      echo "rc=$rc $b $(date -u +%FT%TZ)" >> "$D/jobs/status/pod.status"
      mv "$f" "$D/jobs/done/$b"
    else
      idle=$((idle + 2))
      sleep 120
    fi
  done
  echo "idle exit $(date -u +%FT%TZ)" >> "$D/jobs/status/pod.status"
fi
