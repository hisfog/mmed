#!/usr/bin/env bash
# GPU-pod training entry for the Orion-CRC experiment.
# Runs AFTER the pod has mounted the GPFS at /mnt/shared-storage-gpfs2 and the
# NFS file-store at /nfs. Exercises exactly the pieces that matter: torch env,
# GPFS data visibility, then a real training run that auto-resumes.
set -x

TS() { date -u +%FT%TZ; }

echo "=== mmed-orion train pod boot $(TS) ==="
hostname
nvidia-smi -L 2>&1 | head -4

PY=/nfs/root/miniconda3/bin/python
if [ -x "$PY" ]; then
  "$PY" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
PY
else
  echo "NO_TORCH_PY: $PY missing"
fi

ROOT=/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion
if [ ! -f "$ROOT/patches/manifest.csv" ]; then
  echo "GPFS_NOT_VISIBLE"
  ls -la /mnt 2>&1 | head
  ls -la /mnt/shared-storage-gpfs2 2>&1 | head
  exit 1
fi
echo "GPFS_OK $(TS)"
ls "$ROOT"
awk -F, 'NR>1{n[$3]++} END{for(k in n) printf "%s=%d ", k, n[k]; print ""}' "$ROOT/patches/manifest.csv"

REPO="$ROOT/code/mmed"
RUN="$ROOT/runs/orion_nested_unet_19ch"
export MMED_MANIFEST="$ROOT/patches/manifest.csv"
export OMP_NUM_THREADS=8
mkdir -p "$RUN"
cd "$REPO" || exit 2
git_status=$(git rev-parse --short HEAD 2>/dev/null || echo none)
echo "repo $REPO git=$git_status $(TS)"
ls scripts/orion_pod_train_entry.sh >/dev/null 2>&1 || echo "WARN: entry script not found in repo"

# --- training (auto-resumes from $RUN/last.pt) ---------------------------
"$PY" -m torch.distributed.run --nproc_per_node=8 \
  scripts/train.py \
  --config configs.orion_nested_unet_19ch \
  --override "output_dir=$RUN" \
  --override "data.num_workers=8" \
  2>&1 | tee "$RUN/train.console.log"

rc=${PIPESTATUS[0]}
echo "train exit rc=$rc $(TS)"

# Curves next to the run, so they can be copied to /data/jupyter for viewing.
"$PY" scripts/plot_history.py --run "$RUN" --log "$RUN/train.console.log" \
  --out "$RUN/loss.png" 2>&1 || true
echo "=== done $(TS) rc=$rc ==="
exit "$rc"