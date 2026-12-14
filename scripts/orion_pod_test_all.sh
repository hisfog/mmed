#!/usr/bin/env bash
# Run every wired base-model config as a short 8-GPU DDP validation and write a
# one-line report per scheme to GPFS runs/podtest/report.csv.
set -uo pipefail

PY=/nfs/root/miniconda3/bin/python
OLD_BASE=/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion

# --- locate mmed-orion root (GPFS mount may land at a different base) ---
ROOT=""
for c in "$OLD_BASE" /mnt/shared-storage-gpfs2/wangyouhong/wangyouhong/mmed-orion; do
  if [ -f "$c/code/mmed/scripts/train.py" ]; then ROOT="$c"; break; fi
done
if [ -z "$ROOT" ]; then
  ROOT=$(find /mnt -maxdepth 8 -type d -name "mmed-orion" \
         -exec test -f "{}/code/mmed/scripts/train.py" \; -print 2>/dev/null | head -1)
fi
if [ -z "$ROOT" ]; then
  echo "FATAL: mmed-orion repo not visible under /mnt (GPFS mount wrong/missing)" >&2
  echo "=== mount ===" >&2; mount 2>/dev/null | grep -iE "gpfs|shared-storage|nfs" || true
  echo "=== /mnt tree (depth 3) ===" >&2; find /mnt -maxdepth 3 2>/dev/null | head -60
  echo "=== /nfs tree (depth 2) ===" >&2; find /nfs -maxdepth 2 2>/dev/null | head -40
  exit 1
fi
echo "mmed-orion ROOT=$ROOT"

export MMED_MANIFEST="$ROOT/patches/smoke_manifest.csv"
if [ "$ROOT" != "$OLD_BASE" ]; then
  echo "remapping manifest paths $OLD_BASE -> $ROOT"
  "$PY" "$ROOT/code/mmed/scripts/orion_remap_manifest.py" \
    "$ROOT/patches/smoke_manifest.csv" "$ROOT/patches/smoke_manifest_pod.csv" \
    --from "$OLD_BASE" --to "$ROOT"
  export MMED_MANIFEST="$ROOT/patches/smoke_manifest_pod.csv"
fi
# model weight paths follow the located ROOT
export SD_VAE_PATH="$ROOT/models/stabilityai__sd-vae-ft-mse"
export SDXL_UNET_PATH="$ROOT/models/stabilityai__sdxl-base-1.0"

cd "$ROOT/code/mmed" || exit 1
OUT="$ROOT/runs/podtest"
REC="$OUT/report.csv"
mkdir -p "$OUT"

echo "=== pod test all $(date -u +%FT%TZ) ==="
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.device_count())"
DIFFUSERS=1
"$PY" -c "import diffusers" 2>/dev/null || DIFFUSERS=0
if [ "$DIFFUSERS" -eq 0 ]; then
  echo "diffusers missing -> attempting pip install (proxy, 300s timeout)"
  timeout 300 "$PY" -m pip install -q diffusers 2>&1 | tail -4 || true
  "$PY" -c "import diffusers" 2>/dev/null && DIFFUSERS=1
fi
echo "diffusers=$DIFFUSERS"

echo "name,rc,loss,notes" > "$REC"

run() {
  local name="$1" cfg="$2"; shift 2
  local extra=("$@")
  local out="$OUT/$name"
  echo "=== $name $(date -u +%T)"
  rm -rf "$out"; mkdir -p "$out"
  local ovs="--override output_dir=$out --override train.epochs=1 --override data.batch_size=4 --override data.eval_batch_size=4 --override data.num_workers=6"
  for o in "${extra[@]}"; do ovs="$ovs --override $o"; done
  "$PY" -m torch.distributed.run --nproc_per_node=8 scripts/train.py --config "$cfg" $ovs > "$out/console.log" 2>&1
  local rc=$?
  local loss
  loss=$("$PY" -c "import json;h=json.load(open('$out/history.json'));print(round(h[-1]['loss'],4))" 2>/dev/null || echo NA)
  echo "$name,$rc,$loss," >> "$REC"
  echo "  rc=$rc loss=$loss"
}

run nested_unet configs.orion_nested_unet_19ch \
    "model.unet_base_channels=32"
run vit_dinov2 configs.orion_vit_19ch \
    "model.encoder=hf:$ROOT/models/facebook__dinov2-large"
run flow_pixel configs.orion_flow_pixel_19ch \
    "model.flow_representation=channels"
run flow_dit_pixel configs.orion_flow_pixel_dit_19ch \
    "model.flow_dit_hidden=384" "model.flow_dit_depth=6" "model.flow_dit_patch=8"

if [ "$DIFFUSERS" -eq 1 ]; then
  run flow_vae configs.orion_flow_vae_19ch
  run flow_dit_vae configs.orion_flow_vae_dit_19ch \
      "model.flow_dit_hidden=384" "model.flow_dit_depth=6" "model.flow_dit_patch=2"
  run sd2_s1_loop configs.orion_sd2_markerwise_19ch \
      "data.batch_size=1" "data.eval_batch_size=1" "model.flow_stage=1" "model.flow_marker_batch=false"
  run sd2_s1_batch configs.orion_sd2_markerwise_19ch \
      "data.batch_size=1" "data.eval_batch_size=1" "model.flow_stage=1" "model.flow_marker_batch=true"
  run sd2_s2_singlestep configs.orion_sd2_markerwise_19ch \
      "data.batch_size=1" "data.eval_batch_size=1" "model.flow_stage=2"
  run sdxl_s1 configs.orion_sdxl_markerwise_19ch \
      "data.batch_size=1" "data.eval_batch_size=1" "model.flow_stage=1" "model.flow_marker_batch=true"
  run sdxl_s2_singlestep configs.orion_sdxl_markerwise_19ch \
      "data.batch_size=1" "data.eval_batch_size=1" "model.flow_stage=2"
else
  echo "diffusers_missing,1,NA,skipped vae/markerwise schemes" >> "$REC"
fi

echo "=== ALL DONE $(date -u +%FT%TZ) ==="
cat "$REC"
chmod -R a+rX "$OUT" 2>/dev/null || true