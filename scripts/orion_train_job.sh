#!/usr/bin/env bash
# Train on Orion patches inside a GPU pod. Safe to run repeatedly: it resumes
# from $RUN/last.pt if present.
#
#   ROOT=/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion \
#   REPO=/root/code_dev/mmed GPUS=8 bash scripts/orion_train_job.sh nested
#
# Variants: nested (NestedUNet baseline) | vit (DINOv2-large encoder).
set -euo pipefail

VARIANT="${1:-nested}"
ROOT="${ROOT:-/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion}"
REPO="${REPO:-/root/code_dev/mmed}"
GPUS="${GPUS:-1}"
EPOCHS="${EPOCHS:-}"
EXTRA="${EXTRA:-}"

case "$VARIANT" in
  nested)
    CFG=configs.orion_nested_unet_19ch
    DEF_RUN="$ROOT/runs/orion_nested_unet_19ch"
    ;;
  vit)
    CFG=configs.orion_vit_19ch
    DEF_RUN="$ROOT/runs/orion_vit_19ch"
    ;;
  *) echo "unknown variant $VARIANT" >&2; exit 2 ;;
esac
RUN="${RUN:-$DEF_RUN}"

export MMED_MANIFEST="${MMED_MANIFEST:-$ROOT/patches/manifest.csv}"
mkdir -p "$RUN"
cd "$REPO"

echo "=== $VARIANT  manifest=$MMED_MANIFEST  run=$RUN  gpus=$GPUS  $(date -u +%FT%TZ)"
[ -f "$MMED_MANIFEST" ] || { echo "manifest missing"; exit 3; }

ARGS=(--config "$CFG" --override "output_dir=$RUN" --override "data.num_workers=${WORKERS:-12}")
[ -n "$EPOCHS" ] && ARGS+=(--override "train.epochs=$EPOCHS")
if [ -f "$RUN/last.pt" ]; then
  ARGS+=(--resume)
  echo "resuming from $RUN/last.pt"
fi
[ -n "$EXTRA" ] && read -r -a EXTRA_ARR <<< "$EXTRA" && ARGS+=("${EXTRA_ARR[@]}")

if [ "$GPUS" -gt 1 ]; then
  torchrun --nproc_per_node="$GPUS" scripts/train.py "${ARGS[@]}"
else
  python3 scripts/train.py "${ARGS[@]}"
fi

# Curves next to the run, so they can be copied to /data/jupyter for viewing.
python3 scripts/plot_history.py --run "$RUN" --out "$RUN/loss.png" || true
echo "=== done $(date -u +%FT%TZ)"
