#!/usr/bin/env bash
# Tile every patient directory under $RAW into $PATCHES (runs inside the GPU
# pod; the job-queue loop source's this file with set parameters or exports).
#
# Splits (slide-level, no patch leakage):
#   train: CRC01..CRC05      val: CRC06 CRC07      test: CRC08
# Extend SLIDES / adjust the split map as the download set grows.
set -euo pipefail

ROOT="${ROOT:-/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion}"
RAW="${RAW:-$ROOT/raw}"
PATCHES="${PATCHES:-$ROOT/patches}"
REPO="${REPO:-/root/code_dev/mmed}"
PATCH="${PATCH:-256}"
STRIDE="${STRIDE:-512}"
PY="${PY:-python3}"
SLIDES="${SLIDES:-CRC01 CRC02 CRC03 CRC04 CRC05 CRC06 CRC07 CRC08}"

split_of() {
  case "$1" in
    CRC01|CRC02|CRC03|CRC04|CRC05) echo train ;;
    CRC06|CRC07) echo val ;;
    CRC08) echo test ;;
    *) echo train ;;
  esac
}

mkdir -p "$PATCHES"
cd "$REPO"

for s in $SLIDES; do
  [ -d "$RAW/$s" ] || { echo "skip $s: no raw dir"; continue; }
  # all three inputs must be fully present (aws leaves .tmp names while copying)
  n=$(ls "$RAW/$s"/*-registered.ome.tif "$RAW/$s"/*-mask.ome.tif 2>/dev/null | wc -l)
  csv=$(ls "$RAW/$s"/*.csv 2>/dev/null | grep -v markers.csv | wc -l)
  [ "$n" -eq 2 ] && [ "$csv" -eq 1 ] || { echo "skip $s: incomplete"; continue; }
  if grep -q "$s" "$PATCHES/manifest.csv" 2>/dev/null; then
    echo "skip $s: already in manifest"; continue
  fi
  echo "=== tiling $s ($(split_of "$s")) $(date -u +%FT%TZ)"
  "$PY" scripts/orion_prepare.py --raw "$RAW/$s" --out "$PATCHES" \
      --split "$(split_of "$s")" --slide-id "$s" \
      --patch-size "$PATCH" --stride "$STRIDE" \
      --min-tissue 0.05 --min-activation 16
  echo "=== tiled $s $(date -u +%FT%TZ)"
  df -h "$PATCHES" | tail -1
done
echo "all slides tiled"
