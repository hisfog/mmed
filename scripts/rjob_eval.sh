#!/usr/bin/env bash
# Evaluate a checkpoint on the H cluster (one GPU is enough).
#
#   bash scripts/rjob_eval.sh configs.vit_pathology_21ch /data/mmed/runs/<job>/best.pt [split]
#
# Writes report_<split>.json next to the checkpoint and prints the per-channel
# table to the job log. Same submission flags and the same caveat as
# rjob_train.sh: the in-pod half has not been verified end to end.

set -euo pipefail

CONFIG="${1:?config required}"
CKPT="${2:?checkpoint required (absolute path on /data)}"
SPLIT="${3:-test}"
JOB_NAME="${JOB_NAME:-mmed-eval-$(date +%m%d-%H%M)}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab/ml-base:22.04-pjlab-20251117}"
CHARGED_GROUP="${CHARGED_GROUP:-safeshared_gpu}"
NFS_EXPORT="${NFS_EXPORT:-10.68.114.38:/}"
PYTHON_IN_POD="${PYTHON_IN_POD:-/nfs/root/miniconda3/bin/python}"
MANIFEST="${MMED_MANIFEST:-/data/mmed/patches/manifest.csv}"
JOBS_DIR="${JOBS_DIR:-/data/mmed/jobs}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENTRY="${JOBS_DIR}/${JOB_NAME}.sh"
mkdir -p "${JOBS_DIR}"

cat > "${ENTRY}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
[ -e /data ] || [ -L /data ] || ln -s /nfs/data /data
cd /nfs${REPO_ROOT}
export PYTHONPATH=/nfs${REPO_ROOT}
export MMED_MANIFEST=${MANIFEST}
${PYTHON_IN_POD} scripts/evaluate.py --config ${CONFIG} \\
    --checkpoint ${CKPT} --split ${SPLIT} \\
    --out $(dirname "${CKPT}")/report_${SPLIT}.json
EOF
chmod +x "${ENTRY}"

rjob submit --name="${JOB_NAME}" \
    --gpu=1 --cpu=16 --memory=64000 -P 1 \
    --charged-group="${CHARGED_GROUP}" --private-machine=group \
    --use-file-store=true --file-store-nfs-path="${NFS_EXPORT}:/nfs" \
    --image="${IMAGE}" \
    -- bash "/nfs${ENTRY}"
