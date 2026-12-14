#!/usr/bin/env bash
# Submit a training run to the H cluster via rjob.
#
#   bash scripts/rjob_train.sh configs.vit_pathology_21ch 4
#
# What has and has not been checked (2026-12-07):
#   * The `rjob submit` flags below are the ones a real submission from this
#     workspace accepted and scheduled onto an H200 node.
#   * The in-pod half -- running the workspace's Python from NFS and torch
#     seeing the GPU -- has NOT been verified end to end. Run a 1-GPU job with a
#     short config first and read its log before trusting a long run.
#
# How the pod sees files: rjob has no `exec`, and the pod cannot see /tmp, so
# the command must be a script on shared storage. The workspace exports its
# root as NFS; mounted at /nfs, so /root/x here is /nfs/root/x in the pod and
# /data/x is /nfs/data/x. The entry script recreates /data as a symlink so the
# absolute paths in a manifest resolve identically on both sides.
#
# rjob facts worth knowing: --memory is in MiB (not "400Gi"); normal tasks only
# support restart policy Never; -P is the replica count, not a priority.

set -euo pipefail

CONFIG="${1:-configs.vit_pathology_21ch}"
NGPU="${2:-1}"
JOB_NAME="${JOB_NAME:-mmed-$(echo "${CONFIG##*.}" | tr '_' '-')}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab/ml-base:22.04-pjlab-20251117}"
CHARGED_GROUP="${CHARGED_GROUP:-safeshared_gpu}"
NFS_EXPORT="${NFS_EXPORT:-10.68.114.38:/}"
PYTHON_IN_POD="${PYTHON_IN_POD:-/nfs/root/miniconda3/bin/python}"
MANIFEST="${MMED_MANIFEST:-/data/mmed/patches/manifest.csv}"
OUT_DIR="${OUT_DIR:-/data/mmed/runs/${JOB_NAME}}"
JOBS_DIR="${JOBS_DIR:-/data/mmed/jobs}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENTRY="${JOBS_DIR}/${JOB_NAME}.sh"
mkdir -p "${JOBS_DIR}" "${OUT_DIR}"

if [[ "${NGPU}" -gt 1 ]]; then
    LAUNCH="\"\$PY\" -m torch.distributed.run --standalone --nproc_per_node=${NGPU}"
else
    LAUNCH="\"\$PY\""
fi

cat > "${ENTRY}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
[ -e /data ] || [ -L /data ] || ln -s /nfs/data /data
PY=${PYTHON_IN_POD}
cd /nfs${REPO_ROOT}
export PYTHONPATH=/nfs${REPO_ROOT}
export MMED_MANIFEST=${MANIFEST}
export OMP_NUM_THREADS=8
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
"\$PY" -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())'
${LAUNCH} scripts/train.py --config ${CONFIG} \\
    --override output_dir=${OUT_DIR} ${EXTRA_OVERRIDES:-}
EOF
chmod +x "${ENTRY}"

echo "config  : ${CONFIG}"
echo "gpus    : ${NGPU}"
echo "out dir : ${OUT_DIR}   (re-running the same command resumes from last.pt)"
echo "entry   : ${ENTRY}"

rjob submit --name="${JOB_NAME}" \
    --gpu="${NGPU}" --cpu="$((16 * NGPU))" --memory="$((64000 * NGPU))" -P 1 \
    --charged-group="${CHARGED_GROUP}" --private-machine=group \
    --use-file-store=true --file-store-nfs-path="${NFS_EXPORT}:/nfs" \
    --image="${IMAGE}" \
    -- bash "/nfs${ENTRY}"

echo
echo "follow it with:  rjob get <name>   /   rjob logs job <name>"
echo "a pod is billed until it exits or is deleted:  rjob delete <name>"
