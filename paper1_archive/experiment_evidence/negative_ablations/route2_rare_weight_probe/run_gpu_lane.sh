#!/usr/bin/env bash
set -u

GPU_ID="$1"
CORES="$2"
shift 2

PYTHON_BIN="/home/yby/mstc/envs/mstc-pids/bin/python"
REPO_ROOT="/tmp/orthrus-mstc-phase2-20261122"
RUNNER="${REPO_ROOT}/scripts/run_mstc_phase2_semantic.py"
PROBE_DIR="${REPO_ROOT}/analyses/route2_rare_weight_probe"
CFG_DIR="${PROBE_DIR}/configs"
LOG_DIR="${PROBE_DIR}/logs"
ART_ROOT="/tmp/route2_rare_weight_probe_artifacts"
CACHE_ROOT="/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/features_cache"

mkdir -p "${LOG_DIR}" "${ART_ROOT}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export OMP_WAIT_POLICY=PASSIVE
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

OVERALL_RC=0
for SPEC in "$@"; do
    RUN_NAME="${SPEC%%:*}"
    DATASET="${SPEC##*:}"
    OVERLAY="${CFG_DIR}/${RUN_NAME}.yml"
    OUT_DIR="${ART_ROOT}/${RUN_NAME}"
    LOG_FILE="${LOG_DIR}/${RUN_NAME}.log"

    echo "=== [GPU ${GPU_ID} cores=${CORES}] START ${RUN_NAME} (${DATASET}) at $(date '+%Y-%m-%d %H:%M:%S') ===" | tee -a "${LOG_FILE}"

    taskset -c "${CORES}" "${PYTHON_BIN}" "${RUNNER}" train \
        --dataset "${DATASET}" \
        --output "${OUT_DIR}" \
        --cache-root "${CACHE_ROOT}" \
        --overlay "${OVERLAY}" \
        --device cuda \
        --seed 0 >> "${LOG_FILE}" 2>&1
    RC=$?
    if [ "${RC}" -ne 0 ]; then
        echo "=== [GPU ${GPU_ID}] TRAIN FAILED ${RUN_NAME} rc=${RC} at $(date '+%Y-%m-%d %H:%M:%S') ===" | tee -a "${LOG_FILE}"
        OVERALL_RC=1
        continue
    fi

    echo "=== [GPU ${GPU_ID}] TRAIN OK ${RUN_NAME}, starting frozen evaluate at $(date '+%Y-%m-%d %H:%M:%S') ===" | tee -a "${LOG_FILE}"
    taskset -c "${CORES}" "${PYTHON_BIN}" "${RUNNER}" evaluate \
        --dataset "${DATASET}" \
        --frozen-run "${OUT_DIR}" \
        --output "${OUT_DIR}/test_eval" \
        --overlay "${OVERLAY}" \
        --device cuda \
        --batch-size 2048 >> "${LOG_FILE}" 2>&1
    RC=$?
    if [ "${RC}" -ne 0 ]; then
        echo "=== [GPU ${GPU_ID}] EVAL FAILED ${RUN_NAME} rc=${RC} at $(date '+%Y-%m-%d %H:%M:%S') ===" | tee -a "${LOG_FILE}"
        OVERALL_RC=1
        continue
    fi
    echo "=== [GPU ${GPU_ID}] DONE ${RUN_NAME} at $(date '+%Y-%m-%d %H:%M:%S') ===" | tee -a "${LOG_FILE}"
done

exit "${OVERALL_RC}"
