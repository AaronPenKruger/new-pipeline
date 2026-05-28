#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DATA_ROOT="/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project"
CONDA_ENV="icecube"
ACCOUNT="phy260012p"

RESULTS_DIR="${DATA_ROOT}/Sims/Capel_wide_200k_embedding_pretrain_nside128_paperfaithful_recalltuned"
SIM_DIR="${DATA_ROOT}/Sims/Capel_wide_200k"
ANALYSIS_DIR="${RESULTS_DIR}/bridges_validation_analysis"

DEVICE="cuda"
N_VAL_EVAL="none"
EVAL_BATCH_SIZE="8"
NUM_WORKERS="4"
PROGRESS_EVERY="50"
THRESHOLD_MIN="0.05"
THRESHOLD_MAX="0.95"
THRESHOLD_STEPS="37"
SOURCE_MIN_SEPARATION_DEG="auto"
SOURCE_MATCH_RADIUS_DEG="auto"

PARTITION="GPU-shared"
TIME_LIMIT="12:00:00"
NTASKS_PER_NODE="1"
CPUS_PER_TASK="8"
GPU_REQUEST="h100-80:1"

SBATCH_SCRIPT="${PROJECT_ROOT}/notebooks/07_validate_pretrain_deephpx_results_bridges2.sbatch"
PYTHON_SCRIPT="${PROJECT_ROOT}/notebooks/07_validate_pretrain_deephpx_results.py"
LOG_DIR="${PROJECT_ROOT}/notebooks"

if [[ ! -f "${SBATCH_SCRIPT}" ]]; then
  echo "Missing sbatch script: ${SBATCH_SCRIPT}" >&2
  exit 1
fi

if [[ ! -f "${PYTHON_SCRIPT}" ]]; then
  echo "Missing Python driver: ${PYTHON_SCRIPT}" >&2
  exit 1
fi

if [[ ! -d "${SIM_DIR}" ]]; then
  echo "Missing SIM_DIR: ${SIM_DIR}" >&2
  exit 1
fi

if [[ ! -d "${RESULTS_DIR}" ]]; then
  echo "Missing RESULTS_DIR: ${RESULTS_DIR}" >&2
  exit 1
fi

if [[ ! -f "${RESULTS_DIR}/checkpoint_unet.pt" ]]; then
  echo "Missing checkpoint_unet.pt in ${RESULTS_DIR}" >&2
  exit 1
fi

mkdir -p "${ANALYSIS_DIR}" "${LOG_DIR}"

export PROJECT_ROOT
export DATA_ROOT
export RESULTS_DIR
export SIM_DIR
export ANALYSIS_DIR
export CONDA_ENV
export DEVICE
export N_VAL_EVAL
export EVAL_BATCH_SIZE
export NUM_WORKERS
export PROGRESS_EVERY
export THRESHOLD_MIN
export THRESHOLD_MAX
export THRESHOLD_STEPS
export SOURCE_MIN_SEPARATION_DEG
export SOURCE_MATCH_RADIUS_DEG

echo "Submitting DeepHpx validation diagnostics to Bridges-2"
echo "  PROJECT_ROOT        = ${PROJECT_ROOT}"
echo "  RESULTS_DIR         = ${RESULTS_DIR}"
echo "  SIM_DIR             = ${SIM_DIR}"
echo "  ANALYSIS_DIR        = ${ANALYSIS_DIR}"
echo "  DEVICE              = ${DEVICE}"
echo "  N_VAL_EVAL          = ${N_VAL_EVAL}"
echo "  EVAL_BATCH_SIZE     = ${EVAL_BATCH_SIZE}"
echo "  NUM_WORKERS         = ${NUM_WORKERS}"
echo "  PROGRESS_EVERY      = ${PROGRESS_EVERY}"
echo "  THRESHOLD_MIN       = ${THRESHOLD_MIN}"
echo "  THRESHOLD_MAX       = ${THRESHOLD_MAX}"
echo "  THRESHOLD_STEPS     = ${THRESHOLD_STEPS}"
echo "  SOURCE_MIN_SEP_DEG  = ${SOURCE_MIN_SEPARATION_DEG}"
echo "  SOURCE_MATCH_DEG    = ${SOURCE_MATCH_RADIUS_DEG}"
echo "  PARTITION           = ${PARTITION}"
echo "  GPU_REQUEST         = ${GPU_REQUEST}"
echo "  TIME_LIMIT          = ${TIME_LIMIT}"
echo "  CPUS_PER_TASK       = ${CPUS_PER_TASK}"
echo

sbatch_args=(
  -p "${PARTITION}"
  -t "${TIME_LIMIT}"
  --ntasks-per-node="${NTASKS_PER_NODE}"
  --cpus-per-task="${CPUS_PER_TASK}"
  --gpus="${GPU_REQUEST}"
  -o "${LOG_DIR}/slurm-%j.out"
  -e "${LOG_DIR}/slurm-%j.err"
  --export="PROJECT_ROOT=${PROJECT_ROOT},DATA_ROOT=${DATA_ROOT},RESULTS_DIR=${RESULTS_DIR},SIM_DIR=${SIM_DIR},ANALYSIS_DIR=${ANALYSIS_DIR},CONDA_ENV=${CONDA_ENV},DEVICE=${DEVICE},N_VAL_EVAL=${N_VAL_EVAL},EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE},NUM_WORKERS=${NUM_WORKERS},PROGRESS_EVERY=${PROGRESS_EVERY},THRESHOLD_MIN=${THRESHOLD_MIN},THRESHOLD_MAX=${THRESHOLD_MAX},THRESHOLD_STEPS=${THRESHOLD_STEPS},SOURCE_MIN_SEPARATION_DEG=${SOURCE_MIN_SEPARATION_DEG},SOURCE_MATCH_RADIUS_DEG=${SOURCE_MATCH_RADIUS_DEG}"
)

if [[ -n "${ACCOUNT}" ]]; then
  sbatch_args+=(-A "${ACCOUNT}")
fi

submit_output=$(sbatch "${sbatch_args[@]}" "${SBATCH_SCRIPT}")
echo "${submit_output}"

echo
echo "Watch the job with:"
echo "squeue -u omacias"
