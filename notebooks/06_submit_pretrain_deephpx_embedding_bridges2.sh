#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ----------------------------------------------------------------------
# Edit only this block for your Bridges-2 setup.
# ----------------------------------------------------------------------
DATA_ROOT="/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project"
CONDA_ENV="icecube"
ACCOUNT="phy260012p"

SIM_DIR="${DATA_ROOT}/Sims/Capel_wide_200k"
OUTDIR="${DATA_ROOT}/Sims/Capel_wide_200k_embedding_pretrain_nside128_paperfaithful_recalltuned"

# Recall-oriented paper-faithful retrain for the 200k bank.
BATCH_SIZE="8"
NUM_WORKERS="4"
MAX_EPOCHS="20"
EARLY_STOPPING_PATIENCE="6"
LR_SCHEDULER_PATIENCE="3"
LEARNING_RATE="4e-4"
WEIGHT_DECAY="1e-4"
SEED="4698"
TRUTH_TOPK="8"
DILATE_STEPS="2"
AMP="1"
RUN_LABEL="paperfaithful_recalltuned"
RUN_NOTES="Recall-oriented paper-faithful retrain on the 200k bank. Same backbone as baseline, but truth_top_k=8 and dilate_steps=2 to improve hotspot coverage and test whether recall improves before changing architecture."

# Bridges-2 GPU defaults.
PARTITION="GPU-shared"
TIME_LIMIT="48:00:00"
NTASKS_PER_NODE="1"
CPUS_PER_TASK="12"
GPU_REQUEST="h100-80:1"

SBATCH_SCRIPT="${PROJECT_ROOT}/notebooks/06_pretrain_deephpx_embedding_bridges2.sbatch"
DRIVER_SCRIPT="${PROJECT_ROOT}/notebooks/06_pretrain_deephpx_embedding_driver.py"
LOG_DIR="${PROJECT_ROOT}/notebooks"

if [[ ! -f "${SBATCH_SCRIPT}" ]]; then
  echo "Missing sbatch script: ${SBATCH_SCRIPT}" >&2
  exit 1
fi

if [[ ! -f "${DRIVER_SCRIPT}" ]]; then
  echo "Missing Python driver: ${DRIVER_SCRIPT}" >&2
  exit 1
fi

if [[ ! -d "${SIM_DIR}" ]]; then
  echo "Missing SIM_DIR: ${SIM_DIR}" >&2
  exit 1
fi

if [[ ! -f "${SIM_DIR}/maps_counts.zarr/.zgroup" && ! -d "${SIM_DIR}/maps_counts.zarr" && ! -f "${SIM_DIR}/maps_counts.npy" ]]; then
  echo "Could not find maps_counts.zarr or maps_counts.npy in ${SIM_DIR}" >&2
  exit 1
fi

if [[ ! -f "${SIM_DIR}/truth_hotspot_sparse.npz" ]]; then
  echo "Missing truth_hotspot_sparse.npz in ${SIM_DIR}" >&2
  exit 1
fi

mkdir -p "${OUTDIR}" "${LOG_DIR}"

export PROJECT_ROOT
export DATA_ROOT
export SIM_DIR
export OUTDIR
export CONDA_ENV
export BATCH_SIZE
export NUM_WORKERS
export MAX_EPOCHS
export EARLY_STOPPING_PATIENCE
export LR_SCHEDULER_PATIENCE
export LEARNING_RATE
export WEIGHT_DECAY
export SEED
export TRUTH_TOPK
export DILATE_STEPS
export AMP
export RUN_LABEL
export RUN_NOTES

echo "Submitting DeepHpx embedding pretraining to Bridges-2"
echo "  RUN_MODE                  = recall-oriented paper-faithful retrain"
echo "  PROJECT_ROOT              = ${PROJECT_ROOT}"
echo "  SIM_DIR                   = ${SIM_DIR}"
echo "  OUTDIR                    = ${OUTDIR}"
echo "  CONDA_ENV                 = ${CONDA_ENV}"
echo "  PARTITION                 = ${PARTITION}"
echo "  GPU_REQUEST               = ${GPU_REQUEST}"
echo "  TIME_LIMIT                = ${TIME_LIMIT}"
echo "  BATCH_SIZE                = ${BATCH_SIZE}"
echo "  NUM_WORKERS               = ${NUM_WORKERS}"
echo "  MAX_EPOCHS                = ${MAX_EPOCHS}"
echo "  EARLY_STOPPING_PATIENCE   = ${EARLY_STOPPING_PATIENCE}"
echo "  LR_SCHEDULER_PATIENCE     = ${LR_SCHEDULER_PATIENCE}"
echo "  LEARNING_RATE             = ${LEARNING_RATE}"
echo "  WEIGHT_DECAY              = ${WEIGHT_DECAY}"
echo "  TRUTH_TOPK                = ${TRUTH_TOPK}"
echo "  DILATE_STEPS              = ${DILATE_STEPS}"
echo "  AMP                       = ${AMP}"
echo "  RUN_LABEL                 = ${RUN_LABEL}"
echo "  LOG_DIR                   = ${LOG_DIR}"
echo
echo "If these settings look right, submission will start now."

sbatch_args=(
  -p "${PARTITION}"
  -t "${TIME_LIMIT}"
  --ntasks-per-node="${NTASKS_PER_NODE}"
  --cpus-per-task="${CPUS_PER_TASK}"
  --gpus="${GPU_REQUEST}"
  -o "${LOG_DIR}/slurm-%j.out"
  -e "${LOG_DIR}/slurm-%j.err"
  --export="PROJECT_ROOT=${PROJECT_ROOT},DATA_ROOT=${DATA_ROOT},SIM_DIR=${SIM_DIR},OUTDIR=${OUTDIR},CONDA_ENV=${CONDA_ENV},BATCH_SIZE=${BATCH_SIZE},NUM_WORKERS=${NUM_WORKERS},MAX_EPOCHS=${MAX_EPOCHS},EARLY_STOPPING_PATIENCE=${EARLY_STOPPING_PATIENCE},LR_SCHEDULER_PATIENCE=${LR_SCHEDULER_PATIENCE},LEARNING_RATE=${LEARNING_RATE},WEIGHT_DECAY=${WEIGHT_DECAY},SEED=${SEED},TRUTH_TOPK=${TRUTH_TOPK},DILATE_STEPS=${DILATE_STEPS},AMP=${AMP},RUN_LABEL=${RUN_LABEL},RUN_NOTES=${RUN_NOTES}"
)

if [[ -n "${ACCOUNT}" ]]; then
  sbatch_args+=(-A "${ACCOUNT}")
fi

submit_output=$(sbatch "${sbatch_args[@]}" "${SBATCH_SCRIPT}")
echo "${submit_output}"

echo
echo "Watch the job with:"
echo "squeue -u omacias"
