#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH -t 48:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --job-name=icecube-08a
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail

setup_job_local_tmp() {
  local job_id="${SLURM_JOB_ID:-$$}"
  local local_root="${LOCAL:-/local}"

  if [[ ! -d "${local_root}" ]]; then
    echo "Required Bridges-2 local filesystem is unavailable: ${local_root}" >&2
    exit 1
  fi

  export JOB_LOCAL_DIR="${local_root}/icecube_${job_id}"
  export TMPDIR="${JOB_LOCAL_DIR}/tmp"
  export TMP="${TMPDIR}"
  export TEMP="${TMPDIR}"
  export XDG_CACHE_HOME="${JOB_LOCAL_DIR}/xdg-cache"
  export MPLCONFIGDIR="${JOB_LOCAL_DIR}/matplotlib"

  mkdir -p "${TMPDIR}" "${XDG_CACHE_HOME}" "${MPLCONFIGDIR}"
}

setup_job_local_tmp

if [[ -z "${PROJECT_ROOT:-}" ]]; then
  if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/notebooks/08_pretrain_deephpx_sourcecentric_driver.py" ]]; then
    PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
  elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/08_pretrain_deephpx_sourcecentric_driver.py" ]]; then
    PROJECT_ROOT="$(cd "${SLURM_SUBMIT_DIR}/.." && pwd)"
  else
    echo "PROJECT_ROOT is not set and could not be inferred from SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-<unset>}." >&2
    echo "Submit via ./notebooks/08_submit_pretrain_deephpx_sourcecentric_bridges2.sh or export PROJECT_ROOT first." >&2
    exit 1
  fi
fi

DATA_ROOT="${DATA_ROOT:-/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project}"
SIM_DIR="${SIM_DIR:-${DATA_ROOT}/Sims/Capel_wide_200k}"
OUTDIR="${OUTDIR:-${DATA_ROOT}/Sims/Capel_wide_200k_embedding_pretrain_nside128_08A_control_paperfaithful}"
CONDA_ENV="${CONDA_ENV:-icecube}"
EXPERIMENT_PRESET="${EXPERIMENT_PRESET:-control}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_EPOCHS="${MAX_EPOCHS:-20}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-6}"
LR_SCHEDULER_PATIENCE="${LR_SCHEDULER_PATIENCE:-3}"
LEARNING_RATE="${LEARNING_RATE:-4e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
SEED="${SEED:-4698}"
TRUTH_TOPK="${TRUTH_TOPK:-none}"
TRUTH_MIN_EXPECTED_COUNTS="${TRUTH_MIN_EXPECTED_COUNTS:-none}"
TRUTH_THRESHOLD_TARGET_MEAN_HOTSPOTS="${TRUTH_THRESHOLD_TARGET_MEAN_HOTSPOTS:-none}"
DILATE_STEPS="${DILATE_STEPS:-1}"
AMP="${AMP:-1}"
RUN_LABEL="${RUN_LABEL:-08A_control_paperfaithful}"
RUN_NOTES="${RUN_NOTES:-08 source-centric control run.}"

module purge
module load anaconda3
unset CONDA_SHLVL CONDA_DEFAULT_ENV CONDA_PREFIX CONDA_PREFIX_1 CONDA_PREFIX_2
unset CONDA_PROMPT_MODIFIER
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

python - <<'PY'
import os
import sys

mods = ("numpy", "torch", "zarr", "healpy", "pandas")
for mod in mods:
    try:
        __import__(mod)
    except Exception as exc:
        print(f"[preflight] failed to import {mod}: {exc}", file=sys.stderr)
        raise SystemExit(2)

import torch

print(f"[preflight] torch={torch.__version__}")
print(f"[preflight] cuda_available={torch.cuda.is_available()}")
print(f"[preflight] CONDA_PREFIX={os.environ.get('CONDA_PREFIX')}")
print(f"[preflight] LD_LIBRARY_PATH={os.environ.get('LD_LIBRARY_PATH')}")
print(f"[preflight] TMPDIR={os.environ.get('TMPDIR')}")
print(f"[preflight] XDG_CACHE_HOME={os.environ.get('XDG_CACHE_HOME')}")
print(f"[preflight] MPLCONFIGDIR={os.environ.get('MPLCONFIGDIR')}")
if not torch.cuda.is_available():
    raise SystemExit("[preflight] torch.cuda.is_available() is False on this job")
PY

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${PROJECT_ROOT}"

echo "[$(date)] job=${SLURM_JOB_ID} host=$(hostname)"
echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "SIM_DIR=${SIM_DIR}"
echo "OUTDIR=${OUTDIR}"
echo "CONDA_ENV=${CONDA_ENV}"
echo "EXPERIMENT_PRESET=${EXPERIMENT_PRESET}"
echo "RUN_LABEL=${RUN_LABEL}"
echo "JOB_LOCAL_DIR=${JOB_LOCAL_DIR}"
echo "TMPDIR=${TMPDIR}"
echo "TRUTH_TOPK=${TRUTH_TOPK}"
echo "TRUTH_MIN_EXPECTED_COUNTS=${TRUTH_MIN_EXPECTED_COUNTS}"
echo "TRUTH_THRESHOLD_TARGET_MEAN_HOTSPOTS=${TRUTH_THRESHOLD_TARGET_MEAN_HOTSPOTS}"
echo "DILATE_STEPS=${DILATE_STEPS}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-<unset>}"
echo
nvidia-smi || true
echo

driver_args=(
  --project-root "${PROJECT_ROOT}"
  --data-root "${DATA_ROOT}"
  --sim-dir "${SIM_DIR}"
  --outdir "${OUTDIR}"
  --device cuda
  --experiment-preset "${EXPERIMENT_PRESET}"
  --batch-size "${BATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
  --epochs "${MAX_EPOCHS}"
  --early-stopping-patience "${EARLY_STOPPING_PATIENCE}"
  --lr-scheduler-patience "${LR_SCHEDULER_PATIENCE}"
  --learning-rate "${LEARNING_RATE}"
  --weight-decay "${WEIGHT_DECAY}"
  --seed "${SEED}"
  --run-label "${RUN_LABEL}"
  --run-notes "${RUN_NOTES}"
  --truth-top-k "${TRUTH_TOPK}"
  --truth-min-expected-counts "${TRUTH_MIN_EXPECTED_COUNTS}"
  --truth-threshold-target-mean-hotspots "${TRUTH_THRESHOLD_TARGET_MEAN_HOTSPOTS}"
  --dilate-steps "${DILATE_STEPS}"
)

if [[ "${AMP}" == "1" ]]; then
  driver_args+=(--amp)
else
  driver_args+=(--no-amp)
fi

python -u "${PROJECT_ROOT}/notebooks/08_pretrain_deephpx_sourcecentric_driver.py" "${driver_args[@]}"
