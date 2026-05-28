#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH -t 12:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --job-name=icecube-val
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
  if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/notebooks/07_validate_pretrain_deephpx_results.py" ]]; then
    PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
  elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/07_validate_pretrain_deephpx_results.py" ]]; then
    PROJECT_ROOT="$(cd "${SLURM_SUBMIT_DIR}/.." && pwd)"
  else
    echo "PROJECT_ROOT is not set and could not be inferred from SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-<unset>}." >&2
    echo "Submit via ./notebooks/07_submit_validate_pretrain_deephpx_results_bridges2.sh or export PROJECT_ROOT first." >&2
    exit 1
  fi
fi

DATA_ROOT="${DATA_ROOT:-/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project}"
RESULTS_DIR="${RESULTS_DIR:-${DATA_ROOT}/Sims/Capel_wide_200k_embedding_pretrain_nside128_paperfaithful_recalltuned}"
SIM_DIR="${SIM_DIR:-${DATA_ROOT}/Sims/Capel_wide_200k}"
ANALYSIS_DIR="${ANALYSIS_DIR:-${RESULTS_DIR}/bridges_validation_analysis}"
CONDA_ENV="${CONDA_ENV:-icecube}"
DEVICE="${DEVICE:-cuda}"
N_VAL_EVAL="${N_VAL_EVAL:-none}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PROGRESS_EVERY="${PROGRESS_EVERY:-50}"
THRESHOLD_MIN="${THRESHOLD_MIN:-0.05}"
THRESHOLD_MAX="${THRESHOLD_MAX:-0.95}"
THRESHOLD_STEPS="${THRESHOLD_STEPS:-37}"
SOURCE_MIN_SEPARATION_DEG="${SOURCE_MIN_SEPARATION_DEG:-auto}"
SOURCE_MATCH_RADIUS_DEG="${SOURCE_MATCH_RADIUS_DEG:-auto}"

module purge
module load anaconda3
unset CONDA_SHLVL CONDA_DEFAULT_ENV CONDA_PREFIX CONDA_PREFIX_1 CONDA_PREFIX_2
unset CONDA_PROMPT_MODIFIER
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"

# Prefer the C++ runtime shipped inside the active conda environment.
# This avoids loading the older system libstdc++ from /lib64 when binary
# wheels such as matplotlib/healpy were built against a newer GCC runtime.
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${PROJECT_ROOT}"

echo "[$(date)] job=${SLURM_JOB_ID} host=$(hostname)"
echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "RESULTS_DIR=${RESULTS_DIR}"
echo "SIM_DIR=${SIM_DIR}"
echo "ANALYSIS_DIR=${ANALYSIS_DIR}"
echo "CONDA_ENV=${CONDA_ENV}"
echo "DEVICE=${DEVICE}"
echo "N_VAL_EVAL=${N_VAL_EVAL}"
echo "EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE}"
echo "NUM_WORKERS=${NUM_WORKERS}"
echo "PROGRESS_EVERY=${PROGRESS_EVERY}"
echo "THRESHOLD_MIN=${THRESHOLD_MIN}"
echo "THRESHOLD_MAX=${THRESHOLD_MAX}"
echo "THRESHOLD_STEPS=${THRESHOLD_STEPS}"
echo "SOURCE_MIN_SEPARATION_DEG=${SOURCE_MIN_SEPARATION_DEG}"
echo "SOURCE_MATCH_RADIUS_DEG=${SOURCE_MATCH_RADIUS_DEG}"
echo "JOB_LOCAL_DIR=${JOB_LOCAL_DIR}"
echo "TMPDIR=${TMPDIR}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-<unset>}"
echo
nvidia-smi || true
echo

python - <<'PY'
import os
import sys

mods = ("numpy", "torch", "matplotlib", "healpy", "zarr", "pandas")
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
device = str(os.environ.get("DEVICE", "cpu")).lower()
if device.startswith("cuda") and not torch.cuda.is_available():
    raise SystemExit("[preflight] DEVICE requests CUDA but torch.cuda.is_available() is False")
PY

python -u "${PROJECT_ROOT}/notebooks/07_validate_pretrain_deephpx_results.py" \
  --project-root "${PROJECT_ROOT}" \
  --results-dir "${RESULTS_DIR}" \
  --sim-dir "${SIM_DIR}" \
  --analysis-dir "${ANALYSIS_DIR}" \
  --device "${DEVICE}" \
  --n-val-eval "${N_VAL_EVAL}" \
  --eval-batch-size "${EVAL_BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --progress-every "${PROGRESS_EVERY}" \
  --threshold-min "${THRESHOLD_MIN}" \
  --threshold-max "${THRESHOLD_MAX}" \
  --threshold-steps "${THRESHOLD_STEPS}" \
  --source-min-separation-deg "${SOURCE_MIN_SEPARATION_DEG}" \
  --source-match-radius-deg "${SOURCE_MATCH_RADIUS_DEG}"
