#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH -t 48:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --job-name=icecube-09
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail

export PATH="${PATH:-/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin}"
unset BASH_ENV ENV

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

if [[ -n "${JOB_ENV_FILE:-}" ]]; then
  if [[ ! -r "${JOB_ENV_FILE}" ]]; then
    echo "JOB_ENV_FILE is set but is not readable: ${JOB_ENV_FILE}" >&2
    exit 1
  fi
  # shellcheck source=/dev/null
  source "${JOB_ENV_FILE}"
fi

if [[ -z "${PROJECT_ROOT:-}" ]]; then
  if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/notebooks/09_pretrain_deephpx_physical_threshold_driver.py" ]]; then
    PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
  elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/09_pretrain_deephpx_physical_threshold_driver.py" ]]; then
    PROJECT_ROOT="$(cd "${SLURM_SUBMIT_DIR}/.." && pwd)"
  else
    echo "PROJECT_ROOT is not set and could not be inferred from SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-<unset>}." >&2
    echo "Submit via ./notebooks/09_submit_pretrain_deephpx_physical_threshold_bridges2.sh or export PROJECT_ROOT first." >&2
    exit 1
  fi
fi

DATA_ROOT="${DATA_ROOT:-/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project}"
SIM_DIR="${SIM_DIR:-${DATA_ROOT}/Sims/TrainingData_Augmented_200k_source_threshold_mu3}"
OUTDIR="${OUTDIR:-${DATA_ROOT}/Sims/TrainingData_Augmented_200k_embedding_pretrain_nside128_09A_source_threshold_mu3}"
CONDA_ENV="${CONDA_ENV:-icecube}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_EPOCHS="${MAX_EPOCHS:-20}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-6}"
LR_SCHEDULER_PATIENCE="${LR_SCHEDULER_PATIENCE:-3}"
LEARNING_RATE="${LEARNING_RATE:-4e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
SEED="${SEED:-4698}"
DILATE_STEPS="${DILATE_STEPS:-0}"
AMP="${AMP:-1}"
RUN_LABEL="${RUN_LABEL:-09A_source_threshold}"
RUN_NOTES="${RUN_NOTES:-09 physical-threshold run.}"
SOURCE_COUNT_THRESHOLD="${SOURCE_COUNT_THRESHOLD:-}"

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

mkdir -p "${OUTDIR}"

init_module_command() {
  if type module >/dev/null 2>&1; then
    return 0
  fi

  local init_file
  for init_file in \
    /etc/profile.d/modules.sh \
    /usr/share/Modules/init/bash \
    /usr/share/lmod/lmod/init/bash \
    /opt/packages/lmod/lmod/init/bash
  do
    if [[ -r "${init_file}" ]]; then
      # shellcheck source=/dev/null
      source "${init_file}"
      break
    fi
  done

  if ! type module >/dev/null 2>&1; then
    echo "Could not initialize the environment-modules command." >&2
    exit 1
  fi
}

init_module_command

# If this file is submitted directly from a shell that already has Anaconda
# loaded, PSC's module unload hook can call `conda deactivate` during purge.
# Initializing Conda first makes that deactivate call a shell function instead
# of a failing standalone command.
if command -v conda >/dev/null 2>&1; then
  set +u
  eval "$(conda shell.bash hook 2>/dev/null)" || true
  set -u
fi

module_purge_log="${TMPDIR}/icecube09_module_purge_${SLURM_JOB_ID:-$$}.log"
if ! module purge > "${module_purge_log}" 2>&1; then
  if grep -q "Run 'conda init' before 'conda deactivate'" "${module_purge_log}"; then
    echo "[warning] Ignoring PSC module-purge Conda deactivate hook warning; Conda will be reinitialized explicitly." >&2
  else
    cat "${module_purge_log}" >&2
    exit 1
  fi
fi
rm -f "${module_purge_log}"

module load anaconda3
unset CONDA_SHLVL CONDA_DEFAULT_ENV CONDA_PREFIX CONDA_PREFIX_1 CONDA_PREFIX_2
unset CONDA_PROMPT_MODIFIER
set +u
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"
set -u
if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "Conda activation did not set CONDA_PREFIX for environment: ${CONDA_ENV}" >&2
  exit 1
fi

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
echo "RUN_LABEL=${RUN_LABEL}"
echo "SOURCE_COUNT_THRESHOLD=${SOURCE_COUNT_THRESHOLD:-<infer from sim_dir>}"
echo "DILATE_STEPS=${DILATE_STEPS}"
echo "JOB_LOCAL_DIR=${JOB_LOCAL_DIR}"
echo "TMPDIR=${TMPDIR}"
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
  --dilate-steps "${DILATE_STEPS}"
)

if [[ -n "${SOURCE_COUNT_THRESHOLD}" ]]; then
  driver_args+=(--source-count-threshold "${SOURCE_COUNT_THRESHOLD}")
fi

if [[ "${AMP}" == "1" ]]; then
  driver_args+=(--amp)
else
  driver_args+=(--no-amp)
fi

python -u "${PROJECT_ROOT}/notebooks/09_pretrain_deephpx_physical_threshold_driver.py" "${driver_args[@]}"
