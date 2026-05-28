#!/bin/bash
#SBATCH --job-name=ic10src

set -euo pipefail

if [[ -z "${JOB_ENV_FILE:-}" ]]; then
  echo "JOB_ENV_FILE is not set." >&2
  exit 2
fi
if [[ ! -f "${JOB_ENV_FILE}" ]]; then
  echo "JOB_ENV_FILE does not exist: ${JOB_ENV_FILE}" >&2
  exit 2
fi

unset BASH_ENV ENV
# shellcheck source=/dev/null
source "${JOB_ENV_FILE}"
unset BASH_ENV ENV

if type module >/dev/null 2>&1; then
  module load anaconda3 || true
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is not available on PATH." >&2
  exit 2
fi

unset CONDA_SHLVL CONDA_DEFAULT_ENV CONDA_PREFIX CONDA_PREFIX_1 CONDA_PREFIX_2
unset CONDA_PROMPT_MODIFIER
set +u
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"
set -u
if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "Conda activation failed for environment: ${CONDA_ENV}" >&2
  exit 2
fi
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

python - <<'PY'
import sys
mods = ["numpy", "torch"]
for m in mods:
    __import__(m)
print("[sbatch preflight] imports ok")
PY

DRIVER_SCRIPT="${PROJECT_ROOT}/notebooks/10_pretrain_deephpx_sourcelevel_driver.py"
if [[ ! -f "${DRIVER_SCRIPT}" ]]; then
  DRIVER_SCRIPT="/mnt/data/10_pretrain_deephpx_sourcelevel_driver.py"
fi
if [[ ! -f "${DRIVER_SCRIPT}" ]]; then
  echo "Could not find 10_pretrain_deephpx_sourcelevel_driver.py" >&2
  exit 2
fi

cmd=(
  python "${DRIVER_SCRIPT}"
  --project-root "${PROJECT_ROOT}"
  --data-root "${DATA_ROOT}"
  --sim-dir "${SIM_DIR}"
  --outdir "${OUTDIR}"
  --device "${DEVICE:-cuda}"
  --source-count-threshold "${SOURCE_COUNT_THRESHOLD}"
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
  --val-max-maps "${VAL_MAX_MAPS}"
  --test-max-maps "${TEST_MAX_MAPS}"
  --subset-seed "${SUBSET_SEED}"
  --source-count-cuts "${SOURCE_COUNT_CUTS}"
  --candidate-mode "${CANDIDATE_MODE}"
  --matching-mode "${MATCHING_MODE}"
  --neighbor-hops "${NEIGHBOR_HOPS}"
  --background-exclusion-hops "${BACKGROUND_EXCLUSION_HOPS}"
  --primary-metric "${PRIMARY_METRIC}"
  --threshold-selection-rule "${THRESHOLD_SELECTION_RULE}"
)

if [[ "${AMP}" == "1" ]]; then
  cmd+=(--amp)
else
  cmd+=(--no-amp)
fi

if [[ -n "${CACHE_DIR:-}" ]]; then
  cmd+=(--cache-dir "${CACHE_DIR}")
fi
if [[ -n "${SCORE_THRESHOLDS:-}" ]]; then
  cmd+=(--score-thresholds "${SCORE_THRESHOLDS}")
fi
if [[ -n "${ANGULAR_RADIUS_DEG:-}" ]]; then
  cmd+=(--angular-radius-deg "${ANGULAR_RADIUS_DEG}")
fi
if [[ -n "${PAPERLIKE_FPR_TARGET:-}" ]]; then
  cmd+=(--paperlike-fpr-target "${PAPERLIKE_FPR_TARGET}")
fi
if [[ "${WRITE_CANDIDATE_CATALOG:-0}" == "1" ]]; then
  cmd+=(--write-candidate-catalog)
fi

echo "[sbatch] running command:"
printf ' %q' "${cmd[@]}"
printf '\n'

"${cmd[@]}"
