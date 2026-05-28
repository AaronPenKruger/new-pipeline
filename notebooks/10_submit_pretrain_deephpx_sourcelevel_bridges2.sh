#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DATA_ROOT="${DATA_ROOT:-/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project}"
CONDA_ENV="${CONDA_ENV:-icecube}"
ACCOUNT="${ACCOUNT:-phy260012p}"
DEVICE="${DEVICE:-cuda}"

SOURCE_SIM_DIR="${SOURCE_SIM_DIR:-${DATA_ROOT}/Sims/TrainingData_Augmented_200k}"
SIM_BASENAME="${SIM_BASENAME:-$(basename "${SOURCE_SIM_DIR}")}"
SOURCE_COUNT_THRESHOLDS="${SOURCE_COUNT_THRESHOLDS:-1 3 10}"
DERIVED_SIM_ROOT="${DERIVED_SIM_ROOT:-${DATA_ROOT}/Sims}"
OVERWRITE_MATERIALIZED="${OVERWRITE_MATERIALIZED:-0}"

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
CACHE_DIR="${CACHE_DIR:-}"

VAL_MAX_MAPS="${VAL_MAX_MAPS:-512}"
TEST_MAX_MAPS="${TEST_MAX_MAPS:-1024}"
SUBSET_SEED="${SUBSET_SEED:-8192}"
SCORE_THRESHOLDS="${SCORE_THRESHOLDS:-}"
SOURCE_COUNT_CUTS="${SOURCE_COUNT_CUTS:-1,3,10}"
CANDIDATE_MODE="${CANDIDATE_MODE:-component_peak}"
MATCHING_MODE="${MATCHING_MODE:-neighbor}"
NEIGHBOR_HOPS="${NEIGHBOR_HOPS:-1}"
ANGULAR_RADIUS_DEG="${ANGULAR_RADIUS_DEG:-}"
BACKGROUND_EXCLUSION_HOPS="${BACKGROUND_EXCLUSION_HOPS:-1}"
PRIMARY_METRIC="${PRIMARY_METRIC:-source_f1}"
PAPERLIKE_FPR_TARGET="${PAPERLIKE_FPR_TARGET:-1e-4}"
THRESHOLD_SELECTION_RULE="${THRESHOLD_SELECTION_RULE:-primary_metric}"
WRITE_CANDIDATE_CATALOG="${WRITE_CANDIDATE_CATALOG:-0}"

PARTITION="${PARTITION:-GPU-shared}"
TIME_LIMIT="${TIME_LIMIT:-48:00:00}"
NTASKS_PER_NODE="${NTASKS_PER_NODE:-1}"
CPUS_PER_TASK="${CPUS_PER_TASK:-12}"
GPU_REQUEST="${GPU_REQUEST:-h100-80:1}"

SBATCH_SCRIPT="${PROJECT_ROOT}/notebooks/10_pretrain_deephpx_sourcelevel_bridges2.sbatch"
DRIVER_SCRIPT="${PROJECT_ROOT}/notebooks/10_pretrain_deephpx_sourcelevel_driver.py"
MATERIALIZE_SCRIPT="${PROJECT_ROOT}/notebooks/10_materialize_source_threshold_truth.py"
LOG_DIR="${PROJECT_ROOT}/notebooks"
JOB_ENV_DIR="${JOB_ENV_DIR:-${LOG_DIR}/10_job_env}"
DRY_RUN="${DRY_RUN:-0}"

if [[ ! -f "${SBATCH_SCRIPT}" ]]; then
  SBATCH_SCRIPT="/mnt/data/10_pretrain_deephpx_sourcelevel_bridges2.sbatch"
fi
if [[ ! -f "${DRIVER_SCRIPT}" ]]; then
  DRIVER_SCRIPT="/mnt/data/10_pretrain_deephpx_sourcelevel_driver.py"
fi
if [[ ! -f "${MATERIALIZE_SCRIPT}" ]]; then
  MATERIALIZE_SCRIPT="/mnt/data/10_materialize_source_threshold_truth.py"
fi

if [[ ! -f "${SBATCH_SCRIPT}" ]]; then
  echo "Missing sbatch script: ${SBATCH_SCRIPT}" >&2
  exit 1
fi
if [[ ! -f "${DRIVER_SCRIPT}" ]]; then
  echo "Missing Python driver: ${DRIVER_SCRIPT}" >&2
  exit 1
fi
if [[ ! -f "${MATERIALIZE_SCRIPT}" ]]; then
  echo "Missing materialization helper: ${MATERIALIZE_SCRIPT}" >&2
  exit 1
fi
if [[ ! -d "${SOURCE_SIM_DIR}" ]]; then
  echo "Missing SOURCE_SIM_DIR: ${SOURCE_SIM_DIR}" >&2
  exit 1
fi
if [[ ! -f "${SOURCE_SIM_DIR}/truth_source_catalog.npz" ]]; then
  echo "Missing truth_source_catalog.npz in ${SOURCE_SIM_DIR}" >&2
  echo "Regenerate the bank with source-catalog export enabled before using the 10 workflow." >&2
  exit 1
fi

mkdir -p "${LOG_DIR}" "${JOB_ENV_DIR}"

export BASH_ENV=""
export ENV=""

if type module >/dev/null 2>&1; then
  module load anaconda3 || true
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "Could not find conda. Run 'module load anaconda3' first or set up conda on PATH." >&2
  exit 1
fi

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
import sys
for mod in ("numpy", "torch"):
    __import__(mod)
print("[submit preflight] numpy/torch imports ok")
PY

format_threshold_tag() {
  python - "$1" <<'PY'
import sys
value = float(sys.argv[1])
text = format(value, ".6g").replace("-", "m").replace(".", "p").replace("+", "")
print(f"mu{text}")
PY
}

write_job_env_file() {
  local env_file="$1"
  local names=(
    PROJECT_ROOT
    DATA_ROOT
    SIM_DIR
    OUTDIR
    CONDA_ENV
    DEVICE
    BATCH_SIZE
    NUM_WORKERS
    MAX_EPOCHS
    EARLY_STOPPING_PATIENCE
    LR_SCHEDULER_PATIENCE
    LEARNING_RATE
    WEIGHT_DECAY
    SEED
    DILATE_STEPS
    AMP
    CACHE_DIR
    RUN_LABEL
    RUN_NOTES
    SOURCE_COUNT_THRESHOLD
    VAL_MAX_MAPS
    TEST_MAX_MAPS
    SUBSET_SEED
    SCORE_THRESHOLDS
    SOURCE_COUNT_CUTS
    CANDIDATE_MODE
    MATCHING_MODE
    NEIGHBOR_HOPS
    ANGULAR_RADIUS_DEG
    BACKGROUND_EXCLUSION_HOPS
    PRIMARY_METRIC
    PAPERLIKE_FPR_TARGET
    THRESHOLD_SELECTION_RULE
    WRITE_CANDIDATE_CATALOG
  )

  {
    printf '# Generated by %s; safe to inspect, not meant for hand editing.\n' "$(basename "$0")"
    printf 'unset BASH_ENV ENV\n'
    local name
    for name in "${names[@]}"; do
      printf 'export %s=%q\n' "${name}" "${!name}"
    done
  } > "${env_file}"
  chmod 600 "${env_file}"
}

sbatch_common_args=(
  -p "${PARTITION}"
  -t "${TIME_LIMIT}"
  --ntasks-per-node="${NTASKS_PER_NODE}"
  --cpus-per-task="${CPUS_PER_TASK}"
  --gpus="${GPU_REQUEST}"
  -o "${LOG_DIR}/slurm-%j.out"
  -e "${LOG_DIR}/slurm-%j.err"
)
if [[ -n "${ACCOUNT}" ]]; then
  sbatch_common_args+=(-A "${ACCOUNT}")
fi

submit_stamp="$(date +%Y%m%d_%H%M%S)_$$"

echo "Submitting 10 source-level pretraining experiments to Bridges-2"
echo "  PROJECT_ROOT            = ${PROJECT_ROOT}"
echo "  SOURCE_SIM_DIR          = ${SOURCE_SIM_DIR}"
echo "  SOURCE_COUNT_THRESHOLDS = ${SOURCE_COUNT_THRESHOLDS}"
echo "  DERIVED_SIM_ROOT        = ${DERIVED_SIM_ROOT}"
echo "  PARTITION               = ${PARTITION}"
echo "  GPU_REQUEST             = ${GPU_REQUEST}"
echo "  TIME_LIMIT              = ${TIME_LIMIT}"
echo "  CANDIDATE_MODE          = ${CANDIDATE_MODE}"
echo "  MATCHING_MODE           = ${MATCHING_MODE}"
echo "  PRIMARY_METRIC          = ${PRIMARY_METRIC}"
echo "  THRESHOLD_SELECTION     = ${THRESHOLD_SELECTION_RULE}"
echo "  DRY_RUN                 = ${DRY_RUN}"
echo

submitted_any=0
for threshold in ${SOURCE_COUNT_THRESHOLDS}; do
  threshold_tag="$(format_threshold_tag "${threshold}")"
  derived_sim_dir="${DERIVED_SIM_ROOT}/${SIM_BASENAME}_source_threshold_${threshold_tag}"
  run_label="10A_source_threshold_${threshold_tag}"
  outdir="${DATA_ROOT}/Sims/${SIM_BASENAME}_embedding_pretrain_nside128_${run_label}"
  run_notes="10 workflow. Train on thresholded sparse truth built from the source catalog at fixed source expected-count cut ${threshold}, then select an operating threshold via source-level validation."

  materialize_args=(
    --source-sim-dir "${SOURCE_SIM_DIR}"
    --outdir "${derived_sim_dir}"
    --min-source-expected-counts "${threshold}"
  )
  if [[ "${OVERWRITE_MATERIALIZED}" == "1" ]]; then
    materialize_args+=(--overwrite)
  else
    materialize_args+=(--no-overwrite)
  fi

  echo "Threshold ${threshold} -> ${threshold_tag}"
  python "${MATERIALIZE_SCRIPT}" "${materialize_args[@]}"

  mkdir -p "${outdir}"

  export PROJECT_ROOT
  export DATA_ROOT
  export SIM_DIR="${derived_sim_dir}"
  export OUTDIR="${outdir}"
  export CONDA_ENV
  export DEVICE
  export BATCH_SIZE
  export NUM_WORKERS
  export MAX_EPOCHS
  export EARLY_STOPPING_PATIENCE
  export LR_SCHEDULER_PATIENCE
  export LEARNING_RATE
  export WEIGHT_DECAY
  export SEED
  export DILATE_STEPS
  export AMP
  export CACHE_DIR
  export RUN_LABEL="${run_label}"
  export RUN_NOTES="${run_notes}"
  export SOURCE_COUNT_THRESHOLD="${threshold}"
  export VAL_MAX_MAPS
  export TEST_MAX_MAPS
  export SUBSET_SEED
  export SCORE_THRESHOLDS
  export SOURCE_COUNT_CUTS
  export CANDIDATE_MODE
  export MATCHING_MODE
  export NEIGHBOR_HOPS
  export ANGULAR_RADIUS_DEG
  export BACKGROUND_EXCLUSION_HOPS
  export PRIMARY_METRIC
  export PAPERLIKE_FPR_TARGET
  export THRESHOLD_SELECTION_RULE
  export WRITE_CANDIDATE_CATALOG

  job_env_file="${JOB_ENV_DIR}/${submit_stamp}_${run_label}.env"
  write_job_env_file "${job_env_file}"

  echo "  JOB_ENV_FILE = ${job_env_file}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "  DRY_RUN=1; not submitting this threshold."
  else
    submit_output=$(sbatch \
      "${sbatch_common_args[@]}" \
      --export="JOB_ENV_FILE=${job_env_file},BASH_ENV=,ENV=" \
      "${SBATCH_SCRIPT}")
    echo "  ${submit_output}"
  fi
  echo
  submitted_any=1
done

if [[ "${submitted_any}" != "1" ]]; then
  echo "No jobs were submitted." >&2
  exit 1
fi

echo "Next steps:"
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "  1. Review the generated JOB_ENV_FILE entries above."
  echo "  2. Re-run with DRY_RUN=0 to submit."
else
  echo "  1. Watch jobs with: squeue -u omacias"
  echo "  2. Inspect each outdir/10_run_summary.json"
  echo "  3. Compare thresholds using sourcelevel_validation/val and sourcelevel_validation/test summaries"
fi
