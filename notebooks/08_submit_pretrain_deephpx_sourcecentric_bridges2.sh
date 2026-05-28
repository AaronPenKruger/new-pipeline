#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DATA_ROOT="${DATA_ROOT:-/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project}"
CONDA_ENV="${CONDA_ENV:-icecube}"
ACCOUNT="${ACCOUNT:-phy260012p}"

SIM_DIR="${SIM_DIR:-${DATA_ROOT}/Sims/Capel_wide_200k}"
SIM_BASENAME="${SIM_BASENAME:-Capel_wide_200k}"
PRESET_SELECTION="${PRESET_SELECTION:-all}"

BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_EPOCHS="${MAX_EPOCHS:-20}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-6}"
LR_SCHEDULER_PATIENCE="${LR_SCHEDULER_PATIENCE:-3}"
LEARNING_RATE="${LEARNING_RATE:-4e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
SEED="${SEED:-4698}"
AMP="${AMP:-1}"

PARTITION="${PARTITION:-GPU-shared}"
TIME_LIMIT="${TIME_LIMIT:-48:00:00}"
NTASKS_PER_NODE="${NTASKS_PER_NODE:-1}"
CPUS_PER_TASK="${CPUS_PER_TASK:-12}"
GPU_REQUEST="${GPU_REQUEST:-h100-80:1}"

SBATCH_SCRIPT="${PROJECT_ROOT}/notebooks/08_pretrain_deephpx_sourcecentric_bridges2.sbatch"
DRIVER_SCRIPT="${PROJECT_ROOT}/notebooks/08_pretrain_deephpx_sourcecentric_driver.py"
COMPARE_SCRIPT="${PROJECT_ROOT}/notebooks/08_compare_sourcecentric_results.py"
LOG_DIR="${PROJECT_ROOT}/notebooks"

if [[ ! -f "${SBATCH_SCRIPT}" ]]; then
  echo "Missing sbatch script: ${SBATCH_SCRIPT}" >&2
  exit 1
fi

if [[ ! -f "${DRIVER_SCRIPT}" ]]; then
  echo "Missing Python driver: ${DRIVER_SCRIPT}" >&2
  exit 1
fi

if [[ ! -f "${COMPARE_SCRIPT}" ]]; then
  echo "Missing comparison helper: ${COMPARE_SCRIPT}" >&2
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

mkdir -p "${LOG_DIR}"

resolve_presets() {
  case "${PRESET_SELECTION}" in
    all)
      printf '%s\n' control crisp buffered
      ;;
    control|crisp|buffered)
      printf '%s\n' "${PRESET_SELECTION}"
      ;;
    *)
      echo "Unsupported PRESET_SELECTION=${PRESET_SELECTION}. Use one of: all, control, crisp, buffered" >&2
      return 1
      ;;
  esac
}

configure_preset() {
  local preset="$1"
  case "${preset}" in
    control)
      EXPERIMENT_PRESET="control"
      RUN_LABEL="08A_control_paperfaithful"
      TRUTH_TOPK="4"
      TRUTH_MIN_EXPECTED_COUNTS="none"
      TRUTH_THRESHOLD_TARGET_MEAN_HOTSPOTS="none"
      DILATE_STEPS="1"
      RUN_NOTES="08A control run. Restore the original cleaner paper-faithful sparse-truth target with truth_top_k=4 and dilate_steps=1, and compare it with the new 07 source-aware metrics before changing the architecture."
      ;;
    crisp)
      EXPERIMENT_PRESET="crisp"
      RUN_LABEL="08A_sparse_threshold_crisp"
      TRUTH_TOPK="none"
      TRUTH_MIN_EXPECTED_COUNTS="none"
      TRUTH_THRESHOLD_TARGET_MEAN_HOTSPOTS="4"
      DILATE_STEPS="0"
      RUN_NOTES="08A source-centric crisp run. Auto-calibrate a sparse-truth expected-count threshold to keep about four retained truth pixels per map, keep all retained pixels, and use no dilation."
      ;;
    buffered)
      EXPERIMENT_PRESET="buffered"
      RUN_LABEL="08A_sparse_threshold_buffered"
      TRUTH_TOPK="none"
      TRUTH_MIN_EXPECTED_COUNTS="none"
      TRUTH_THRESHOLD_TARGET_MEAN_HOTSPOTS="4"
      DILATE_STEPS="1"
      RUN_NOTES="08A source-centric buffered run. Use the same auto-calibrated sparse-truth expected-count threshold as the crisp run, keep all retained pixels, and allow one-hop dilation."
      ;;
    *)
      echo "Unsupported preset: ${preset}" >&2
      return 1
      ;;
  esac
  OUTDIR="${DATA_ROOT}/Sims/${SIM_BASENAME}_embedding_pretrain_nside128_${RUN_LABEL}"
}

sbatch_common_args=(
  -p "${PARTITION}"
  -t "${TIME_LIMIT}"
  --ntasks-per-node="${NTASKS_PER_NODE}"
  --cpus-per-task="${CPUS_PER_TASK}"
  --gpus="${GPU_REQUEST}"
  # Prevent non-interactive batch shells from inheriting startup hooks like BASH_ENV,
  # which can trigger stray `conda deactivate` calls before our explicit conda setup.
  --export=ALL,BASH_ENV=,ENV=
  -o "${LOG_DIR}/slurm-%j.out"
  -e "${LOG_DIR}/slurm-%j.err"
)

if [[ -n "${ACCOUNT}" ]]; then
  sbatch_common_args+=(-A "${ACCOUNT}")
fi

echo "Submitting 08 source-centric pretraining experiments to Bridges-2"
echo "  PROJECT_ROOT              = ${PROJECT_ROOT}"
echo "  SIM_DIR                   = ${SIM_DIR}"
echo "  PRESET_SELECTION          = ${PRESET_SELECTION}"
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
echo "  AMP                       = ${AMP}"
echo "  LOG_DIR                   = ${LOG_DIR}"
echo

submitted_any=0
while IFS= read -r preset; do
  [[ -z "${preset}" ]] && continue
  configure_preset "${preset}"
  mkdir -p "${OUTDIR}"

  export PROJECT_ROOT
  export DATA_ROOT
  export SIM_DIR
  export OUTDIR
  export CONDA_ENV
  export EXPERIMENT_PRESET
  export BATCH_SIZE
  export NUM_WORKERS
  export MAX_EPOCHS
  export EARLY_STOPPING_PATIENCE
  export LR_SCHEDULER_PATIENCE
  export LEARNING_RATE
  export WEIGHT_DECAY
  export SEED
  export TRUTH_TOPK
  export TRUTH_MIN_EXPECTED_COUNTS
  export TRUTH_THRESHOLD_TARGET_MEAN_HOTSPOTS
  export DILATE_STEPS
  export AMP
  export RUN_LABEL
  export RUN_NOTES

  echo "Preset: ${preset}"
  echo "  RUN_LABEL                           = ${RUN_LABEL}"
  echo "  OUTDIR                              = ${OUTDIR}"
  echo "  TRUTH_TOPK                          = ${TRUTH_TOPK}"
  echo "  TRUTH_MIN_EXPECTED_COUNTS           = ${TRUTH_MIN_EXPECTED_COUNTS}"
  echo "  TRUTH_THRESHOLD_TARGET_MEAN_HOTSPOTS= ${TRUTH_THRESHOLD_TARGET_MEAN_HOTSPOTS}"
  echo "  DILATE_STEPS                        = ${DILATE_STEPS}"

  submit_output=$(sbatch "${sbatch_common_args[@]}" "${SBATCH_SCRIPT}")
  echo "  ${submit_output}"
  echo
  submitted_any=1
done < <(resolve_presets)

if [[ "${submitted_any}" != "1" ]]; then
  echo "No jobs were submitted." >&2
  exit 1
fi

echo "Next steps:"
echo "  1. Watch jobs with: squeue -u omacias"
echo "  2. Run the existing 07 validator unchanged on each completed outdir"
echo "  3. Compare finished runs with:"
echo "     python ${COMPARE_SCRIPT} --runs-root ${DATA_ROOT}/Sims"
