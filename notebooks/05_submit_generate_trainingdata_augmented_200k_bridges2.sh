#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASE_SCRIPT="${PROJECT_ROOT}/notebooks/05_submit_generate_sims_capel_wide_bridges2.sh"

if [[ ! -f "${BASE_SCRIPT}" ]]; then
  echo "Missing base submit script: ${BASE_SCRIPT}" >&2
  exit 1
fi

DATA_ROOT="${DATA_ROOT:-/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project}"

export DATA_ROOT
export CONDA_ENV="${CONDA_ENV:-icecube}"
export ACCOUNT="${ACCOUNT:-phy260012p}"
export REAL_MAPS_NPZ="${REAL_MAPS_NPZ:-${DATA_ROOT}/Results/icecube10y_counts_maps.npz}"
export EXISTING_SIM_DIR=""
export OUTDIR="${OUTDIR:-${DATA_ROOT}/Sims/TrainingData_Augmented_200k}"

export TOTAL_SIMS="${TOTAL_SIMS:-200000}"
export CHUNK_SIZE="${CHUNK_SIZE:-3000}"
export MAX_CONCURRENT="${MAX_CONCURRENT:-24}"

export PARTITION="${PARTITION:-RM-shared}"
export TIME_LIMIT="${TIME_LIMIT:-24:00:00}"
export NTASKS_PER_NODE="${NTASKS_PER_NODE:-1}"

export SEED_BASE="${SEED_BASE:-4698}"
export GLOBAL_SIM_ID_OFFSET="${GLOBAL_SIM_ID_OFFSET:-0}"
export NSIDE="${NSIDE:-128}"
export NEST="${NEST:-1}"
export OUTPUT_FORMAT="${OUTPUT_FORMAT:-zarr}"
export ZARR_CHUNK_SIMS="${ZARR_CHUNK_SIMS:-1}"

export TRUTH_STORE="${TRUTH_STORE:-1}"
export TRUTH_TOPK="${TRUTH_TOPK:-64}"
export TRUTH_MIN_EXPECTED_COUNTS="${TRUTH_MIN_EXPECTED_COUNTS:-0.0}"
export TRUTH_SOURCE_STORE="${TRUTH_SOURCE_STORE:-1}"
export TRUTH_SOURCE_MIN_EXPECTED_COUNTS="${TRUTH_SOURCE_MIN_EXPECTED_COUNTS:-0.0}"

export SOURCES_TO_DRAW="${SOURCES_TO_DRAW:-2000}"
export ENERGY_GRID_PER_DECADE="${ENERGY_GRID_PER_DECADE:-6}"
export RECO_BATCH_SIZE="${RECO_BATCH_SIZE:-200000}"
export ASTRO_PSF_MODE="${ASTRO_PSF_MODE:-fixed_event}"
export FIXED_PSF_SIGMA_DEG="${FIXED_PSF_SIGMA_DEG:-1.0}"
export ATMO_PSF_MODE="${ATMO_PSF_MODE:-none}"
export CONVENTIONAL_MODEL="${CONVENTIONAL_MODEL:-honda2006}"
export INCLUDE_PROMPT="${INCLUDE_PROMPT:-0}"
export RUN_SANITY_CHECK="${RUN_SANITY_CHECK:-0}"
export SKIP_EXISTING="${SKIP_EXISTING:-1}"
export OVERWRITE_CHUNK="${OVERWRITE_CHUNK:-1}"

exec "${BASE_SCRIPT}"
