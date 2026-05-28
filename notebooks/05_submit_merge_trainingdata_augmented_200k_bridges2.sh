#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASE_SCRIPT="${PROJECT_ROOT}/notebooks/05_submit_merge_sims_capel_wide_bridges2.sh"

if [[ ! -f "${BASE_SCRIPT}" ]]; then
  echo "Missing base merge submit script: ${BASE_SCRIPT}" >&2
  exit 1
fi

DATA_ROOT="${DATA_ROOT:-/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project}"

export DATA_ROOT
export CONDA_ENV="${CONDA_ENV:-icecube}"
export ACCOUNT="${ACCOUNT:-phy260012p}"

export OUTDIR="${OUTDIR:-${DATA_ROOT}/Sims/TrainingData_Augmented_200k}"
export PREPEND_SIM_DIR=""
export EXPECTED_TOTAL_SIMS="${EXPECTED_TOTAL_SIMS:-200000}"

export PARTITION="${PARTITION:-RM-shared}"
export TIME_LIMIT="${TIME_LIMIT:-24:00:00}"
export NTASKS_PER_NODE="${NTASKS_PER_NODE:-1}"
export CPUS_PER_TASK="${CPUS_PER_TASK:-16}"
export OUTPUT_FORMAT="${OUTPUT_FORMAT:-zarr}"
export ZARR_CHUNK_SIMS="${ZARR_CHUNK_SIMS:-1}"
export COPY_BATCH_SIMS="${COPY_BATCH_SIMS:-8}"
export OVERWRITE_FINAL="${OVERWRITE_FINAL:-1}"

exec "${BASE_SCRIPT}"
