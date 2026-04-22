#!/usr/bin/env bash
set -Eeuo pipefail

# ------------------------------------------------------------------------------
# GRAAL -> REBIN -> COOL -> (OPTIONAL BALANCE) -> MCOOL
#
# Input:
#   - fragment-level graal sparse matrix
#   - fragment list
#   - chromosome/contig table
#
# Output:
#   - rebinned .mat.tsv / .frags.tsv / .chr.tsv
#   - .cool
#   - .mcool
#
# Requirements:
#   - hicstuff
#   - cooler
# ------------------------------------------------------------------------------

# ------------------------------------------------------------------------------
# User parameters
# ------------------------------------------------------------------------------

THREADS=12

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------

# Absolute path to the directory containing this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Project data root
DATA_DIR="/home/adminico/Documents/projects-data/genomatch"

# Input / output roots
INPUTS_DIR="${DATA_DIR}/inputs"
OUTPUTS_DIR="${DATA_DIR}/outputs"

# Dataset-specific directories
DATASET_DIR="${INPUTS_DIR}/AD265-266"
GRAAL2COOL_DIR="${DATASET_DIR}/cool"

# -----------------------------------------------------------------------------
# Dataset naming
# -----------------------------------------------------------------------------

DATASET_PREFIX="AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20"
FRAGMENTS_PREFIX="S288c_chr3_DpnIIHinfI"

# -----------------------------------------------------------------------------
# Base input files
# -----------------------------------------------------------------------------

INPUT_MAT="${GRAAL2COOL_DIR}/${DATASET_PREFIX}.txt"
INPUT_FRAGS="${GRAAL2COOL_DIR}/fragments_list_${FRAGMENTS_PREFIX}.txt"
INPUT_CHROMS="${GRAAL2COOL_DIR}/info_contigs_${FRAGMENTS_PREFIX}.txt"

# -----------------------------------------------------------------------------
# Output directory and file prefix
# -----------------------------------------------------------------------------

OUTDIR="${GRAAL2COOL_DIR}"
PREFIX="${DATASET_PREFIX}"

# -----------------------------------------------------------------------------
# Binning and Balancing parameters
# -----------------------------------------------------------------------------


# Rebin resolution used to create the base .cool
BASE_BINNING="1kb"

# Multires resolutions for the final .mcool
ZOOMIFY_RESOLUTIONS="1000,2000,4000,5000,8000,10000,20000,40000"

# Balancing options
DO_BALANCE=true

# Force overwrite existing outputs
FORCE_REBIN=false
FORCE_CONVERT=false


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

ts() {
    date '+%Y-%m-%d %H:%M:%S'
}

log() {
    echo "[$(ts)] $*"
}

die() {
    echo "[$(ts)] ERROR: $*" >&2
    exit 1
}

check_dependency() {
    command -v "$1" >/dev/null 2>&1 || die "$1 not found in PATH."
}

bool_flag() {
    local value="${1}"
    local flag="${2}"
    if [[ "${value}" == "true" ]]; then
        echo "${flag}"
    fi
}

# ------------------------------------------------------------------------------
# Dependency checks
# ------------------------------------------------------------------------------

check_dependency hicstuff
check_dependency cooler

# ------------------------------------------------------------------------------
# Input checks
# ------------------------------------------------------------------------------

[[ -f "${INPUT_MAT}" ]] || die "Input matrix not found: ${INPUT_MAT}"
[[ -f "${INPUT_FRAGS}" ]] || die "Fragment list not found: ${INPUT_FRAGS}"
[[ -f "${INPUT_CHROMS}" ]] || die "Chromosome table not found: ${INPUT_CHROMS}"

mkdir -p "${OUTDIR}"

# ------------------------------------------------------------------------------
# Derived paths
# ------------------------------------------------------------------------------

REBinned_PREFIX="${OUTDIR}/${PREFIX}_${BASE_BINNING}"
COOL_PREFIX="${OUTDIR}/${PREFIX}_${BASE_BINNING}"
COOL_FILE="${COOL_PREFIX}.cool"
MCOOL_FILE="${OUTDIR}/${PREFIX}_${BASE_BINNING}.mcool"

REBIN_MAT="${REBinned_PREFIX}.mat.tsv"
REBIN_FRAGS="${REBinned_PREFIX}.frags.tsv"
REBIN_CHROMS="${REBinned_PREFIX}.chr.tsv"

# ------------------------------------------------------------------------------
# Display parameters
# ------------------------------------------------------------------------------

log "Starting GRAAL -> MCOOL pipeline"

echo "Parameters:"
echo "  [THREADS]                   ${THREADS}"
echo "  [INPUT_MAT]                 ${INPUT_MAT}"
echo "  [INPUT_FRAGS]               ${INPUT_FRAGS}"
echo "  [INPUT_CHROMS]              ${INPUT_CHROMS}"
echo "  [OUTDIR]                    ${OUTDIR}"
echo "  [PREFIX]                    ${PREFIX}"
echo "  [BASE_BINNING]              ${BASE_BINNING}"
echo "  [ZOOMIFY_RESOLUTIONS]       ${ZOOMIFY_RESOLUTIONS}"
echo "  [DO_BALANCE]                ${DO_BALANCE}"
echo "  [ZOOMIFY_WITH_BALANCE]      ${ZOOMIFY_WITH_BALANCE}"
echo "  [FORCE_REBIN]               ${FORCE_REBIN}"
echo "  [FORCE_CONVERT]             ${FORCE_CONVERT}"


# ------------------------------------------------------------------------------
# Step 1 - Rebin
# ------------------------------------------------------------------------------

log "Step 1/4 - Rebinning fragment-level matrix"

REBIN_FORCE_FLAG="$(bool_flag "${FORCE_REBIN}" "--force")"

if [[ -f "${REBIN_MAT}" && -f "${REBIN_FRAGS}" && -f "${REBIN_CHROMS}" && "${FORCE_REBIN}" != "true" ]]; then
    log "Rebin outputs already exist, skipping step 1"
else
    hicstuff rebin \
        ${REBIN_FORCE_FLAG} \
        --binning="${BASE_BINNING}" \
        --frags="${INPUT_FRAGS}" \
        --chroms="${INPUT_CHROMS}" \
        "${INPUT_MAT}" \
        "${REBinned_PREFIX}"
fi

[[ -f "${REBIN_MAT}" ]] || die "Missing rebinned matrix: ${REBIN_MAT}"
[[ -f "${REBIN_FRAGS}" ]] || die "Missing rebinned fragments: ${REBIN_FRAGS}"
[[ -f "${REBIN_CHROMS}" ]] || die "Missing rebinned chroms: ${REBIN_CHROMS}"


# ------------------------------------------------------------------------------
# Step 2 - Convert to .cool
# ------------------------------------------------------------------------------

log "Step 2/4 - Converting rebinned matrix to cooler"

CONVERT_FORCE_FLAG="$(bool_flag "${FORCE_CONVERT}" "--force")"

if [[ -f "${COOL_FILE}" && "${FORCE_CONVERT}" != "true" ]]; then
    log "Cooler file already exists, skipping step 2"
else
    hicstuff convert \
        ${CONVERT_FORCE_FLAG} \
        --frags="${REBIN_FRAGS}" \
        --chroms="${REBIN_CHROMS}" \
        "${REBIN_MAT}" \
        "${COOL_PREFIX}"
fi

[[ -f "${COOL_FILE}" ]] || die "Missing cooler file: ${COOL_FILE}"



# ------------------------------------------------------------------------------
# Step 3 - Prepare zoomify balance option
# ------------------------------------------------------------------------------

ZOOMIFY_BALANCE_FLAG=""
if [[ "${DO_BALANCE}" == "true" ]]; then
    log "Step 3/4 - Balancing will be performed during mcool zoomify"
    ZOOMIFY_BALANCE_FLAG="--balance"
else
    log "Step 3/4 - Skipping balancing"
fi

# ------------------------------------------------------------------------------
# Step 4 - Zoomify to .mcool
# ------------------------------------------------------------------------------

log "Step 4/4 - Zoomifying cooler to mcool"

cooler zoomify \
    ${ZOOMIFY_BALANCE_FLAG} \
    --nproc "${THREADS}" \
    --resolutions "${ZOOMIFY_RESOLUTIONS}" \
    --out "${MCOOL_FILE}" \
    "${COOL_FILE}"

[[ -f "${MCOOL_FILE}" ]] || die "Missing mcool file: ${MCOOL_FILE}"

log "Done"
log "Output mcool: ${MCOOL_FILE}"
