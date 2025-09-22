#!/bin/bash
#SBATCH --job-name=genomatch_optim
#SBATCH --output=output_%j.log
#SBATCH --error=error_%j.log
#SBATCH --nodes=2
#SBATCH --ntasks=70
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:10:00
#SBATCH --partition=hpc

set -euo pipefail

# --- 1. PATH CONFIGURATION ---

# Input files on /sps
YAML=/sps/lbmc/nmendibo/genomatch-src/yaml/Lys2-X-lite.yaml
FASTA=/sps/lbmc/nmendibo/genomatch-data/inputs/S288c-Lys2.fa
KMERUS=/sps/lbmc/nmendibo/genomatch-data/inputs/S288c-Lys2_kmerus_k8_5000bp.npz
MAINPY=/sps/lbmc/nmendibo/genomatch-src/src/genomatch/main.py

# <-- 1. Define the list of parameter files as a Bash array
EXISTING_PARAMS_LIST=(
    "/sps/lbmc/nmendibo/genomatch-data/inputs/parameters-space-merged-150925.tsv"
)

# Directory for FINAL and PERMANENT results on /sps
FINAL_OUTDIR="/sps/lbmc/nmendibo/genomatch-data/outputs"
JOBID="${SLURM_JOB_ID:-manual_$$}"
JOB_OUTDIR="${FINAL_OUTDIR}/job_${JOBID}"
mkdir -p "${JOB_OUTDIR}"

# TEMPORARY and FAST workspace on /scratch, unique to this job
SCRATCH_WORKDIR="${TMPDIR}/${SLURM_JOB_ID}"

# --- CHOOSE FAST LOCAL WORKDIR (TMPDIR preferred) ---
TMPBASE="${TMPDIR:-}"
if [[ -z "${TMPBASE}" ]]; then
  TMPBASE="/tmp"
fi


# create a unique directory in the chosen base
SCRATCH_WORKDIR="$(mktemp -d "${TMPBASE}/genomatch_${USER}_${JOBID}_XXXX" 2>/dev/null || true)"
if [[ -z "${SCRATCH_WORKDIR}" || ! -d "${SCRATCH_WORKDIR}" ]]; then
  echo "ERROR: cannot create local scratch in ${TMPBASE}. Falling back to JOB_OUTDIR/tmp"
  SCRATCH_WORKDIR="${JOB_OUTDIR}/tmp"
  mkdir -p "${SCRATCH_WORKDIR}"
fi

echo "Using scratch workspace on $(hostname): ${SCRATCH_WORKDIR}"
echo "Job workspace: ${SCRATCH_WORKDIR}" > "${JOB_OUTDIR}/tmpinfo_${JOBID}.txt"
echo "hostname: $(hostname)" >> "${JOB_OUTDIR}/tmpinfo_${JOBID}.txt"
echo "date: $(date -Is)" >> "${JOB_OUTDIR}/tmpinfo_${JOBID}.txt"
echo "TMPDIR=${TMPDIR:-<unset>}" >> "${JOB_OUTDIR}/tmpinfo_${JOBID}.txt"
df -h "${SCRATCH_WORKDIR}" >> "${JOB_OUTDIR}/tmpinfo_${JOBID}.txt" 2>&1

# success marker file (created only on full success)
SUCCESS_MARKER="${SCRATCH_WORKDIR}/__JOB_SUCCESS__"

cleanup() {
    rc=$?
    # shellcheck disable=SC2317
    if [[ -f "${SUCCESS_MARKER}" ]]; then
        echo "Job succeeded (rc=${rc}). Cleaning up workspace: ${SCRATCH_WORKDIR}"
        rm -rf -- "${SCRATCH_WORKDIR}"
        echo "Cleanup complete."
    else
        echo "Job failed or incomplete (rc=${rc}). Preserving ${SCRATCH_WORKDIR} for debugging."
        echo "Partial results (if any) copied to ${JOB_OUTDIR}/FAILED_partial_snapshot/"
    fi
}
trap cleanup EXIT

# Activate Conda env (quote path)
CONDA_ROOT="/pbs/home/n/nmendiboure/miniforge3"
if [[ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "${CONDA_ROOT}/etc/profile.d/conda.sh"
  conda activate genomatch_env
else
  echo "WARNING: conda.sh not found at ${CONDA_ROOT}; continuing without activation"
fi


# --- EXECUTE THE COMPUTATION ---
echo "Starting genomatch simulation..."
echo "Output will be written to ${SCRATCH_WORKDIR}"

# <-- 2. Build the -E arguments from the array
E_ARGS=()
for param_file in "${EXISTING_PARAMS_LIST[@]}"; do
    E_ARGS+=("-E" "${param_file}")
done

# Run the script, with all output directed to /scratch
mpiexec --bind-to core --map-by core -n "${SLURM_NTASKS}" python3 $MAINPY run \
        -f $FASTA \
        -k $KMERUS \
        -y $YAML \
        -o "${SCRATCH_WORKDIR}" \
        -A \
        -P datasets \
        -C \
        --combinatorial \
        "${E_ARGS[@]}"

# Check if the python script was successful
status=$?
if [[ ${status} -ne 0 ]]; then
    echo "Python script failed with exit code ${status}. Copying partial outputs to ${JOB_OUTDIR}/FAILED_partial_snapshot/"
    mkdir -p "${JOB_OUTDIR}/FAILED_partial_snapshot"
    rsync -avh --no-g --no-p "${SCRATCH_WORKDIR}/" "${JOB_OUTDIR}/FAILED_partial_snapshot/" || true
    # exit with the same status to trigger trap and keep scratch
    exit "${status}"
fi

# --- SAVE THE RESULTS ON SUCCESS ---
echo "Computation finished. Saving results from ${SCRATCH_WORKDIR} to ${JOB_OUTDIR}"
mkdir -p "${JOB_OUTDIR}"

rsync -avh --no-g --no-p "${SCRATCH_WORKDIR}/" "${JOB_OUTDIR}/" || {
    echo "WARNING: rsync failed; leaving workspace for inspection: ${SCRATCH_WORKDIR}"
    exit 1
}

# create success marker so trap will remove local scratch
touch "${SUCCESS_MARKER}"

echo "Job finished successfully. Results are in ${JOB_OUTDIR}"
exit 0