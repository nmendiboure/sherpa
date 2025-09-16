#!/bin/bash
#SBATCH --job-name=genomatch_optim
#SBATCH --output=output_%j.log
#SBATCH --error=error_%j.log
#SBATCH --nodes=2
#SBATCH --ntasks=70
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=1-00:00:00
#SBATCH --partition=hpc

# --- 1. PATH CONFIGURATION ---

# Input files on /sps
YAML=/sps/lbmc/nmendibo/genomatch-src/yaml/Lys2-X.yaml
FASTA=/sps/lbmc/nmendibo/genomatch-data/inputs/S288c-Lys2.fa
KMERUS=/sps/lbmc/nmendibo/genomatch-data/inputs/S288c-Lys2_kmerus_k8_5000bp.npz
MAINPY=/sps/lbmc/nmendibo/genomatch-src/src/genomatch/main.py

# <-- 1. Define the list of parameter files as a Bash array
EXISTING_PARAMS_LIST=(
    "/sps/lbmc/nmendibo/genomatch-data/inputs/parameters-space-merged-150925.tsv"
)

# Directory for FINAL and PERMANENT results on /sps
FINAL_OUTDIR="/sps/lbmc/nmendibo/genomatch-data/outputs"

# TEMPORARY and FAST workspace on /scratch, unique to this job
SCRATCH_WORKDIR="/scratch/${USER}/${SLURM_JOB_ID}"


# --- 2. ENVIRONMENT SETUP ---

# Create the workspace on the compute node
echo "Creating workspace on $(hostname): ${SCRATCH_WORKDIR}"
mkdir -p "${SCRATCH_WORKDIR}"

# Set up an automatic cleanup trap
cleanup() {
    echo "Cleaning up workspace: ${SCRATCH_WORKDIR}"
    rm -rf "${SCRATCH_WORKDIR}"
    echo "Cleanup complete."
}
trap cleanup EXIT

# Activate the Conda environment
CONDA_ROOT=/pbs/home/n/nmendiboure/miniforge3
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate genomatch_env

export NUMEXPR_MAX_THREADS=64


# --- 3. EXECUTE THE COMPUTATION ---

echo "Starting genomatch simulation..."
echo "Output will be written to ${SCRATCH_WORKDIR}"

# <-- 2. Build the -E arguments from the array
E_ARGS=()
for param_file in "${EXISTING_PARAMS_LIST[@]}"; do
    E_ARGS+=("-E" "${param_file}")
done

# Run the script, with all output directed to /scratch
mpiexec --bind-to core --map-by core -n ${SLURMS_NTASKS} python3 $MAINPY run \
        -f $FASTA \
        -k $KMERUS \
        -y $YAML \
        -o "${SCRATCH_WORKDIR}" \
        -A \
        -B 5000 \
        -S \
        -M 2 \
        -C \
        --combinatorial \
        "${E_ARGS[@]}"

# Check if the python script was successful
status=$?
if [ $status -ne 0 ]; then
    echo "Python script failed with exit code $status. Exiting."
    exit $status
fi


# --- 4. SAVE THE RESULTS ---

echo "Computation finished. Saving results from ${SCRATCH_WORKDIR} to ${FINAL_OUTDIR}"

# Copy the important results to permanent storage
rsync -avh --no-g --no-p "${SCRATCH_WORKDIR}/" "${FINAL_OUTDIR}/"

echo "Job finished successfully. Results are in ${FINAL_OUTDIR}"