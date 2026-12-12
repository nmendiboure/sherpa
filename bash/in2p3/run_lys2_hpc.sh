#!/bin/bash
#SBATCH --job-name=sherpa_job
#SBATCH --output=output_%j.log
#SBATCH --error=error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40   # was 81 MPI ranks on 2 nodes: one node now; to use more, split the study (--n-shards, --n-parts)
#SBATCH --hint=nomultithread   # one worker per physical core
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH --partition=hpc

# Set home directory and data directories
YAML=/sps/lbmc/nmendibo/sherpa-src/yaml/F/Lys2-LY__r_on__r_off1.yaml
FASTA=/sps/lbmc/nmendibo/sherpa-data/inputs/S288c-Lys2.fa
KMERUS=/sps/lbmc/nmendibo/sherpa-data/inputs/S288c-Lys2_kmerus_k8_10000bp_raw
OUTDIR=/sps/lbmc/nmendibo/sherpa-data/outputs/

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1


# Setup per-node TMPDIR
NODE_TMPDIR=${TMPDIR:-/tmp}/sherpa_${SLURM_JOB_ID}
mkdir -p $NODE_TMPDIR


# Activate the conda environment
CONDA_ROOT=/pbs/home/n/nmendiboure/miniforge3
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate sherpa_env

# Log some useful information
echo "Job started on $(hostname) at $(date)"
echo "Running ${SLURM_CPUS_PER_TASK} workers"

# Run the script
python3 -m sherpa run \
        -f $FASTA \
        -k $KMERUS \
        -y $YAML \
        -o $OUTDIR \
        -T $NODE_TMPDIR \
        -A \
        -w "${SLURM_CPUS_PER_TASK}" \
        -C

# Verify the exit status of the sherpa command
if [ $? -ne 0 ]; then
    echo "SHERPA run command failed. Exiting."
    exit 1
fi

echo "Run script of homology search complete."