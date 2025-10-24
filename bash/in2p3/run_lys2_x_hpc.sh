#!/bin/bash
#SBATCH --job-name=genomatch_job                      # Job name
#SBATCH --output=output_%j.log                        # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log                          # Standard error log
#SBATCH --nodes=1
#SBATCH --ntasks=60
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --partition=hpc

# Set home directory and data directories
YAML=/sps/lbmc/nmendibo/genomatch-src/yaml/Lys2-X.yaml
FASTA=/sps/lbmc/nmendibo/genomatch-data/inputs/S288c-Lys2.fa
KMERUS=/sps/lbmc/nmendibo/genomatch-data/inputs/S288c-Lys2_kmerus_k8_5000bp.npz
OUTDIR=/sps/lbmc/nmendibo/genomatch-data/outputs/
MAINPY=/sps/lbmc/nmendibo/genomatch-src/src/genomatch/main.py

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1


# Setup per-node TMPDIR
NODE_TMPDIR=${TMPDIR:-/tmp}/genomatch_${SLURM_JOB_ID}
mkdir -p $NODE_TMPDIR


# Activate the conda environment
CONDA_ROOT=/pbs/home/n/nmendiboure/miniforge3
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate genomatch_env

# Log some useful information
echo "Job started on $(hostname) at $(date)"
echo "Running on ${SLURM_NTASKS} total tasks"
echo "Running ${SLURM_TASKS_PER_NODE} tasks per node"

# Run the script
mpiexec --bind-to core --map-by core -n ${SLURM_NTASKS} python3 $MAINPY run \
        -f $FASTA \
        -k $KMERUS \
        -y $YAML \
        -o $OUTDIR \
        -T $NODE_TMPDIR \
        -A \
        -B 1200 \
        -P datasets \
        -C \
        --combinatorial \
        -E /sps/lbmc/nmendibo/genomatch-data/inputs/parameters-space-merged-150925.tsv


# Verify the exit status of the genomatch command
if [ $? -ne 0 ]; then
    echo "genomatch run command failed. Exiting."
    exit 1
fi

echo "Run script of homology search complete."