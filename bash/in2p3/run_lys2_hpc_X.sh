#!/bin/bash
#SBATCH --job-name=sherpa_job
#SBATCH --output=output_%j.log
#SBATCH --error=error_%j.log
#SBATCH --nodes=2
#SBATCH --ntasks=97
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-node=192G
#SBATCH --time=3-00:00:00
#SBATCH --partition=hpc

# Set home directory and data directories
YAML=/sps/lbmc/nmendibo/sherpa-src/yaml/X/Lys2-LY-X.yaml
FASTA=/sps/lbmc/nmendibo/sherpa-data/inputs/S288c-Lys2.fa
KMERUS=/sps/lbmc/nmendibo/sherpa-data/inputs/S288c-Lys2_kmerus_k8_5000bp.npz
OUTDIR=/sps/lbmc/nmendibo/sherpa-data/outputs/
MAINPY=/sps/lbmc/nmendibo/sherpa-src/src/sherpa/main.py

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
        -B 4000 \
        -P datasets \
        -C \
        -m qmc

# Verify the exit status of the sherpa command
if [ $? -ne 0 ]; then
    echo "SHERPA run command failed. Exiting."
    exit 1
fi

echo "Run script of homology search complete."