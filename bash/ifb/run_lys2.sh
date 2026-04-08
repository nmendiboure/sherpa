#!/bin/bash
#SBATCH --job-name=genomatch_job
#SBATCH --output=output_%j.log
#SBATCH --error=error_%j.log
#SBATCH --ntasks=48
#SBATCH --nodes=2
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=4-00:00:00
#SBATCH --partition=long

# Set home directory and data directories
YAML=/shared/projects/genomatch2/genomatch/yaml/X/Lys2-X.yaml
FASTA=/shared/projects/genomatch2/data/inputs/S288c-Lys2.fa
KMERUS=/shared/projects/genomatch2/data/inputs/S288c-Lys2_kmerus_k8_20000bp.npz
OUTDIR=/shared/projects/genomatch2/data/outputs
MAINPY=/shared/projects/genomatch2/genomatch/src/genomatch/main.py


export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1


# Activate the conda environment
module load conda
CONDA_ROOT=/shared/software/miniconda/
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate genomatch_env

# Setup per-node TMPDIR
NODE_TMPDIR=${TMPDIR:-/tmp}/genomatch_${SLURM_JOB_ID}
mkdir -p $NODE_TMPDIR


# Log some useful information
echo "Job started on $(hostname) at $(date)"
echo "Running on ${SLURM_NTASKS} total tasks"
echo "Running ${SLURM_TASKS_PER_NODE} tasks per node"

# Run the script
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
        -m sobol



# Verify the exit status of the genomatch command
if [ $? -ne 0 ]; then
    echo "genomatch run command failed. Exiting."
    exit 1
fi

echo "Run script of homology search complete."
