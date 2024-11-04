#!/bin/bash
#SBATCH --job-name=genomatch_job                      # Job name
#SBATCH --output=output_%j.log                        # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log                          # Standard error log
#SBATCH --ntasks=212                                  # Number of tasks (one per node, for example)
#SBATCH --nodes=7-10                                  # Number of nodes
#SBATCH --cpus-per-task=1                             # Number of CPUs per task
#SBATCH --mem-per-cpu=7G                              # Memory allocation per CPU
#SBATCH --time=4-12:00:00                             # Time limit (D-HH:MM:SS, adjust as needed)
#SBATCH --partition=long                              # Partition to use

# Set home directory and data directories

CONFIG=/shared/projects/genomatch/genomatch/yaml/Lys2-multi.yaml
GENOME=/shared/projects/genomatch/data/inputs/S288c-Lys2.fa
KMERUS=/shared/projects/genomatch/data/inputs/S288c-Lys2_kmerus_20kb.npz
OUTDIR=/shared/projects/genomatch/data/outputs

export NUMEXPR_MAX_THREADS=64

module load conda
CONDA_ROOT=/shared/software/miniconda/
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate genomatch_env


# Log some useful information
# Log some useful information
echo "Job started on $(hostname) at $(date)"
echo "Running on ${SLURM_NTASKS} total tasks"
echo "Running ${SLURM_TASKS_PER_NODE} tasks per node"
echo "Allocated memory: ${SLURM_MEM_PER_NODE} MB"

# Run the script
mpiexec --bind-to none --map-by slot -n ${SLURM_NTASKS} genomatch run -g $GENOME -k $KMERUS -c $CONFIG -o $OUTDIR

# Verify the exit status of the genomatch command
if [ $? -ne 0 ]; then
    echo "genomatch run command failed. Exiting."
    exit 1
fi

echo "Run script of homology search complete."






