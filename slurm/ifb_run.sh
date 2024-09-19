#!/bin/bash
#SBATCH --job-name=genomatch_job                      # Job name
#SBATCH --output=output_%j.log                        # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log                          # Standard error log
<<<<<<< HEAD
#SBATCH --ntasks=192                                  # Number of tasks (one per node, for example)
#SBATCH --nodes=8-14                                 # Number of nodes
#SBATCH --cpus-per-task=1                             # Number of CPUs per task
#SBATCH --mem-per-cpu=6G                              # Memory allocation per CPU
=======
#SBATCH --ntasks=108                                   # Number of tasks (one per node, for example)
#SBATCH --nodes=6                                     # Number of nodes
#SBATCH --cpus-per-task=1                             # Number of CPUs per task
#SBATCH --mem-per-cpu=3G                              # Memory allocation per CPU
>>>>>>> 053e5990a93a164e9f1e8a49705c6f694c4a10fa
#SBATCH --time=4-00:00:00                             # Time limit (D-HH:MM:SS, adjust as needed)
#SBATCH --partition=long                              # Partition to use

# Set home directory and data directories

CONFIG=/shared/projects/genomatch/genomatch/yaml/Lys2-multi.yaml
GENOME=/shared/projects/genomatch/data/inputs/S288c-Lys2.fa
KMERUS=/shared/projects/genomatch/data/inputs/S288c-Lys2_kmerus_20kb.npz
OUTDIR=/shared/projects/genomatch/data/outputs

export NUMEXPR_MAX_THREADS=64

source ~/.bashrc

# Activate the conda environment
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
