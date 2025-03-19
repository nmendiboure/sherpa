#!/bin/bash
#SBATCH --job-name=genomatch_job                      # Job name
#SBATCH --output=output_%j.log                        # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log                          # Standard error log
#SBATCH --ntasks=149                                  # Number of tasks (one per node, for example)
#SBATCH --nodes=6                                     # Number of nodes
#SBATCH --cpus-per-task=1                             # Number of CPUs per task
#SBATCH --mem-per-cpu=6G                              # Memory allocation per CPU
#SBATCH --time=4-00:00:00                             # Time limit (D-HH:MM:SS, adjust as needed)
#SBATCH --partition=long                              # Partition to use

# Set home directory and data directories

YAML=/shared/projects/genomatch2/genomatch/yaml/Can1.yaml
FASTA=/shared/projects/genomatch2/data/inputs/S288c-Can1.fa
KMERUS=/shared/projects/genomatch2/data/inputs/S288c-Can1_kmerus_20kb.npz
OUTDIR=/shared/projects/genomatch2/data/outputs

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
mpirun --bind-to core --map-by core -n ${SLURM_NTASKS} genomatch run -f $FASTA -k $KMERUS -y $YAML -o $OUTDIR -A -C -S -M 4 --combinatorial 

# Verify the exit status of the genomatch command
if [ $? -ne 0 ]; then
    echo "genomatch run command failed. Exiting."
    exit 1
fi

echo "Run script of homology search complete."






