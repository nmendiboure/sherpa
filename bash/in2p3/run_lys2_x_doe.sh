#!/bin/bash
#SBATCH --job-name=genomatch_job                      # Job name
#SBATCH --output=output_%j.log                        # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log                          # Standard error log
#SBATCH --ntasks=128                                   # Number of tasks (one per node, for example)
#SBATCH --nodes=6                                     # Number of nodes
#SBATCH --cpus-per-task=1                             # Number of CPUs per task
#SBATCH --mem-per-cpu=6G                              # Memory allocation per CPU
#SBATCH --time=5-00:00:00                             # Time limit (D-HH:MM:SS, adjust as needed)
#SBATCH --partition=hpc                              # Partition to use

# Set home directory and data directories
YAML=/sps/lbmc/nmendibo/genomatch-src/yaml/Lys2-X.yaml
FASTA=/sps/lbmc/nmendibo/genomatch-data/inputs/S288c-Lys2.fa
KMERUS=/sps/lbmc/nmendibo/genomatch-data/inputs/S288c-Lys2_kmerus_k8_5000bp.npz
OUTDIR=/sps/lbmc/nmendibo/genomatch-data/outputs
MAINPY=/sps/lbmc/nmendibo/genomatch-src/src/genomatch/main.py

export NUMEXPR_MAX_THREADS=64

# Activate the conda environment
CONDA_ROOT=/pbs/home/n/nmendiboure/miniforge3
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate genomatch_env

# Log some useful information
echo "Job started on $(hostname) at $(date)"
echo "Running on ${SLURM_NTASKS} total tasks"
echo "Running ${SLURM_TASKS_PER_NODE} tasks per node"

# Run the script
mpiexec --bind-to core --map-by core -n ${SLURM_NTASKS} python3 $MAINPY run -f $FASTA -k $KMERUS -y $YAML -o $OUTDIR -A -B 3600 -C -S -M 4 --combinatorial  --keep-all-stats

# Verify the exit status of the genomatch command
if [ $? -ne 0 ]; then
    echo "genomatch run command failed. Exiting."
    exit 1
fi

echo "Run script of homology search complete."
