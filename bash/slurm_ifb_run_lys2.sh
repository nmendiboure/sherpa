  GNU nano 4.8                                                             bash/slurm_ifb_run_lys2.sh
#!/bin/bash
#SBATCH --job-name=genomatch_job                      # Job name
#SBATCH --output=output_%j.log                        # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log                          # Standard error log
#SBATCH --ntasks=200                                  # Number of tasks (one per node, for example)
#SBATCH --nodes=8                                     # Number of nodes
#SBATCH --cpus-per-task=1                             # Number of CPUs per task
#SBATCH --mem-per-cpu=5G                              # Memory allocation per CPU
#SBATCH --time=6-00:00:00                             # Time limit (D-HH:MM:SS, adjust as needed)
#SBATCH --partition=long                              # Partition to use

# Set home directory and data directories

YAML=/shared/projects/genomatch2/genomatch/yaml/Lys2-X.yaml
FASTA=/shared/projects/genomatch2/data/inputs/S288c-Lys2.fa
KMERUS=/shared/projects/genomatch2/data/inputs/S288c-Lys2_kmerus_20kb.npz
OUTDIR=/shared/projects/genomatch2/data/outputs
MAINPY=/shared/projects/genomatch2/genomatch/src/genomatch/main.py

export NUMEXPR_MAX_THREADS=64

module load conda
CONDA_ROOT=/shared/software/miniconda/
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate genomatch_env

# Log some useful information
echo "Job started on $(hostname) at $(date)"
echo "Running on ${SLURM_NTASKS} total tasks"
echo "Running ${SLURM_TASKS_PER_NODE} tasks per node"

# Run the script
mpiexec --bind-to core --map-by core -n ${SLURM_NTASKS} python3 $MAINPY run -f $FASTA -k $KMERUS -y $YAML -o $OUTDIR -A -C -S -M 4 --combinatorial  --keep-all-stats

# Verify the exit status of the genomatch command
if [ $? -ne 0 ]; then
    echo "genomatch run command failed. Exiting."
    exit 1
fi

echo "Run script of homology search complete."
