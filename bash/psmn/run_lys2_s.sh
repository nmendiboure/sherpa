#!/bin/bash
#SBATCH --job-name=genomatch_job                      # Job name
#SBATCH --output=output_%j.log                        # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log                          # Standard error log
#SBATCH --ntasks=48                                   # Number of tasks (one per node, for example)
#SBATCH --nodes=2                                     # Number of nodes
#SBATCH --cpus-per-task=1                             # Number of CPUs per task
#SBATCH --mem-per-cpu=4G                              # Memory allocation per CPU
#SBATCH --time=0-00:10:00                             # Time limit (D-HH:MM:SS, adjust as needed)
#SBATCH --partition=Cascade                              # Partition to use

# Set home directory and data directories

GM_INDIR=/home/nmendibo/Documents/genomatch-data/inputs
GM_OUTDIR=/home/nmendibo/Documents/genomatch-data/outputs
GM_SRC=/home/nmendibo/Documents/genomatch-src/genomatch

YAML=$GM_SRC/yaml/Lys2-LY-X.yaml
FASTA=$GM_INDIR//S288c-Lys2.fa
KMERUS=$GM_INDIR/S288c-Lys2_kmerus_k8_5000bp.npz
MAINPY=$GM_SRC/src/genomatch/main.py

export NUMEXPR_MAX_THREADS=64

module load conda
CONDA_ROOT=/scratch/Cascade/nmendibo/miniforge3/
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate genomatch_env

# Log some useful information
echo "Job started on $(hostname) at $(date)"
echo "Running on ${SLURM_NTASKS} total tasks"
echo "Running ${SLURM_TASKS_PER_NODE} tasks per node"

# Run the script
mpiexec --bind-to core --map-by core -n ${SLURM_NTASKS} \
  python3 $MAINPY run \
  -f $FASTA \
  -k $KMERUS \
  -y $YAML \
  -o $GM_OUTDIR \
  -A \
  -P datasets \
  -C


# Verify the exit status of the genomatch command
if [ $? -ne 0 ]; then
    echo "genomatch run command failed. Exiting."
    exit 1
fi

echo "Run script of homology search complete."
