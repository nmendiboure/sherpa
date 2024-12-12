#!/bin/bash
#SBATCH --job-name=genomatch_job                      # Job name
#SBATCH --output=output_%j.log                        # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log                          # Standard error log
#SBATCH --ntasks=72                                   # Number of tasks (one per node, for example)
#SBATCH --nodes=4                                     # Number of nodes
#SBATCH --cpus-per-task=1                             # Number of CPUs per task
#SBATCH --mem-per-cpu=4G                              # Memory allocation per CPU
#SBATCH --time=02:00:00                               # Time limit (D-HH:MM:SS, adjust as needed)
#SBATCH --partition=fast                              # Partition to use

# Set home directory and data directories
DATADIR=/shared/projects/genomatch/data
INPUTDIR=$DATADIR/inputs
OUTDIR=$DATADIR/outputs
GENOME=$INPUTDIR/S288c-Lys2.fa
SPARSE=$INPUTDIR/AD265-266/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_20kb.mat.tsv
FRAGS=$INPUTDIR/AD265-266/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_20kb.frags.tsv
KSIZE=8

export NUMEXPR_MAX_THREADS=64

module load conda
CONDA_ROOT=/shared/software/miniconda/
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate genomatch_env


# Log some useful information
echo "Job started on $(hostname) at $(date)"
echo "Running on ${SLURM_NTASKS} total tasks"
echo "Running ${SLURM_TASKS_PER_NODE} tasks per node"
echo "Allocated memory: ${SLURM_MEM_PER_NODE} MB"

mpiexec --bind-to none --map-by core -n ${SLURM_NTASKS} genomatch kmerize -g $GENOME -s $SPARSE -f $FRAGS -k $KSIZE -o $OUTDIR -b 20kb -F

# Verify the exit status of the genomatch command
if [ $? -ne 0 ]; then
    echo "genomatch kmerize command failed. Exiting."
    exit 1
fi

echo "Kmerization job completed successfully."





