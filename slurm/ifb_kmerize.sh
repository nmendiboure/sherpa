#!/bin/bash
#SBATCH --job-name=genomatch_job                      # Job name
#SBATCH --output=output_%j.log                        # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log                          # Standard error log
#SBATCH --nodes=1                                     # Number of nodes
#SBATCH --ntasks=8                                    # Total number of tasks (should match the number of tasks per node)
#SBATCH --ntasks-per-node=8                           # Number of tasks per node
#SBATCH --cpus-per-task=1                             # Number of CPUs per task
#SBATCH --mem=32G                                     # Total memory allocation (adjust as needed)
#SBATCH --time=04:00:00                               # Time limit (D-HH:MM:SS, adjust as needed)
#SBATCH --partition=fast                              # Partition to use
#SBATCH --mail-type=BEGIN,END,FAIL                    # Notifications for job start, end, and fail
#SBATCH --mail-user=nicolas.mendiboure@ens-lyon.fr    # Change this to your email


# Set home directory and data directories
DATADIR=/shared/projects/genomatch/data
INPUTDIR=$DATADIR/inputs
GENOME=$INPUTDIR/S288c-Lys2.fa
SPARSE=$INPUTDIR/AD265-266/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20.txt
FRAGS=$INPUTDIR/AD265-266/fragments_list_S288c_chr3_DpnIIHinfI.txt
CHROM=$INPUTDIR/AD265-266/info_contigs_S288c_chr3_DpnIIHinfI.txt
K=8

source ~/.bashrc

# Activate the conda environment
conda activate genomatch_env

module load openmpi

# Log some useful information
echo "Job started on $(hostname) at $(date)"
echo "Running on ${SLURM_NTASKS} total tasks"
echo "Running ${SLURM_TASKS_PER_NODE} tasks per node"
echo "Allocated memory: ${SLURM_MEM_PER_NODE} MB"

# Run the script
mpiexec --bind-to core -np ${SLURM_NTASKS} genomatch kmerize -g $GENOME -s $SPARSE -f $FRAGS -c $CHROM -k $K -b 20kb -F


# Verify the exit status of the genomatch command
if [ $? -ne 0 ]; then
    echo "genomatch kmerize command failed. Exiting."
    exit 1
fi

echo "Kmerization job completed successfully."
