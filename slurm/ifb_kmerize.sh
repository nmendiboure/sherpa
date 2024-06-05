#!/bin/bash
#SBATCH --job-name=genomatch_job                      # Job name
#SBATCH --output=output_%j.log                        # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log                          # Standard error log
#SBATCH --ntasks=1                                    # Number of tasks (processes)
#SBATCH --cpus-per-task=64                            # Number of CPUs per task
#SBATCH --mem=36G                                     # Memory allocation (adjust as needed)
#SBATCH --time=04:00:00                               # Time limit (D-HH:MM:SS, adjust as needed)
#SBATCH --partition=fast                              # Partition to use
#SBATCH --mail-type=BEGIN,END,FAIL                    # Notifications for job start, end, and fail
#SBATCH --mail-user=nicolas.mendiboure@ens-lyon.fr    # Change this to your email

# Set home directory and data directories

DATADIR=/shared/projects/genomatch/data
INPUTDIR=$DATADIR/inputs

source ~/.bashrc

# Activate the conda environment
conda activate genomatch_env


# Log some useful information
echo "Job started on $(hostname) at $(date)"
echo "Running on ${SLURM_CPUS_PER_TASK} CPUs"
echo "Allocated memory: ${SLURM_MEM_PER_NODE} MB"

# Run the script
genomatch kmerize -g $INPUTDIR/S288c-Can1.fa -s $INPUTDIR/AD403.tsv -k 8 -p 18605 -p 18611 -p 18614 -p 18589 -t ${SLURM_CPUS_PER_TASK}

# Verify the exit status of the genomatch command
if [ $? -ne 0 ]; then
    echo "genomatch command failed. Exiting."
    exit 1
fi

echo "Kmerization job completed successfully."









