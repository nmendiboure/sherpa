#!/bin/bash
#SBATCH --job-name=genomatch_job                      # Job name
#SBATCH --output=output_%j.log                        # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log                          # Standard error log
#SBATCH --ntasks=1                                    # Number of tasks (processes)
#SBATCH --cpus-per-task=24                            # Number of CPUs per task
#SBATCH --mem=36G                                     # Memory allocation (adjust as needed)
#SBATCH --time=04:00:00                               # Time limit (D-HH:MM:SS, adjust as needed)
#SBATCH --partition=E5                                # Partition to use
#SBATCH --mail-type=BEGIN,END,FAIL                    # Notifications for job start, end, and fail
#SBATCH --mail-user=nicolas.mendiboure@ens-lyon.fr    # Change this to your email

# Set home directory and data directories
HOME=/home/nmendibo
DATADIR=$HOME/Documents/data/genomatch
INPUTDIR=$DATADIR/inputs
OUTPUTDIR=$DATADIR/outputs

# Load shell configuration and activate conda environment
source $HOME/.zshrc

# Explicitly source conda.sh to ensure conda commands are available
source $HOME/miniconda3/etc/profile.d/conda.sh

# Activate the conda environment
conda activate genomatch

# Verify if conda environment is activated
if [[ "$CONDA_DEFAULT_ENV" != "genomatch" ]]; then
    echo "Failed to activate conda environment 'genomatch'. Exiting."
    exit 1
fi


# Log some useful information
echo "Job started on $(hostname) at $(date)"
echo "Running on $(nproc) CPUs"
echo "Allocated memory: ${SLURM_MEM_PER_NODE} MB"

# Run the script
genomatch kmerize -g $INPUTDIR/S288c-Lys2.fa -s $INPUTDIR/AD403.tsv -k 8 -p 18605 -p 18611 -p 18614 -p 18589 -t 24

# Verify the exit status of the genomatch command
if [ $? -ne 0 ]; then
    echo "genomatch command failed. Exiting."
    exit 1
fi

echo "Kmerization job completed successfully."
