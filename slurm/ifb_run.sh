#!/bin/bash
#SBATCH --job-name=genomatch_job                      # Job name
#SBATCH --output=output_%j.log                        # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log                          # Standard error log
#SBATCH --ntasks=4                                    # Number of tasks (one per node, for example)
#SBATCH --nodes=4
#SBATCH --cpus-per-task=4                             # Number of CPUs per task (assuming 24 CPUs per node)
#SBATCH --mem-per-cpu=4096MB                          # Memory allocation per CPU
#SBATCH --time=4-06:00:00                             # Time limit (D-HH:MM:SS, adjust as needed)
#SBATCH --partition=long                              # Partition to use
#SBATCH --mail-type=BEGIN,END,FAIL                    # Notifications for job start, end, and fail
#SBATCH --mail-user=nicolas.mendiboure@ens-lyon.fr    # Change this to your email

# Set home directory and data directories

CONFIG=/shared/projects/genomatch/genomatch/yaml/CAN1-multi.yaml
GENOME=/shared/projects/genomatch/data/inputs/S288c-Can1.fa
KMERUS=/shared/projects/genomatch/data/inputs/S288c-Can1_kmerus_20kb.pkl
OUTPUT=/shared/projects/genomatch/data/outputs

N_THREADS=$(( ${SLURM_NTASKS} * ${SLURM_CPUS_PER_TASK} ))

source ~/.bashrc

# Activate the conda environment
conda activate genomatch_env

# Log some useful information
echo "Job started on $(hostname) at $(date)"
echo "Running on ${SLURM_CPUS_PER_TASK} CPUs"
echo "Allocated memory: ${SLURM_MEM_PER_NODE} MB"

# Run the script
genomatch run -c $CONFIG -g $GENOME -k $KMERUS -o $OUTPUT -t $N_THREADS

# Verify the exit status of the genomatch command
if [ $? -ne 0 ]; then
    echo "genomatch run command failed. Exiting."
    exit 1
fi

echo "Run script of homology search complete."
