#!/bin/bash
#SBATCH --job-name=genomatch_job       # Job name
#SBATCH --output=output_%j.log         # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log           # Standard error log
#SBATCH --nodes=3                      # Number of nodes
#SBATCH --ntasks=48                     # Total number of tasks (MPI processes)
#SBATCH --cpus-per-task=1              # Number of CPUs per task
#SBATCH --mem=1G                      # Total memory allocation
#SBATCH --time=04:00:00                # Time limit (D-HH:MM:SS)
#SBATCH --partition=fast               # Partition to use

# Activate the conda environment
module load conda
CONDA_ROOT=/shared/software/miniconda/
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate genomatch_env


# Create a simple Python MPI program
echo 'from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank() + 1

print(f"Hello world - {rank}")' > hello_mpi.py

# Run the Python MPI program
mpirun -n ${SLURM_NTASKS} python3 hello_mpi.py

# Clean up (optional)
rm hello_mpi.py
