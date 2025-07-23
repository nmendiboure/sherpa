#!/bin/bash
#SBATCH --job-name=genomatch_job                      # Job name
#SBATCH --output=output_%j.log                        # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log                          # Standard error log
#SBATCH --ntasks=16                                   # Number of tasks (one per node, for example)
#SBATCH --nodes=2                                     # Number of nodes
#SBATCH --cpus-per-task=1                             # Number of CPUs per task
#SBATCH --mem-per-cpu=1G                              # Memory allocation per CPU
#SBATCH --time=0-01:00:00                             # Time limit (D-HH:MM:SS, adjust as needed)
#SBATCH --partition=hpc                              # Partition to use


# Activate the conda environment
CONDA_ROOT=/pbs/home/n/nmendiboure/miniforge3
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
