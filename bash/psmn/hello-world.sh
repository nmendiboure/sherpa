#!/bin/bash
#SBATCH --job-name=genomatch_job
#SBATCH --output=output_%j.log
#SBATCH --error=error_%j.log
#SBATCH --partition=Epyc
#SBATCH --time=0-01:00:00
#SBATCH --nodes=2
#SBATCH --ntasks=192
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread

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
