#!/bin/bash
#SBATCH --job-name=genomatch_job
#SBATCH --output=output_%j.log
#SBATCH --error=error_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24   # was 48 MPI ranks on 2 nodes: one node now; to use more, split the study (--n-shards, --n-parts)
#SBATCH --hint=nomultithread   # one worker per physical core
#SBATCH --nodes=1
#SBATCH --mem=96G
#SBATCH --time=4-00:00:00
#SBATCH --partition=long

# Set home directory and data directories
YAML=/shared/projects/genomatch2/sherpa/yaml/X/Lys2-X.yaml
FASTA=/shared/projects/genomatch2/data/inputs/S288c-Lys2.fa
KMERUS=/shared/projects/genomatch2/data/inputs/S288c-Lys2_kmerus_k8_20000bp_raw
OUTDIR=/shared/projects/genomatch2/data/outputs


export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1


# Activate the conda environment
module load conda
CONDA_ROOT=/shared/software/miniconda/
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate genomatch_env

# Setup per-node TMPDIR
NODE_TMPDIR=${TMPDIR:-/tmp}/genomatch_${SLURM_JOB_ID}
mkdir -p $NODE_TMPDIR


# Log some useful information
echo "Job started on $(hostname) at $(date)"
echo "Running ${SLURM_CPUS_PER_TASK} workers"

# Run the script
python3 -m sherpa run \
        -f $FASTA \
        -k $KMERUS \
        -y $YAML \
        -o $OUTDIR \
        -T $NODE_TMPDIR \
        -A \
        -B 4000 \
        -w "${SLURM_CPUS_PER_TASK}" \
        -C \
        -m qmc



# Verify the exit status of the sherpa command
if [ $? -ne 0 ]; then
    echo "genomatch run command failed. Exiting."
    exit 1
fi

echo "Run script of homology search complete."
