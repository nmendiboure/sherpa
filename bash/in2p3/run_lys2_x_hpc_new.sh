#!/bin/bash
#SBATCH --job-name=genomatch_job
#SBATCH --output=output_%j.log
#SBATCH --error=error_%j.log
#SBATCH --nodes=2
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3G
#SBATCH --time=00:05:00
#SBATCH --partition=hpc

YAML=/sps/lbmc/nmendibo/genomatch-src/yaml/Lys2-X.yaml
FASTA=/sps/lbmc/nmendibo/genomatch-data/inputs/S288c-Lys2.fa
KMERUS=/sps/lbmc/nmendibo/genomatch-data/inputs/S288c-Lys2_kmerus_k8_5000bp.npz
OUTDIR=/sps/lbmc/nmendibo/genomatch-data/outputs/
MAINPY=/sps/lbmc/nmendibo/genomatch-src/src/genomatch/main.py

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1

# Setup per-node TMPDIR
NODE_TMPDIR=${TMPDIR:-/tmp}/genomatch_${SLURM_JOB_ID}
mkdir -p $NODE_TMPDIR

CONDA_ROOT=/pbs/home/n/nmendiboure/miniforge3
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate genomatch_env

echo "Job started on $(hostname) at $(date)"
echo "Running on ${SLURM_NTASKS} total tasks"
echo "Using node TMPDIR: $NODE_TMPDIR"

# Run with output to local TMPDIR
mpiexec --bind-to core --map-by core -n ${SLURM_NTASKS} python3 $MAINPY run \
        -f $FASTA \
        -k $KMERUS \
        -y $YAML \
        -o $NODE_TMPDIR \
        -A \
        -B 2000 \
        -P datasets \
        -C \
        --combinatorial \

if [ $? -ne 0 ]; then
    echo "genomatch run command failed. Exiting."
    exit 1
fi

# Consolidate results from rank 0 only
if [ $SLURM_PROCID -eq 0 ]; then
    echo "Copying results from TMPDIR to final destination..."
    mkdir -p $OUTDIR
    rsync -av --progress $NODE_TMPDIR/ $OUTDIR/
    echo "Results copied successfully."
fi

echo "Run script of homology search complete."