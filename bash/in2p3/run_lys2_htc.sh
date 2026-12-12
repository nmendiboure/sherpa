#!/bin/bash
#SBATCH --job-name=sherpa_job
#SBATCH --output=output_%j.log
#SBATCH --error=error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=31
#SBATCH --hint=nomultithread   # one worker per physical core
#SBATCH --mem=70G
#SBATCH --time=0-16:00:00
#SBATCH --partition=htc

YAML=/sps/lbmc/nmendibo/sherpa-src/yaml/F/Lys2-LY__r_jump.yaml
FASTA=/sps/lbmc/nmendibo/sherpa-data/inputs/S288c-Lys2.fa
KMERUS=/sps/lbmc/nmendibo/sherpa-data/inputs/S288c-Lys2_kmerus_k8_5000bp_raw
OUTDIR=/sps/lbmc/nmendibo/sherpa-data/outputs/

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1

NODE_TMPDIR=${TMPDIR:-/tmp}/sherpa_${SLURM_JOB_ID}_${SHARD_ID}
mkdir -p "$NODE_TMPDIR"

CONDA_ROOT=/pbs/home/n/nmendiboure/miniforge3
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate sherpa_env


echo "Job started on $(hostname) at $(date)"
echo "Running ${SLURM_CPUS_PER_TASK} workers"
echo "Using node TMPDIR: $NODE_TMPDIR"

# Run with output to local TMPDIR
python3 -m sherpa run \
        -f $FASTA \
        -k $KMERUS \
        -y $YAML \
        -o $OUTDIR \
	      -T $NODE_TMPDIR \
        -A \
        -w "${SLURM_CPUS_PER_TASK}" \
        -C

if [ $? -ne 0 ]; then
    echo "[$(date)] Shard ${SHARD_ID} FAILED"
    exit 1
fi


echo "Run script of homology search complete."
