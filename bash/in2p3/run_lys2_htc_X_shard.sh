#!/bin/bash
#SBATCH --job-name=sherpa_X_shard
#SBATCH --output=output_%A_%a.log
#SBATCH --error=error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=52
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH --partition=htc
# --array is set by submit_lys2_htc_X_array.sh

set -euo pipefail

# ---- Study config (passed via --export=ALL by the submit wrapper) ----
: "${STUDY_NAME:?STUDY_NAME must be set}"
: "${N_SHARDS:?N_SHARDS must be set}"
: "${BUDGET_PER_SHARD:?BUDGET_PER_SHARD must be set}"
: "${SLURM_ARRAY_TASK_ID:?Must be run as a SLURM job array}"

SHARD_ID=$SLURM_ARRAY_TASK_ID
BATCH_NAME=${STUDY_NAME}/shard_${SHARD_ID}

YAML=/sps/lbmc/nmendibo/sherpa-src/yaml/X/Lys2-LY-X.yaml
FASTA=/sps/lbmc/nmendibo/sherpa-data/inputs/S288c-Lys2.fa
KMERUS=/sps/lbmc/nmendibo/sherpa-data/inputs/S288c-Lys2_kmerus_k8_5000bp.npz
OUTDIR=/sps/lbmc/nmendibo/sherpa-data/outputs/
MAINPY=/sps/lbmc/nmendibo/sherpa-src/src/sherpa/main.py

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1

NODE_TMPDIR=${TMPDIR:-/tmp}/sherpa_${SLURM_JOB_ID}_${SHARD_ID}
mkdir -p "$NODE_TMPDIR"

CONDA_ROOT=/pbs/home/n/nmendiboure/miniforge3
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate genomatch_env

echo "[$(date)] Shard ${SHARD_ID}/$((N_SHARDS - 1)) on $(hostname)"
echo "          BATCH_NAME=${BATCH_NAME}"
echo "          BUDGET=${BUDGET_PER_SHARD}  ntasks=${SLURM_NTASKS}  TMP=${NODE_TMPDIR}"

mpiexec --bind-to core --map-by core -n "${SLURM_NTASKS}" python3 "$MAINPY" run \
        -f "$FASTA" \
        -k "$KMERUS" \
        -y "$YAML" \
        -o "$OUTDIR" \
        -T "$NODE_TMPDIR" \
        -N "$BATCH_NAME" \
        -A \
        -B "$BUDGET_PER_SHARD" \
        -P datasets \
        -C \
        -m qmc \
        --shard-id "$SHARD_ID" \
        --n-shards "$N_SHARDS"

if [ $? -ne 0 ]; then
    echo "[$(date)] Shard ${SHARD_ID} FAILED"
    exit 1
fi

echo "[$(date)] Shard ${SHARD_ID} DONE"
