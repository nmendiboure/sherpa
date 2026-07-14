#!/bin/bash
#SBATCH --job-name=sherpa_qmc_shard
#SBATCH --output=output_%A_%a.log
#SBATCH --error=error_%A_%a.log
#SBATCH --account=genomatch2
#SBATCH --nodes=1
#SBATCH --ntasks=54
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH --partition=fast
# --array is set by submit_qmc.sh

set -euo pipefail

# ---- Study config (passed via --export=ALL by the submit wrapper) ----
: "${STUDY_NAME:?STUDY_NAME must be set}"
: "${N_SHARDS:?N_SHARDS must be set}"
: "${BUDGET_PER_SHARD:?BUDGET_PER_SHARD must be set}"
: "${SLURM_ARRAY_TASK_ID:?Must be run as a SLURM job array}"

# Optional chunk offset into the Sobol stream for continuation studies
# (exported by submit_qmc.sh). Defaults to 0 for a fresh study.
CURSOR_OFFSET=${CURSOR_OFFSET:-0}

# Optional explicit stride (Sobol points per shard), exported by the wrapper as
# a power of 2. If unset, the code defaults to next_pow2(3 * BUDGET_PER_SHARD).
STRIDE_ARG=""
if [ -n "${STRIDE:-}" ]; then
    STRIDE_ARG="--stride ${STRIDE}"
fi

SHARD_ID=$SLURM_ARRAY_TASK_ID
BATCH_NAME=${STUDY_NAME}/shard_${SHARD_ID}

YAML=/shared/projects/genomatch2/sherpa-src/yaml/X/Lys2-LY-X1.yaml
FASTA=/shared/projects/genomatch2/sherpa-data/inputs/S288c-Lys2.fa
KMERUS=/shared/projects/genomatch2/sherpa-data/inputs/S288c-Lys2_kmerus_k8_10000bp_raw.npz
OUTDIR=/shared/projects/genomatch2/sherpa-data/outputs/
MAINPY=/shared/projects/genomatch2/sherpa-src/src/sherpa/main.py

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1

NODE_TMPDIR=${TMPDIR:-/tmp}/sherpa_${SLURM_JOB_ID}_${SHARD_ID}
mkdir -p "$NODE_TMPDIR"

CONDA_ROOT=/shared/home/nmendiboure/miniforge3
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate sherpa_env

echo "[$(date)] Shard ${SHARD_ID}/$((N_SHARDS - 1)) on $(hostname)"
echo "          BATCH_NAME=${BATCH_NAME}"
echo "          BUDGET=${BUDGET_PER_SHARD}  CURSOR_OFFSET=${CURSOR_OFFSET}  STRIDE=${STRIDE:-auto}  ntasks=${SLURM_NTASKS}  TMP=${NODE_TMPDIR}"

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
        -c "$CURSOR_OFFSET" \
        --shard-id "$SHARD_ID" \
        --n-shards "$N_SHARDS" \
        $STRIDE_ARG

if [ $? -ne 0 ]; then
    echo "[$(date)] Shard ${SHARD_ID} FAILED"
    exit 1
fi

echo "[$(date)] Shard ${SHARD_ID} DONE"
