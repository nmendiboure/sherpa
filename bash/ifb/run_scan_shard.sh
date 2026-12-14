#!/bin/bash
# One shard of a Sobol scan (one block of the Sobol design), one node.
# Submitted as a job array by submit_scan.sh, which exports YAML, STUDY_NAME,
# N_SHARDS, POINTS_PER_SHARD and CURSOR_OFFSET. Edit the block below once.
#SBATCH --job-name=sherpa_scan
#SBATCH --output=output_%A_%a.log
#SBATCH --error=error_%A_%a.log
#SBATCH --account=genomatch2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=54
#SBATCH --hint=nomultithread   # one worker per physical core
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH --partition=fast

set -euo pipefail

# ---- Edit once for your account ----------------------------------------------------------
SHERPA_SRC=${SHERPA_SRC:-/shared/projects/genomatch2/sherpa-src}   # the clone (pip install -e .), resources unpacked, kmerus built
OUTDIR=${OUTDIR:-/shared/projects/genomatch2/sherpa-data/outputs}   # large storage
CONDA_ROOT=${CONDA_ROOT:-/shared/home/nmendiboure/miniforge3}
CONDA_ENV=${CONDA_ENV:-sherpa_env}
: "${YAML:?set by submit_scan.sh}"
: "${STUDY_NAME:?set by submit_scan.sh}"
: "${N_SHARDS:?set by submit_scan.sh}"
: "${POINTS_PER_SHARD:?set by submit_scan.sh}"
: "${SLURM_ARRAY_TASK_ID:?run it as a job array, through submit_scan.sh}"
CURSOR_OFFSET=${CURSOR_OFFSET:-0}
SHARD_ID=$SLURM_ARRAY_TASK_ID
BATCH_NAME=$STUDY_NAME/shard_$SHARD_ID

# ---- Below this line, nothing to edit ----------------------------------------------------
STEM=$(basename "$YAML" .yaml)
GENOME=${GENOME:-S288c-${STEM%%_*}}   # the donors: what comes before the first "_"
FASTA=${FASTA:-$(find "$SHERPA_SRC/resources/genomes" -name "$GENOME.fa" -print -quit)}
KMERUS=${KMERUS:-$SHERPA_SRC/resources/kmerus/${GENOME}_kmerus_k8_5000bp_raw}

# one thread per worker: the workers already fill the cores
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

# write on the node's local disk when the cluster gives one ($TMPDIR), move <uid>.tar at the end
TMP_ARGS=()
if [ -n "${TMPDIR:-}" ]; then
    NODE_TMP="$TMPDIR/sherpa_${SLURM_JOB_ID}_${SHARD_ID}"
    mkdir -p "$NODE_TMP"
    TMP_ARGS=(-T "$NODE_TMP")
fi

echo "[$(date)] Shard ${SHARD_ID}/$((N_SHARDS - 1)) on $(hostname), ${SLURM_CPUS_PER_TASK} workers"
echo "          yaml   $YAML"
echo "          genome $FASTA"
echo "          kmerus $KMERUS"
echo "          batch  $OUTDIR/$BATCH_NAME"

if ! python3 -m sherpa scan \
        -f "$FASTA" \
        -k "$KMERUS" \
        -y "$YAML" \
        -o "$OUTDIR" \
        -N "$BATCH_NAME" \
        -p "$POINTS_PER_SHARD" \
        -c "$CURSOR_OFFSET" \
        --shard-id "$SHARD_ID" \
        --n-shards "$N_SHARDS" \
        -w "$SLURM_CPUS_PER_TASK" \
        -A -C "${TMP_ARGS[@]}"; then
    echo "[$(date)] Shard ${SHARD_ID}/$((N_SHARDS - 1)) FAILED"
    exit 1
fi
echo "[$(date)] Shard ${SHARD_ID}/$((N_SHARDS - 1)) DONE"
