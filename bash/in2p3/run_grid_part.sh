#!/bin/bash
# One part of a factorial grid (every N_PARTS-th point), one node.
# Submitted as a job array by submit_grid.sh, which exports YAML, STUDY_NAME and N_PARTS and
# sets --cpus-per-task. Edit the block below once.
#SBATCH --job-name=sherpa_grid
#SBATCH --output=output_%A_%a.log
#SBATCH --error=error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --hint=nomultithread   # one worker per physical core
#SBATCH --mem=110G
#SBATCH --time=1-00:00:00
#SBATCH --partition=htc

set -euo pipefail

# ---- Edit once for your account ----------------------------------------------------------
SHERPA_SRC=${SHERPA_SRC:-/sps/lbmc/nmendibo/sherpa-src}   # the clone (pip install -e .), resources unpacked, kmerus built
OUTDIR=${OUTDIR:-/sps/lbmc/nmendibo/sherpa-data/outputs}   # large storage
CONDA_ROOT=${CONDA_ROOT:-/pbs/home/n/nmendiboure/miniforge3}
CONDA_ENV=${CONDA_ENV:-sherpa_env}
: "${YAML:?set by submit_grid.sh}"
: "${STUDY_NAME:?set by submit_grid.sh}"
: "${N_PARTS:?set by submit_grid.sh}"
: "${SLURM_ARRAY_TASK_ID:?run it as a job array, through submit_grid.sh}"
PART_ID=$SLURM_ARRAY_TASK_ID
BATCH_NAME=$STUDY_NAME/part_$PART_ID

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
    NODE_TMP="$TMPDIR/sherpa_${SLURM_JOB_ID}_${PART_ID}"
    mkdir -p "$NODE_TMP"
    TMP_ARGS=(-T "$NODE_TMP")
fi

echo "[$(date)] Part ${PART_ID}/$((N_PARTS - 1)) on $(hostname), ${SLURM_CPUS_PER_TASK} workers"
echo "          yaml   $YAML"
echo "          genome $FASTA"
echo "          kmerus $KMERUS"
echo "          batch  $OUTDIR/$BATCH_NAME"

if ! python3 -m sherpa grid \
        -f "$FASTA" \
        -k "$KMERUS" \
        -y "$YAML" \
        -o "$OUTDIR" \
        -N "$BATCH_NAME" \
        --part-id "$PART_ID" \
        --n-parts "$N_PARTS" \
        -w "$SLURM_CPUS_PER_TASK" \
        -A -C "${TMP_ARGS[@]}"; then
    echo "[$(date)] Part ${PART_ID}/$((N_PARTS - 1)) FAILED"
    exit 1
fi
echo "[$(date)] Part ${PART_ID}/$((N_PARTS - 1)) DONE"
