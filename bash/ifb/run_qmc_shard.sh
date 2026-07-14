#!/bin/bash
#SBATCH --job-name=sherpa_qmc_shard
#SBATCH --output=output_%A_%a.log
#SBATCH --error=error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=54
#SBATCH --cpus-per-task=1
#SBATCH --mem=200G
#SBATCH --time=23:00:00
#SBATCH --partition=fast
# --array, --account, and (optionally) --partition/--time/--ntasks/--mem are set
# by submit_qmc.sh via the CONFIG block, so the values above are only defaults.

set -euo pipefail

# ---- Study config (passed via --export=ALL by submit_qmc.sh) ----
: "${STUDY_NAME:?STUDY_NAME must be set (exported by submit_qmc.sh)}"
: "${N_SHARDS:?N_SHARDS must be set}"
: "${BUDGET_PER_SHARD:?BUDGET_PER_SHARD must be set}"
: "${SLURM_ARRAY_TASK_ID:?Must be run as a SLURM job array}"

# Chunk offset into the Sobol stream for continuation studies (0 for a fresh one).
CURSOR_OFFSET=${CURSOR_OFFSET:-0}

# Explicit stride (Sobol points per shard), exported by the wrapper as a power of
# 2. If unset, the code defaults to next_pow2(3 * BUDGET_PER_SHARD).
STRIDE_ARG=""
if [ -n "${STRIDE:-}" ]; then
    STRIDE_ARG="--stride ${STRIDE}"
fi

SHARD_ID=$SLURM_ARRAY_TASK_ID
BATCH_NAME=${STUDY_NAME}/shard_${SHARD_ID}

# ---- IFB core paths (edit these if your project layout differs) ----
YAML=${YAML:-/shared/projects/genomatch2/sherpa/yaml/X/Lys2-LY-X1.yaml}
FASTA=${FASTA:-/shared/projects/genomatch2/data/inputs/S288c-Lys2.fa}
KMERUS=${KMERUS:-/shared/projects/genomatch2/data/inputs/S288c-Lys2_kmerus_k8_20000bp.npz}
OUTDIR=${OUTDIR:-/shared/projects/genomatch2/data/outputs}
MAINPY=${MAINPY:-/shared/projects/genomatch2/sherpa/src/sherpa/main.py}

# One MPI rank per physical core: keep every math library single-threaded so
# ranks never oversubscribe a core (that would waste credit for no throughput).
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Per-node local scratch (fast IOPS); archives are moved to OUTDIR at the end.
NODE_TMPDIR=${TMPDIR:-/tmp}/sherpa_${SLURM_JOB_ID}_${SHARD_ID}
mkdir -p "$NODE_TMPDIR"

module load conda
CONDA_ROOT=${CONDA_ROOT:-/shared/software/miniconda/}
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "${SHERPA_ENV:-genomatch_env}"

echo "[$(date)] Shard ${SHARD_ID}/$((N_SHARDS - 1)) on $(hostname)"
echo "          BATCH_NAME=${BATCH_NAME}"
echo "          BUDGET=${BUDGET_PER_SHARD}  CURSOR_OFFSET=${CURSOR_OFFSET}  STRIDE=${STRIDE:-auto}"
echo "          ntasks=${SLURM_NTASKS} (workers=$((SLURM_NTASKS - 1)), rank0=master)  TMP=${NODE_TMPDIR}"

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
