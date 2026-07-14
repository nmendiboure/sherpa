set -euo pipefail

# ============================ CLUSTER CONFIG ================================
# Edit these once for your IFB project, then drive everything from the CLI args.
ACCOUNT=${ACCOUNT:-genomatch2}        # REQUIRED on IFB: without it you get the 6h demo cap
PARTITION=${PARTITION:-fast}          # fast (<=24h) | long (<=30d) | bigmem
TIME=${TIME:-23:00:00}                # keep < the partition ceiling (fast = 24h)
NTASKS=${NTASKS:-54}                  # MPI ranks per shard = 1 full fast node (54c). workers = NTASKS-1
MEM=${MEM:-200G}                      # per shard; does NOT cost credit (256GB nodes)
CPU_CAP=${CPU_CAP:-300}               # IFB hard per-user cap on fast|long

# Paths + env, exported to the shard and merge jobs (override any on the CLI).
export YAML=${YAML:-/shared/projects/genomatch2/sherpa-src/yaml/X/Lys2-LY-X1.yaml}
export FASTA=${FASTA:-/shared/projects/genomatch2/sherpa-data/inputs/S288c-Lys2.fa}
export KMERUS=${KMERUS:-/shared/projects/genomatch2/sherpa-data/inputs/S288c-Lys2_kmerus_k8_10000bp_raw.npz}
export OUTDIR=${OUTDIR:-/shared/projects/genomatch2/sherpa-data/outputs}
export MAINPY=${MAINPY:-/shared/projects/genomatch2/sherpa-src/src/sherpa/main.py}
export CONDA_ROOT=${CONDA_ROOT:-/shared/home/nmendiboure/miniforge3/}
export SHERPA_ENV=${SHERPA_ENV:-sherpa_env}
# ===========================================================================

STUDY_NAME=${1:?usage: $0 STUDY_NAME N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT] [CURSOR_OFFSET] [STRIDE]}
N_SHARDS=${2:?usage: $0 STUDY_NAME N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT] [CURSOR_OFFSET] [STRIDE]}
BUDGET=${3:?usage: $0 STUDY_NAME N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT] [CURSOR_OFFSET] [STRIDE]}
# Default concurrency = as many shards as the 300-core cap allows (fills, never exceeds).
MAX_CONCURRENT=${4:-$(( CPU_CAP / NTASKS ))}
CURSOR_OFFSET=${5:-0}
STRIDE_OVERRIDE=${6:-}

# Smallest power of 2 >= n. Sobol blocks must be power-of-2 sized.
next_pow2() {
    local n=$1 p=1
    [ "$n" -lt 1 ] && n=1
    while [ "$p" -lt "$n" ]; do p=$(( p << 1 )); done
    echo "$p"
}

if [ -n "$STRIDE_OVERRIDE" ]; then
    STRIDE=$(next_pow2 "$STRIDE_OVERRIDE")
    if [ "$STRIDE" -ne "$STRIDE_OVERRIDE" ]; then
        echo "WARN: stride ${STRIDE_OVERRIDE} is not a power of 2; rounded up to ${STRIDE}" >&2
    fi
    STRIDE_SRC="pinned"
else
    STRIDE=$(next_pow2 $(( BUDGET * 3 )))
    STRIDE_SRC="auto = next_pow2(3 * ${BUDGET})"
fi

if [ "$STRIDE" -le "$BUDGET" ]; then
    echo "ERROR: stride ${STRIDE} <= budget ${BUDGET}: a shard cannot yield ${BUDGET} unique points." >&2
    echo "       Pick a larger stride (>= ~3x budget) or a smaller budget." >&2
    exit 1
fi

[ "$MAX_CONCURRENT" -lt 1 ] && MAX_CONCURRENT=1
PEAK_CORES=$(( MAX_CONCURRENT * NTASKS ))
if [ "$PEAK_CORES" -gt "$CPU_CAP" ]; then
    echo "WARN: peak ${PEAK_CORES} cores (=${MAX_CONCURRENT}x${NTASKS}) exceeds CPU_CAP=${CPU_CAP};" >&2
    echo "      SLURM will queue the surplus. Lower MAX_CONCURRENT or NTASKS to fill exactly." >&2
fi

RESERVED=$(( N_SHARDS * STRIDE ))
NEXT_OFFSET=$(( CURSOR_OFFSET + RESERVED ))
TOTAL_SIMS=$(( N_SHARDS * BUDGET ))
LAST=$(( N_SHARDS - 1 ))

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARD_SCRIPT="${SCRIPT_DIR}/run_qmc_shard.sh"
[ -f "$SHARD_SCRIPT" ] || { echo "ERROR: script not found: $SHARD_SCRIPT" >&2; exit 1; }

export STUDY_NAME N_SHARDS CURSOR_OFFSET STRIDE
export BUDGET_PER_SHARD=$BUDGET

echo "Submitting QMC study to IFB:"
echo "  study             = ${STUDY_NAME}"
echo "  account           = ${ACCOUNT}     partition = ${PARTITION}   time = ${TIME}"
echo "  shards            = ${N_SHARDS}  (array 0-${LAST}%${MAX_CONCURRENT})"
echo "  ntasks/shard      = ${NTASKS}  (workers = $((NTASKS - 1)); rank0 = idle master)"
echo "  budget/shard      = ${BUDGET}      total sims = ${TOTAL_SIMS}"
echo "  peak cores        = ${PEAK_CORES} / ${CPU_CAP}   (master overhead = ${N_SHARDS} idle cores)"
echo "  stride/shard      = ${STRIDE}  (${STRIDE_SRC})"
echo "  Sobol range       = [${CURSOR_OFFSET}, ${NEXT_OFFSET})   reserves ${RESERVED} points"
echo "  yaml              = ${YAML}"
echo "  outputs           = ${OUTDIR}/${STUDY_NAME}/shard_<k>/"
echo
echo "  >> next study should start at CURSOR_OFFSET = ${NEXT_OFFSET}"
echo

ARRAY_JID=$(sbatch --parsable \
    --job-name="qmc_${STUDY_NAME}" \
    --account="$ACCOUNT" \
    --partition="$PARTITION" \
    --time="$TIME" \
    --ntasks="$NTASKS" \
    --mem="$MEM" \
    --array="0-${LAST}%${MAX_CONCURRENT}" \
    --export=ALL \
    "$SHARD_SCRIPT")
echo "  submitted shard array : job ${ARRAY_JID}"
echo
echo "  watch : squeue -u \$USER          logs : output_${ARRAY_JID}_*.log"
echo "  merge : sbatch ${SCRIPT_DIR}/merge_qmc_shards.sh ${STUDY_NAME}_merged ${STUDY_NAME}"
