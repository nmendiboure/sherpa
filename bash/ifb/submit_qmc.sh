#!/bin/bash
# Submit a sharded QMC study to the IFB core cluster as a SLURM job array,
# mirroring the CCIN2P3 HTC launcher. K independent shards each draw a contiguous
# slice of ONE shared Sobol sequence. Merging is a SEPARATE, manual step (like on
# ccin2p3) so you can merge several batch_qmc_* studies into one dataset at once:
#   sbatch merge_qmc_shards.sh <merged_name> <study_1> [<study_2> ...]
#   (or just: bash merge_qmc_shards.sh <merged_name> <study_1> ...  -- it is 1 core)
#
# Sobol stream layout (identical contract to the code in commands.py Run)
# -----------------------------------------------------------------------
# The design is the scrambled Sobol sequence fixed by (d, seed_zero) in the YAML.
# A study reserves a contiguous block of that stream and splits it into K shards
# of `stride` points each:
#   stride       = STRIDE if given, else next_pow2(BUDGET_PER_SHARD * 3)
#   shard k      -> Sobol range [OFFSET + k*stride, OFFSET + (k+1)*stride)
#   study covers -> [OFFSET, OFFSET + K*stride)
# `stride` is always forced to a power of 2: the code draws next_pow2(stride)
# points but offsets shards by `stride`, so a non-pow2 stride would make adjacent
# shards overlap. Each shard keeps the first BUDGET_PER_SHARD unique grid-snapped
# points of its range; a shard that hits the wall-time completes < BUDGET.
#
# Continuation: to extend the SAME sequence with a new study, pass CURSOR_OFFSET
# equal to the previous study's end (this script prints it). Keep the YAML
# `parameters` block (same d, same seed_zero) AND the same stride across studies.
#
# Why sharding does NOT waste credit
# ----------------------------------
# IFB credit = project CPU-hours = allocated_cores x real_elapsed, summed over
# jobs (idle cores are billed too). Splitting N sims into K shards does NOT change
# the total compute (N x per-sim cost); it only buys wall-clock and concurrency.
# The only credit *waste* to avoid is:
#   1. wall-time kills  -> a shard killed at the wall billed its cores for partial
#                          output. Size BUDGET_PER_SHARD so a shard finishes well
#                          under --time (do a 1-shard pilot first, see below).
#   2. master overhead  -> rank 0 of each shard is an idle MPI dispatcher, so each
#                          shard wastes ~1 core. FEWER, BIGGER shards waste less
#                          (8x1000 wastes 8 cores; 64x125 would waste 64).
#   3. idle concurrency -> IFB caps you at CPU_CAP=300 cores. MAX_CONCURRENT is
#                          auto-set to floor(CPU_CAP / NTASKS) so you fill the cap
#                          without over-requesting.
#
# Outputs land in OUTDIR/STUDY_NAME/shard_<k>/. Merge later (see merge_qmc_shards.sh).
#
# Usage:
#   ./submit_qmc.sh STUDY_NAME N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT] [CURSOR_OFFSET] [STRIDE]
#
# Examples:
#   # 8000 sims: 8 shards x 1000 (fills 5x54=270 cores, ~2 waves under the cap)
#   ./submit_qmc.sh batch_qmc_1 8 1000
#
#   # 5000 sims: 5 shards x 1000 (all 5 run at once, 270 cores, 1 wave)
#   ./submit_qmc.sh batch_qmc_1 5 1000
#
#   # Continue the SAME sequence with another 8 x 1000 at the printed offset:
#   ./submit_qmc.sh batch_qmc_2 8 1000 5 32768 4096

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
export YAML=${YAML:-/shared/projects/genomatch2/sherpa/yaml/X/Lys2-LY-X1.yaml}
export FASTA=${FASTA:-/shared/projects/genomatch2/data/inputs/S288c-Lys2.fa}
export KMERUS=${KMERUS:-/shared/projects/genomatch2/data/inputs/S288c-Lys2_kmerus_k8_20000bp.npz}
export OUTDIR=${OUTDIR:-/shared/projects/genomatch2/data/outputs}
export MAINPY=${MAINPY:-/shared/projects/genomatch2/sherpa/src/sherpa/main.py}
export CONDA_ROOT=${CONDA_ROOT:-/shared/software/miniconda/}
export SHERPA_ENV=${SHERPA_ENV:-genomatch_env}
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
