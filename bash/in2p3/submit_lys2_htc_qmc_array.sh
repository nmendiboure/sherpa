#!/bin/bash
# Submit a sharded QMC study (Lys2-LY-X) to ccin2p3 HTC as a SLURM job array.
#
# Sobol stream layout
# -------------------
# The design is the scrambled Sobol sequence fixed by (d, seed_zero) in the
# YAML. A study reserves a contiguous block of that stream and splits it into
# K shards of `stride` points each:
#   stride       = STRIDE if given, else next_pow2(BUDGET_PER_SHARD * 3)
#   shard k      -> Sobol range [OFFSET + k*stride, OFFSET + (k+1)*stride)
#   study covers -> [OFFSET, OFFSET + K*stride)
# `stride` is always forced to a power of 2 (rounded up if needed): the code
# draws next_pow2(stride) points but offsets shards by `stride`, so a non-pow2
# stride would make adjacent shards overlap. Each shard keeps the first
# BUDGET_PER_SHARD unique grid-snapped points of its range; shards do NOT dedup
# against each other, and a shard that hits the wall-time may complete < BUDGET.
#
# Continuation
# ------------
# To extend the SAME sequence with a new study, pass CURSOR_OFFSET equal to the
# end of the previous study's block:
#   next OFFSET = previous OFFSET + N_SHARDS * stride
# Keep the YAML `parameters` block identical (same d and seed_zero) AND the same
# stride across studies, otherwise it is a different / misaligned sequence. This
# script prints the next OFFSET to use after each submission.
#
# Outputs land in OUTDIR/STUDY_NAME/shard_<k>/  -- merge later with:
#   sherpa extract -b OUTDIR/STUDY_NAME
#   sherpa merge -o OUTDIR/STUDY_NAME_merged -b OUTDIR/STUDY_NAME
#
# Usage:
#   ./submit_lys2_htc_qmc_array.sh STUDY_NAME N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT] [CURSOR_OFFSET] [STRIDE]
#
# Examples:
#   # Fresh study: 8 shards x 500, cap concurrency to 4
#   ./submit_lys2_htc_qmc_array.sh batch_qmc_1 8 500 4
#
#   # Continue it with another 8 x 500, same stride, at the next offset:
#   ./submit_lys2_htc_qmc_array.sh batch_qmc_2 8 500 4 16384 2048

set -euo pipefail

STUDY_NAME=${1:?usage: $0 STUDY_NAME N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT] [CURSOR_OFFSET]}
N_SHARDS=${2:?usage: $0 STUDY_NAME N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT] [CURSOR_OFFSET]}
BUDGET=${3:?usage: $0 STUDY_NAME N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT] [CURSOR_OFFSET]}
MAX_CONCURRENT=${4:-$N_SHARDS}
CURSOR_OFFSET=${5:-0}
STRIDE_OVERRIDE=${6:-}

# Smallest power of 2 >= n. Sobol blocks must be power-of-2 sized: the code
# draws next_pow2(stride) points but offsets shards by `stride`, so any non-pow2
# stride would make adjacent shards overlap. We therefore always force pow2.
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

RESERVED=$(( N_SHARDS * STRIDE ))
NEXT_OFFSET=$(( CURSOR_OFFSET + RESERVED ))

LAST=$((N_SHARDS - 1))
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARD_SCRIPT="${SCRIPT_DIR}/run_lys2_htc_qmc_shard.sh"

if [ ! -f "$SHARD_SCRIPT" ]; then
    echo "ERROR: shard script not found: $SHARD_SCRIPT" >&2
    exit 1
fi

export STUDY_NAME
export N_SHARDS
export BUDGET_PER_SHARD=$BUDGET
export CURSOR_OFFSET
export STRIDE

echo "Submitting:"
echo "  study             = ${STUDY_NAME}"
echo "  shards            = ${N_SHARDS}  (array 0-${LAST})"
echo "  budget per shard  = ${BUDGET}"
echo "  total budget      = $((N_SHARDS * BUDGET))"
echo "  max concurrent    = ${MAX_CONCURRENT}"
echo "  stride per shard  = ${STRIDE}  (${STRIDE_SRC})"
echo "  cursor offset     = ${CURSOR_OFFSET}"
echo "  Sobol range       = [${CURSOR_OFFSET}, ${NEXT_OFFSET})   reserves ${RESERVED} points"
echo
echo "  >> next study should start at CURSOR_OFFSET = ${NEXT_OFFSET}"
echo

sbatch --array="0-${LAST}%${MAX_CONCURRENT}" \
       --export=ALL \
       "$SHARD_SCRIPT"