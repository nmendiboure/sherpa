#!/bin/bash
# Submit a QMC study (yaml/X/) to the IFB core cluster as a Slurm job array, one shard per node.
# IFB caps a user at 300 CPUs: 5 shards of 54 cores at most at once.
#
#   bash/ifb/submit_qmc.sh YAML STUDY N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT] [CURSOR_OFFSET] [STRIDE]
#
#   bash/ifb/submit_qmc.sh yaml/X/Lys2_LY_X1000.yaml X_LY 8 500 5          a new study
#   bash/ifb/submit_qmc.sh yaml/X/Lys2_LY_X1000.yaml X_LY_bis 8 500 5 16384 2048   its extension
#
# The design is the scrambled Sobol sequence fixed by the YAML (seed_zero and the swept
# parameters). Shard k reads the block [OFFSET + k*STRIDE, OFFSET + (k+1)*STRIDE) of it and keeps
# the first BUDGET_PER_SHARD distinct grid points. STRIDE is a power of 2, by default
# next_pow2(3 x BUDGET_PER_SHARD). Shards do not check each other for duplicates.
#
# To extend a study, give the new one the next block: CURSOR_OFFSET = old offset +
# N_SHARDS x STRIDE (printed below), the same STRIDE and the same `parameters` block.
#
# Outputs: OUTDIR/STUDY/shard_<k>/ (OUTDIR is set in run_qmc_shard.sh). Then:
#   sherpa extract -b OUTDIR/STUDY && sherpa merge -o OUTDIR/STUDY_merged -b OUTDIR/STUDY

set -euo pipefail

USAGE="usage: $0 YAML STUDY N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT] [CURSOR_OFFSET] [STRIDE]"
YAML=${1:?$USAGE}
STUDY_NAME=${2:?$USAGE}
N_SHARDS=${3:?$USAGE}
BUDGET=${4:?$USAGE}
MAX_CONCURRENT=${5:-$N_SHARDS}
CURSOR_OFFSET=${6:-0}
STRIDE_OVERRIDE=${7:-}

if [ ! -f "$YAML" ]; then
    echo "ERROR: yaml not found: $YAML" >&2
    exit 1
fi
YAML=$(readlink -f "$YAML")

# Smallest power of 2 >= n: Sobol blocks are balanced only on powers of 2, and a stride that is
# not one would make two neighbouring shards overlap.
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
    STRIDE_SRC="given"
else
    STRIDE=$(next_pow2 $(( BUDGET * 3 )))
    STRIDE_SRC="next_pow2(3 x ${BUDGET})"
fi

if [ "$STRIDE" -le "$BUDGET" ]; then
    echo "ERROR: stride ${STRIDE} <= budget ${BUDGET}: a shard cannot find ${BUDGET} distinct points." >&2
    echo "       Pick a larger stride (about 3 x budget) or a smaller budget." >&2
    exit 1
fi

NEXT_OFFSET=$(( CURSOR_OFFSET + N_SHARDS * STRIDE ))
LAST=$(( N_SHARDS - 1 ))
SHARD_SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_qmc_shard.sh"

export YAML STUDY_NAME N_SHARDS CURSOR_OFFSET STRIDE
export BUDGET_PER_SHARD=$BUDGET

echo "Submitting:"
echo "  yaml              = ${YAML}"
echo "  study             = ${STUDY_NAME}"
echo "  shards            = ${N_SHARDS}  (array 0-${LAST}, one node each)"
echo "  budget per shard  = ${BUDGET}  (total ${N_SHARDS} x ${BUDGET} = $(( N_SHARDS * BUDGET )))"
echo "  max concurrent    = ${MAX_CONCURRENT}"
echo "  stride            = ${STRIDE}  (${STRIDE_SRC})"
echo "  Sobol block       = [${CURSOR_OFFSET}, ${NEXT_OFFSET})"
echo
echo "  >> the next study of this sequence starts at CURSOR_OFFSET = ${NEXT_OFFSET}, STRIDE = ${STRIDE}"
echo "  >> then: sherpa extract -b <OUTDIR>/${STUDY_NAME} && sherpa merge -o <OUTDIR>/${STUDY_NAME}_merged -b <OUTDIR>/${STUDY_NAME}"
echo

sbatch --array="0-${LAST}%${MAX_CONCURRENT}" --export=ALL "$SHARD_SCRIPT"
