#!/bin/bash
# Submit a Sobol scan (config/scan/) to the IFB core cluster as a Slurm job array, one shard per node.
# IFB caps a user at 300 CPUs: 5 shards of 54 cores at most at once.
#
#   bash/ifb/submit_scan.sh YAML STUDY N_SHARDS POINTS_PER_SHARD [MAX_CONCURRENT] [CURSOR_OFFSET]
#
#   bash/ifb/submit_scan.sh config/scan/Lys2_LY.yaml Lys2_LY 8 512 5          a new study
#   bash/ifb/submit_scan.sh config/scan/Lys2_LY.yaml Lys2_LY_bis 8 512 5 4096   its extension
#
# The design is the scrambled Sobol sequence fixed by the YAML (seed_zero and the swept
# parameters). Shard k reads POINTS_PER_SHARD points of it, the block
# [OFFSET + k x POINTS, OFFSET + (k+1) x POINTS). POINTS_PER_SHARD is a power of 2 (256, 512,
# 1024...): a block of 2^m points is balanced on its own. Each point is snapped onto the YAML
# grids; on the config/scan/ grids, POINTS points give POINTS parameter sets.
#
# To extend a study, give the new one the next block: CURSOR_OFFSET = old offset +
# N_SHARDS x POINTS_PER_SHARD (printed below), the same POINTS_PER_SHARD and the same
# `parameters` block.
#
# Outputs: OUTDIR/STUDY/shard_<k>/ (OUTDIR is set in run_scan_shard.sh). Then:
#   sherpa extract -b OUTDIR/STUDY && sherpa merge -o OUTDIR/STUDY_merged -b OUTDIR/STUDY

set -euo pipefail

USAGE="usage: $0 YAML STUDY N_SHARDS POINTS_PER_SHARD [MAX_CONCURRENT] [CURSOR_OFFSET]"
YAML=${1:?$USAGE}
STUDY_NAME=${2:?$USAGE}
N_SHARDS=${3:?$USAGE}
POINTS=${4:?$USAGE}
MAX_CONCURRENT=${5:-$N_SHARDS}
CURSOR_OFFSET=${6:-0}

if [ ! -f "$YAML" ]; then
    echo "ERROR: yaml not found: $YAML" >&2
    exit 1
fi
YAML=$(readlink -f "$YAML")

# Smallest power of 2 >= n.
next_pow2() {
    local n=$1 p=1
    [ "$n" -lt 1 ] && n=1
    while [ "$p" -lt "$n" ]; do p=$(( p << 1 )); done
    echo "$p"
}

# Sobol points are balanced only in blocks of 2^m that start on a multiple of 2^m: check both
# here, before the jobs wait in the queue.
P2=$(next_pow2 "$POINTS")
if [ "$P2" -ne "$POINTS" ]; then
    echo "ERROR: POINTS_PER_SHARD must be a power of 2 (got ${POINTS}). Choose $(( P2 / 2 )) or ${P2}." >&2
    exit 1
fi
if [ $(( CURSOR_OFFSET % POINTS )) -ne 0 ]; then
    echo "ERROR: CURSOR_OFFSET (${CURSOR_OFFSET}) must be a multiple of POINTS_PER_SHARD (${POINTS})." >&2
    exit 1
fi

NEXT_OFFSET=$(( CURSOR_OFFSET + N_SHARDS * POINTS ))
LAST=$(( N_SHARDS - 1 ))
SHARD_SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_scan_shard.sh"

export YAML STUDY_NAME N_SHARDS CURSOR_OFFSET
export POINTS_PER_SHARD=$POINTS

echo "Submitting:"
echo "  yaml              = ${YAML}"
echo "  study             = ${STUDY_NAME}"
echo "  shards            = ${N_SHARDS}  (array 0-${LAST}, one node each)"
echo "  points per shard  = ${POINTS}  (total ${N_SHARDS} x ${POINTS} = $(( N_SHARDS * POINTS )))"
echo "  max concurrent    = ${MAX_CONCURRENT}"
echo "  Sobol block       = [${CURSOR_OFFSET}, ${NEXT_OFFSET})"
echo
echo "  >> the next study of this sequence starts at CURSOR_OFFSET = ${NEXT_OFFSET}"
echo "  >> then: sherpa extract -b <OUTDIR>/${STUDY_NAME} && sherpa merge -o <OUTDIR>/${STUDY_NAME}_merged -b <OUTDIR>/${STUDY_NAME}"
echo

sbatch --array="0-${LAST}%${MAX_CONCURRENT}" --export=ALL "$SHARD_SCRIPT"
