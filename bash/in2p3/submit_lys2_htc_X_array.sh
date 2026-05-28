#!/bin/bash
# Submit a sharded QMC study (Lys2-LY-X) to ccin2p3 HTC as a SLURM job array.
#
# Each shard draws from a disjoint range of the Sobol stream:
#   shard k    -> cursor  [k * stride, (k+1) * stride)
#   stride     = next_pow2(BUDGET_PER_SHARD * 3)
# Union of the K shards = the first K * BUDGET_PER_SHARD unique points of
# the design defined by (d, seed_zero) in the YAML.
#
# Outputs land in OUTDIR/STUDY_NAME/shard_<k>/  -- merge later with:
#   sherpa merge -B OUTDIR/STUDY_NAME -O OUTDIR/STUDY_NAME_merged
#
# Usage:
#   ./submit_lys2_htc_X_array.sh STUDY_NAME N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT]
#
# Examples:
#   # 8 shards x 500 datasets = 4000 total, all running in parallel
#   ./submit_lys2_htc_X_array.sh lys2_X_run1 8 500
#
#   # Same study but cap concurrency to 4 (be nice to other group members)
#   ./submit_lys2_htc_X_array.sh lys2_X_run1 8 500 4

set -euo pipefail

STUDY_NAME=${1:?usage: $0 STUDY_NAME N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT]}
N_SHARDS=${2:?usage: $0 STUDY_NAME N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT]}
BUDGET=${3:?usage: $0 STUDY_NAME N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT]}
MAX_CONCURRENT=${4:-$N_SHARDS}

LAST=$((N_SHARDS - 1))
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARD_SCRIPT="${SCRIPT_DIR}/run_lys2_htc_X_shard.sh"

if [ ! -f "$SHARD_SCRIPT" ]; then
    echo "ERROR: shard script not found: $SHARD_SCRIPT" >&2
    exit 1
fi

export STUDY_NAME
export N_SHARDS
export BUDGET_PER_SHARD=$BUDGET

echo "Submitting:"
echo "  study             = ${STUDY_NAME}"
echo "  shards            = ${N_SHARDS}  (array 0-${LAST})"
echo "  budget per shard  = ${BUDGET}"
echo "  total budget      = $((N_SHARDS * BUDGET))"
echo "  max concurrent    = ${MAX_CONCURRENT}"
echo

sbatch --array="0-${LAST}%${MAX_CONCURRENT}" \
       --export=ALL \
       "$SHARD_SCRIPT"
