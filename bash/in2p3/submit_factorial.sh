#!/bin/bash
# Submit a factorial grid (yaml/F/) to CC-IN2P3 HTC as a Slurm job array, one part per node.
#
#   bash/in2p3/submit_factorial.sh YAML STUDY [N_PARTS] [NCPUS] [MAX_CONCURRENT]
#   bash/in2p3/submit_factorial.sh yaml/F/Lys2_LY__k_on__k_off1.yaml F_kon_koff1 4 52
#
# The grid is every combination of the YAML lists. Part p runs points p, p + N_PARTS,
# p + 2 N_PARTS ...: each part gets cheap and costly corners alike, and the union of the parts is
# exactly the grid.
#
# Outputs: OUTDIR/STUDY/part_<p>/ (OUTDIR is set in run_factorial_part.sh). Then:
#   sherpa extract -b OUTDIR/STUDY && sherpa merge -o OUTDIR/STUDY_merged -b OUTDIR/STUDY

set -euo pipefail

USAGE="usage: $0 YAML STUDY [N_PARTS] [NCPUS] [MAX_CONCURRENT]"
YAML=${1:?$USAGE}
STUDY_NAME=${2:?$USAGE}
N_PARTS=${3:-2}
NCPUS=${4:-45}
MAX_CONCURRENT=${5:-$N_PARTS}

if [ ! -f "$YAML" ]; then
    echo "ERROR: yaml not found: $YAML" >&2
    exit 1
fi
YAML=$(readlink -f "$YAML")

if [ "$N_PARTS" -lt 1 ] || [ "$NCPUS" -lt 1 ]; then
    echo "ERROR: N_PARTS and NCPUS must be >= 1 (got ${N_PARTS}, ${NCPUS})" >&2
    exit 1
fi

LAST=$(( N_PARTS - 1 ))
PART_SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_factorial_part.sh"

# Grid size, read from the YAML: the product of the lengths of its lists. Only informative (the
# run computes it again), but it catches a 1-point grid before it takes a slot in the queue. The
# login node may lack PyYAML: then a warning, not an error.
GRID_SIZE=$(python3 - "$YAML" 2>/dev/null <<'PY' || true
import sys, yaml
params = yaml.safe_load(open(sys.argv[1]))["parameters"]
n, axes = 1, []
for k, v in params.items():
    if isinstance(v, list):
        n *= len(v)
        axes.append(f"{k}({len(v)})")
print(n, " x ".join(axes) if axes else "<no varying parameter>")
PY
)

if [ -n "$GRID_SIZE" ]; then
    N_POINTS=${GRID_SIZE%% *}
    AXES=${GRID_SIZE#* }
    if [ "$N_POINTS" -le 1 ]; then
        echo "ERROR: the YAML has no list under 'parameters:' (grid size ${N_POINTS})." >&2
        exit 1
    fi
    GRID_LINE="${N_POINTS} points   [${AXES}]"
    PART_LINE="~$(( (N_POINTS + N_PARTS - 1) / N_PARTS ))"
    BUDGET=$(( N_POINTS > 4000 ? N_POINTS : 4000 ))   # -B caps the FULL grid, not a part
else
    echo "WARN: could not read the grid size of ${YAML} (no python3 or PyYAML here?);" >&2
    echo "      submitting anyway, the run checks the design itself." >&2
    GRID_LINE="unknown"
    PART_LINE="unknown"
    BUDGET=100000
fi

export YAML STUDY_NAME N_PARTS BUDGET

echo "Submitting:"
echo "  yaml              = ${YAML}"
echo "  study             = ${STUDY_NAME}"
echo "  grid              = ${GRID_LINE}"
echo "  parts             = ${N_PARTS}  (array 0-${LAST}, one node each, ${NCPUS} cores)"
echo "  points per part   = ${PART_LINE}"
echo "  max concurrent    = ${MAX_CONCURRENT}"
echo
echo "  >> then: sherpa extract -b <OUTDIR>/${STUDY_NAME} && sherpa merge -o <OUTDIR>/${STUDY_NAME}_merged -b <OUTDIR>/${STUDY_NAME}"
echo

sbatch --array="0-${LAST}%${MAX_CONCURRENT}" --cpus-per-task="${NCPUS}" --export=ALL "$PART_SCRIPT"
