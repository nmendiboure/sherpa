#!/bin/bash
set -euo pipefail

YAML=${1:?usage: $0 YAML STUDY_NAME [N_PARTS] [NTASKS] [MAX_CONCURRENT]}
STUDY_NAME=${2:?usage: $0 YAML STUDY_NAME [N_PARTS] [NTASKS] [MAX_CONCURRENT]}
N_PARTS=${3:-2}
NTASKS=${4:-45}
MAX_CONCURRENT=${5:-$N_PARTS}

if [ ! -f "$YAML" ]; then
    echo "ERROR: yaml not found: $YAML" >&2
    exit 1
fi
YAML=$(readlink -f "$YAML")

if [ "$N_PARTS" -lt 1 ] || [ "$NTASKS" -lt 1 ]; then
    echo "ERROR: N_PARTS and NTASKS must be >= 1 (got ${N_PARTS}, ${NTASKS})" >&2
    exit 1
fi

LAST=$((N_PARTS - 1))
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PART_SCRIPT="${SCRIPT_DIR}/run_lys2_htc_F_part.sh"

if [ ! -f "$PART_SCRIPT" ]; then
    echo "ERROR: part script not found: $PART_SCRIPT" >&2
    exit 1
fi

# Grid size, straight from the YAML: product of the lengths of every list under
# `parameters:`. Purely informative -- the run recomputes it -- but it catches an
# oversized or accidentally 1-point grid before burning a slot in the queue. The
# login node may have no PyYAML, so a failed probe is a warning, not an error.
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
        echo "ERROR: the YAML declares no varying parameter (grid size ${N_POINTS})." >&2
        echo "       A factorial study needs at least one list under 'parameters:'." >&2
        exit 1
    fi

    PER_PART=$(( (N_POINTS + N_PARTS - 1) / N_PARTS ))
    WAVES=$(( (PER_PART + NTASKS - 1) / NTASKS ))
    GRID_LINE="${N_POINTS} points   [${AXES}]"
    PART_LINE="~${PER_PART}  (=> ~${WAVES} waves of ${NTASKS} sims)"
    # Factorial budget is a guard on the FULL grid, not a per-part quota.
    BUDGET=$(( N_POINTS > 4000 ? N_POINTS : 4000 ))
else
    echo "WARN: could not read the grid size from ${YAML} (no python3/PyYAML here?);" >&2
    echo "      submitting anyway -- the run itself will validate the design." >&2
    GRID_LINE="unknown (probe failed)"
    PART_LINE="unknown"
    BUDGET=100000
fi

export STUDY_NAME
export N_PARTS
export YAML
export BUDGET

echo "Submitting:"
echo "  yaml              = ${YAML}"
echo "  study             = ${STUDY_NAME}"
echo "  grid              = ${GRID_LINE}"
echo "  parts             = ${N_PARTS}  (array 0-${LAST}, one node each)"
echo "  cpus per part     = ${NTASKS}"
echo "  max concurrent    = ${MAX_CONCURRENT}"
echo "  points per part   = ${PART_LINE}"
echo "  outputs           = <OUTDIR>/${STUDY_NAME}/part_0..${LAST}/"
echo
echo "  >> then: sherpa extract -b <OUTDIR>/${STUDY_NAME} && sherpa merge -o <OUTDIR>/${STUDY_NAME}_merged -b <OUTDIR>/${STUDY_NAME}"
echo

sbatch --array="0-${LAST}%${MAX_CONCURRENT}" \
       --ntasks="${NTASKS}" \
       --export=ALL \
       "$PART_SCRIPT"
