#!/bin/bash
# One YAML on one node: every parameter set of its design, n_cells cells each.
# Inputs are read in $SHERPA_SRC/resources/; edit the block below once.
#
#   sbatch bash/ifb/run.sh                                  config/run/Lys2_LY.yaml
#   sbatch --export=ALL,YAML=$PWD/config/run/Can1_LY.yaml bash/ifb/run.sh
#   sbatch --export=ALL,YAML=$PWD/config/scan/Lys2_LY.yaml,POINTS=512 bash/ifb/run.sh
#   sbatch --export=ALL,YAML=$PWD/config/grid/Lys2_LY__k_on__k_off1.yaml bash/ifb/run.sh
# The folder of the YAML picks the command (config/run, scan or grid), its name the genome:
# <donors>_<filament>... runs on resources/genomes/**/S288c-<donors>.fa. Optional variables:
# YAML, COMMAND, GENOME (to override them), POINTS (--points of a scan, a power of 2), NAME (-N),
# FASTA, KMERUS, OUTDIR.
#SBATCH --job-name=sherpa_run
#SBATCH --output=output_%j.log
#SBATCH --error=error_%j.log
#SBATCH --account=genomatch2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread   # one worker per physical core
#SBATCH --mem=96G
#SBATCH --time=4-00:00:00
#SBATCH --partition=long

set -euo pipefail

# ---- Edit once for your account ----------------------------------------------------------
SHERPA_SRC=${SHERPA_SRC:-/shared/projects/genomatch2/sherpa-src}   # the clone (pip install -e .), resources unpacked, kmerus built
OUTDIR=${OUTDIR:-/shared/projects/genomatch2/sherpa-data/outputs}   # large storage
CONDA_ROOT=${CONDA_ROOT:-/shared/home/nmendiboure/miniforge3}
CONDA_ENV=${CONDA_ENV:-sherpa_env}
YAML=${YAML:-$SHERPA_SRC/config/run/Lys2_LY.yaml}
POINTS=${POINTS:-1024}
NAME=${NAME:-$(basename "$YAML" .yaml)_${SLURM_JOB_ID}}

# ---- Below this line, nothing to edit ----------------------------------------------------
STEM=$(basename "$YAML" .yaml)
COMMAND=${COMMAND:-$(basename "$(dirname "$YAML")")}   # config/run, config/scan, config/grid
GENOME=${GENOME:-S288c-${STEM%%_*}}                    # the donors: what comes before the first "_"
FASTA=${FASTA:-$(find "$SHERPA_SRC/resources/genomes" -name "$GENOME.fa" -print -quit)}
KMERUS=${KMERUS:-$SHERPA_SRC/resources/kmerus/${GENOME}_kmerus_k8_5000bp_raw}

# one thread per worker: the workers already fill the cores
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

# write on the node's local disk when the cluster gives one ($TMPDIR), move <uid>.tar at the end
TMP_ARGS=()
if [ -n "${TMPDIR:-}" ]; then
    NODE_TMP="$TMPDIR/sherpa_${SLURM_JOB_ID}"
    mkdir -p "$NODE_TMP"
    TMP_ARGS=(-T "$NODE_TMP")
fi

echo "[$(date)] Run on $(hostname), ${SLURM_CPUS_PER_TASK} workers"
echo "          yaml   $YAML (sherpa $COMMAND)"
echo "          genome $FASTA"
echo "          kmerus $KMERUS"
echo "          batch  $OUTDIR/$NAME"

# run: the sets of the yaml; scan: POINTS Sobol points (a power of 2); grid: every combination
case "$COMMAND" in
    run|grid) CMD=("$COMMAND") ;;
    scan)     CMD=(scan -p "$POINTS") ;;
    *) echo "ERROR: COMMAND must be run, scan or grid (got ${COMMAND})" >&2; exit 1 ;;
esac

if ! python3 -m sherpa "${CMD[@]}" \
        -f "$FASTA" \
        -k "$KMERUS" \
        -y "$YAML" \
        -o "$OUTDIR" \
        -N "$NAME" \
        -w "$SLURM_CPUS_PER_TASK" \
        -A -C "${TMP_ARGS[@]}"; then
    echo "[$(date)] Run FAILED"
    exit 1
fi
echo "[$(date)] Run DONE"
