#!/bin/bash
# One YAML on one node: every parameter set of its design, n_cells cells each.
# Inputs are read in $SHERPA_SRC/resources/; edit the block below once.
#
#   sbatch bash/ifb/run.sh                       yaml/Lys2_LY.yaml, sequential
#   sbatch --export=ALL,YAML=$PWD/yaml/variants/Lys2_L.yaml bash/ifb/run.sh
#   sbatch --export=ALL,YAML=$PWD/yaml/X/Lys2_LY_X1000.yaml,MODE=qmc,BUDGET=500 bash/ifb/run.sh
# Optional variables: YAML, MODE (sequential runs `sherpa run`; qmc or factorial runs `sherpa scan`),
# BUDGET (-B, for scan), NAME (-N), FASTA, KMERUS, OUTDIR.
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
YAML=${YAML:-$SHERPA_SRC/yaml/Lys2_LY.yaml}
MODE=${MODE:-sequential}
BUDGET=${BUDGET:-4000}
NAME=${NAME:-$(basename "$YAML" .yaml)_${SLURM_JOB_ID}}

# ---- Below this line, nothing to edit ----------------------------------------------------
FASTA=${FASTA:-$SHERPA_SRC/resources/genomes/S288c-Lys2.fa}
KMERUS=${KMERUS:-$SHERPA_SRC/resources/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw}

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
echo "          yaml   $YAML"
echo "          kmerus $KMERUS"
echo "          batch  $OUTDIR/$NAME"

# sequential: the sets of the yaml (sherpa run); qmc, factorial: a design (sherpa scan)
if [ "$MODE" = sequential ]; then CMD=(run); else CMD=(scan -m "$MODE" -B "$BUDGET"); fi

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
