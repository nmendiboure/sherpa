#!/bin/bash
#SBATCH --job-name=sherpa_F_part
#SBATCH --output=output_%A_%a.log
#SBATCH --error=error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=110G
#SBATCH --time=1-00:00:00
#SBATCH --partition=htc
# --array and --ntasks are set by submit_lys2_htc_F_array.sh

set -euo pipefail

# ---- Study config (passed via --export=ALL by the submit wrapper) ----
: "${STUDY_NAME:?STUDY_NAME must be set}"
: "${N_PARTS:?N_PARTS must be set}"
: "${YAML:?YAML must be set}"
: "${SLURM_ARRAY_TASK_ID:?Must be run as a SLURM job array}"

PART_ID=$SLURM_ARRAY_TASK_ID
BATCH_NAME=${STUDY_NAME}/part_${PART_ID}

FASTA=${FASTA:-/sps/lbmc/nmendibo/sherpa-data/inputs/S288c-Lys2.fa}
KMERUS=${KMERUS:-/sps/lbmc/nmendibo/sherpa-data/inputs/S288c-Lys2_kmerus_k8_5000bp_raw.npz}
OUTDIR=${OUTDIR:-/sps/lbmc/nmendibo/sherpa-data/outputs/}
MAINPY=${MAINPY:-/sps/lbmc/nmendibo/sherpa-src/src/sherpa/main.py}

# Budget is only a safety cap in factorial mode: the run aborts if the FULL grid
# (not the part) exceeds it. It is not a per-part quota.
BUDGET=${BUDGET:-4000}

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1

NODE_TMPDIR=${TMPDIR:-/tmp}/sherpa_${SLURM_JOB_ID}_${PART_ID}
mkdir -p "$NODE_TMPDIR"

CONDA_ROOT=/pbs/home/n/nmendiboure/miniforge3
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate sherpa_env

echo "[$(date)] Part ${PART_ID}/$((N_PARTS - 1)) on $(hostname)"
echo "          YAML=${YAML}"
echo "          BATCH_NAME=${BATCH_NAME}"
echo "          ntasks=${SLURM_NTASKS}  TMP=${NODE_TMPDIR}"

mpiexec --bind-to core --map-by core -n "${SLURM_NTASKS}" python3 "$MAINPY" run \
        -f "$FASTA" \
        -k "$KMERUS" \
        -y "$YAML" \
        -o "$OUTDIR" \
        -T "$NODE_TMPDIR" \
        -N "$BATCH_NAME" \
        -A \
        -B "$BUDGET" \
        -P datasets \
        -C \
        -m factorial \
        --part-id "$PART_ID" \
        --n-parts "$N_PARTS"

if [ $? -ne 0 ]; then
    echo "[$(date)] Part ${PART_ID} FAILED"
    exit 1
fi

echo "[$(date)] Part ${PART_ID} DONE"
