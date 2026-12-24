#!/bin/bash
# PSMN (ENS de Lyon): one node per shard, as a job array.
# Chosen by CLUSTER=psmn/run.sh in bash/site.sh, submitted by bash/submit.sh:
#   bash bash/submit.sh config/scan/Lys2_LY.yaml 8
#SBATCH --job-name=sherpa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread   # one worker per physical core
#SBATCH --mem=60G
#SBATCH --time=0-00:10:00
#SBATCH --partition=Cascade

# the clone: SHERPA_SRC from bash/submit.sh, or the folder sbatch was called from
source "${SHERPA_SRC:-$SLURM_SUBMIT_DIR}/bash/common.sh" \
    || { echo "ERROR: submit with bash/submit.sh, from the sherpa clone" >&2; exit 1; }
sherpa_job
