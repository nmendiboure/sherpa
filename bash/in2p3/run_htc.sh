#!/bin/bash
# CC-IN2P3, partition htc: one node per job, shards and parts as a job array.
# Submit it with bash/submit.sh, which checks the yaml and the number of jobs first:
#   bash bash/submit.sh in2p3/run_htc.sh config/scan/Lys2_LY.yaml 8
#SBATCH --job-name=sherpa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=31
#SBATCH --hint=nomultithread   # one worker per physical core
#SBATCH --mem=70G
#SBATCH --time=0-16:00:00
#SBATCH --partition=htc

# the clone: SHERPA_SRC from bash/submit.sh, or the folder sbatch was called from
source "${SHERPA_SRC:-$SLURM_SUBMIT_DIR}/bash/common.sh" \
    || { echo "ERROR: submit with bash/submit.sh, from the sherpa clone" >&2; exit 1; }
sherpa_job
