#!/bin/bash
# IFB core cluster: one node per job, a grid or a scan as a job array (300 CPUs per user).
# Submit it with bash/submit.sh, which checks the yaml and the number of jobs first:
#   bash bash/submit.sh ifb/run.sh config/scan/Lys2_LY.yaml 8
# The IFB account is read from SBATCH_ACCOUNT (bash/site.sh).
#SBATCH --job-name=sherpa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread   # one worker per physical core
#SBATCH --mem=96G
#SBATCH --time=4-00:00:00
#SBATCH --partition=long

# the clone: SHERPA_SRC from bash/submit.sh, or the folder sbatch was called from
source "${SHERPA_SRC:-$SLURM_SUBMIT_DIR}/bash/common.sh" \
    || { echo "ERROR: submit with bash/submit.sh, from the sherpa clone" >&2; exit 1; }
sherpa_job
