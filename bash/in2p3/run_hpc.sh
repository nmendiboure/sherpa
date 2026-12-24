#!/bin/bash
# CC-IN2P3, partition hpc: one Slurm job of N nodes, one shard per node (srun).
# Chosen by CLUSTER=in2p3/run_hpc.sh in bash/site.sh, submitted by bash/submit.sh:
#   bash bash/submit.sh config/scan/Lys2_LY.yaml 8
# sherpa: one job per node
#SBATCH --job-name=sherpa
#SBATCH --nodes=1                # bash/submit.sh sets --nodes=N
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread   # one worker per physical core
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH --partition=hpc

# the clone: SHERPA_SRC from bash/submit.sh, or the folder sbatch was called from
source "${SHERPA_SRC:-$SLURM_SUBMIT_DIR}/bash/common.sh" \
    || { echo "ERROR: submit with bash/submit.sh, from the sherpa clone" >&2; exit 1; }
sherpa_job
