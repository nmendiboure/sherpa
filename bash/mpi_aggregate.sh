#!/bin/bash

# Start timer
SECONDS=0

# Set home directory and data directories
DOCUMENTS=/home/adminico/Documents
SIMUDIR=$DOCUMENTS/projects-data/genomatch/outputs/2025-07-29-14-19-46/343187715024839
MAINPY=$DOCUMENTS/projects-src/genomatch/src/genomatch/main.py

NUMEXPR_MAX_THREADS=20
CPU=8

# Activate the conda environment
# shellcheck disable=SC1090
source ~/miniforge3/etc/profile.d/conda.sh
conda activate genomatch_env

export NUMEXPR_MAX_THREADS=$NUMEXPR_MAX_THREADS

# Parameters passed cleanly via array
ARGS=(
    aggregate
    -s "$SIMUDIR"
    -c 0
    -c 100
    -c 200
    -c 500
    -f pdf
    -F
    -p bins_contacts_aggregated
    -p bins_contacts_dloops_aggregated
    -p dlc_aggregated
    -p dloops_sizes_his
    -p dloops_period_his
    -p dloops_bins_hist
)

# Run the command
mpiexec --bind-to core --map-by core -np "$CPU" python3 "$MAINPY" "${ARGS[@]}"

# Print execution time
DURATION=$SECONDS
echo -e "\n✅ Execution completed in ${DURATION} seconds."
