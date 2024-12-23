#!/bin/bash

# Set home directory and data directories
GENOME=/home/nicolas/Documents/data/genomatch/inputs/S288c-Lys2.fa
KMERUS=/home/nicolas/Documents/data/genomatch/inputs/S288c-Lys2_kmerus_20kb.npz
CONFIG=/home/nicolas/Documents/projects/genomatch/yaml/Lys2-multi.yaml
OUTDIR=/home/nicolas/Documents/data/genomatch/outputs
NUMEXPR_MAX_THREADS=20
CPU=8

# Activate the conda environment
# shellcheck disable=SC1090
source ~/miniforge3/etc/profile.d/conda.sh
#source /mnt/56659411-fe0d-40c1-862a-8e4becb9acd8/miniforge3/etc/profile.d/conda.sh
conda activate genomatch_env

export NUMEXPR_MAX_THREADS=$NUMEXPR_MAX_THREADS

mpiexec --bind-to none --map-by core -n $CPU genomatch run -g $GENOME -k $KMERUS -c $CONFIG -o $OUTDIR
