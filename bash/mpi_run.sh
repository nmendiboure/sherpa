#!/bin/bash

# Set home directory and data directories
GENOME=/home/nicolas/Documents/data/genomatch/inputs/S288c-Lys2.fa
KMERUS=/home/nicolas/Documents/data/genomatch/inputs/S288c-Lys2_kmerus_20kb.pkl
CONFIG=/home/nicolas/Documents/projects/genomatch/yaml/Lys2.yaml
OUTDIR=/home/nicolas/Documents/data/genomatch/outputs

# Activate the conda environment
source ~/miniforge3/etc/profile.d/conda.sh
conda activate genomatch

export NUMEXPR_MAX_THREADS=20

mpiexec -n 14 genomatch run -g $GENOME -k $KMERUS -c $CONFIG -o $OUTDIR