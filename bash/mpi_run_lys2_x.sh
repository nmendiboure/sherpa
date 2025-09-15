#!/bin/bash

# Set home directory and data directories

DOCUMENTS=/home/adminico/Documents

FASTA=$DOCUMENTS/projects-data/genomatch/inputs/S288c-Lys2.fa
KMERUS=$DOCUMENTS/projects-data/genomatch/inputs/S288c-Lys2_kmerus_k8_5000bp.npz
YAML=$DOCUMENTS/projects-src/genomatch/yaml/Lys2-X.yaml
OUTDIR=$DOCUMENTS/projects-data/genomatch/outputs
MAINPY=$DOCUMENTS/projects-src/genomatch/src/genomatch/main.py

NUMEXPR_MAX_THREADS=20
CPU=16

# Activate the conda environment
# shellcheck disable=SC1090
source ~/miniforge3/etc/profile.d/conda.sh
conda activate genomatch_env

export NUMEXPR_MAX_THREADS=$NUMEXPR_MAX_THREADS*042

mpiexec --bind-to none --map-by core -np $CPU python3 $MAINPY run \
  -f $FASTA \
  -k $KMERUS \
  -y $YAML \
  -o $OUTDIR \
  -B 4000 \
  -A \
  --combinatorial


