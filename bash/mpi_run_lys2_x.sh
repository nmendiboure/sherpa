#!/bin/bash

# Set home directory and data directories

DOCUMENTS=/home/$USER/Documents

FASTA=$DOCUMENTS/projects-data/genomatch/inputs/S288c-Lys2.fa
KMERUS=$DOCUMENTS/projects-data/genomatch/inputs/S288c-Lys2_kmerus_k8_5000bp.npz
YAML=$DOCUMENTS/projects-src/genomatch/yaml/Lys2-LY-X.yaml
OUTDIR=$DOCUMENTS/projects-data/genomatch/outputs
MAINPY=$DOCUMENTS/projects-src/genomatch/src/genomatch/main.py

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1
CPU=14

# Activate the conda environment
# shellcheck disable=SC1090
source ~/miniforge3/etc/profile.d/conda.sh
conda activate genomatch_env

export NUMEXPR_MAX_THREADS=$NUMEXPR_MAX_THREADS

mpiexec --bind-to core --map-by core -np $CPU python3 $MAINPY run \
  -f $FASTA \
  -k $KMERUS \
  -y $YAML \
  -o $OUTDIR \
  -T $DOCUMENTS/projects-data/genomatch/tmp \
  --combinatorial \
  -P cells \
  -A \
  -K \
  -C

