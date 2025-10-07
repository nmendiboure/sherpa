#!/bin/bash


DOCUMENTS=/home/adminico/Documents

FASTA_LYS2=$DOCUMENTS/projects-data/genomatch/inputs/S288c-Lys2.fa
FASTA_LYS2_CAN1=$DOCUMENTS/projects-data/genomatch/inputs/S288c-Lys2-Can1.fa
FASTA_CAN1=$DOCUMENTS/projects-data/genomatch/inputs/S288c-Can1.fa
FASTA_LYS2_L200=$DOCUMENTS/projects-data/genomatch/inputs/S288c-Lys2_L200.fa

KMERUS_LYS2=$DOCUMENTS/projects-data/genomatch/inputs/S288c-Lys2_kmerus_k8_5000bp.npz
KMERUS_LYS2_CAN1=$DOCUMENTS/projects-data/genomatch/inputs/S288c-Lys2-Can1_kmerus_k8_5000bp.npz
KMERUS_CAN1=$DOCUMENTS/projects-data/genomatch/inputs/S288c-Can1_kmerus_k8_5000bp.npz
KMERUS_LYS2_L200=$DOCUMENTS/projects-data/genomatch/inputs/S288c-Lys2_L200

YAML_LY=$DOCUMENTS/projects-src/genomatch/yaml/Lys2-S.yaml
YAML_LYS2_CAN1=$DOCUMENTS/projects-src/genomatch/yaml/Lys2-Can1-S.yaml
YAML_CAN1=$DOCUMENTS/projects-src/genomatch/yaml/Can1-S.yaml
YAML_LYS2_L200=$DOCUMENTS/projects-src/genomatch/yaml/Lys
YAML_LY65x32=$DOCUMENTS
YAML_LY130x16=
YAML_LY260x8=
YAML_LY520x4=
YAML_LY1040x2=
YAML_TY1LTRLY=
YAML_L500=
YAML_L1000=




OUTDIR=$DOCUMENTS/projects-data/genomatch/outputs
MAINPY=$DOCUMENTS/projects-src/genomatch/src/genomatch/main.py

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1
CPU=16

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
  --combinatorial \
  -P cells \
  -A \
  -C