#!/bin/bash

# Set home directory and data directories

DOCUMENTS=/home/$USER/Documents
OUTDIR=$DOCUMENTS/projects-data/sherpa/outputs
MAINPY=$DOCUMENTS/projects-src/sherpa/src/sherpa/main.py


NUMEXPR_MAX_THREADS=32
CPU=14

# Genomes FASTA (uncomment the one you want to run)
FASTA=$DOCUMENTS/projects-data/sherpa/inputs/genomes/S288c-Lys2.fa
#FASTA=$DOCUMENTS/projects-data/sherpa/inputs/genomes/S288c-Can1.fa
#FASTA=$DOCUMENTS/projects-data/sherpa/inputs/genomes/S288c-Lys2-Can1.fa
#FASTA=$DOCUMENTS/projects-data/sherpa/inputs/genomes/S288c-Lys2-L200.fa
#FASTA=$DOCUMENTS/projects-data/sherpa/inputs/genomes/S288c-Lys2-L600.fa
#FASTA=$DOCUMENTS/projects-data/sherpa/inputs/genomes/S288c-Leu2-pool24.fa

# Binning (uncomment the one you want to run)
#BINNING="2000bp"
#BINNING="4000bp"
BINNING="5000bp"
#BINNING="8000bp"
#BINNING="10000bp"
#BINNING="20000bp"

# Kmerus directories, built with `sherpa kmerize` (uncomment the one you want to run)
KMERUS=$DOCUMENTS/projects-data/sherpa/inputs/kmerus/S288c-Lys2_kmerus_k8_${BINNING}_raw
#KMERUS=$DOCUMENTS/projects-data/sherpa/inputs/kmerus/S288c-Can1_kmerus_k8_${BINNING}_raw
#KMERUS=$DOCUMENTS/projects-data/sherpa/inputs/kmerus/S288c-Lys2-Can1_kmerus_k8_${BINNING}_raw
#KMERUS=$DOCUMENTS/projects-data/sherpa/inputs/kmerus/S288c-Leu2-pool24_kmerus_k8_5000bp_raw


# YAML files (uncomment the one you want to run)
YAML=$DOCUMENTS/projects-src/sherpa/yaml/Lys2_LY.yaml
#YAML=$DOCUMENTS/projects-src/sherpa/yaml/variants/Lys2_L.yaml
#YAML=$DOCUMENTS/projects-src/sherpa/yaml/variants/Lys2_L500.yaml
#YAML=$DOCUMENTS/projects-src/sherpa/yaml/variants/Can1_LY.yaml
#YAML=$DOCUMENTS/projects-src/sherpa/yaml/variants/Lys2-Can1_LY.yaml
#YAML=$DOCUMENTS/projects-src/sherpa/yaml/variants/Lys2-L200_LY.yaml
#YAML=$DOCUMENTS/projects-src/sherpa/yaml/variants/Lys2-L600_LY.yaml
#YAML=$DOCUMENTS/projects-src/sherpa/yaml/variants/Lys2_LY65x32.yaml
#YAML=$DOCUMENTS/projects-src/sherpa/yaml/variants/Lys2_LY130x16.yaml
#YAML=$DOCUMENTS/projects-src/sherpa/yaml/variants/Lys2_LY260x8.yaml
#YAML=$DOCUMENTS/projects-src/sherpa/yaml/variants/Lys2_LY520x4.yaml
#YAML=$DOCUMENTS/projects-src/sherpa/yaml/variants/Lys2_LY1040x2.yaml
#YAML=$DOCUMENTS/projects-src/sherpa/yaml/variants/Lys2_Ty1LTR-LY.yaml

# Factors
#YAML=$DOCUMENTS/projects-src/sherpa/yaml/F/Lys2_Ty1LTR-LY__dloop_min_size.yaml

# Lee2016
#YAML=$DOCUMENTS/projects-src/sherpa/yaml/lee2016/Can1DSB_L2R_pool24.yaml


# Activate the conda environment
# shellcheck disable=SC1090
source ~/miniforge3/etc/profile.d/conda.sh
conda activate sherpa_env

export NUMEXPR_MAX_THREADS=$NUMEXPR_MAX_THREADS

mpiexec --bind-to core --map-by core -np $CPU python3 $MAINPY run \
  -f $FASTA \
  -k $KMERUS \
  -y $YAML \
  -o $OUTDIR \
  -A \
  -P cells \
  -K


