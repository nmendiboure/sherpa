#!/bin/bash

# Set home directory and data directories

DOCUMENTS=/home/adminico/Documents
FASTA=$DOCUMENTS/projects-data/genomatch/inputs/S288c-Lys2.fa
SPARSE=$DOCUMENTS/projects-data/genomatch/inputs/AD265-266/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_20kb.mat.tsv
FRAGS=$DOCUMENTS/projects-data/genomatch/inputs/AD265-266/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_20kb.frags.tsv
OUTDIR=$DOCUMENTS/projects-data/genomatch/inputs
KSIZE=8
CPU=16
NUMEXPR_MAX_THREADS=20

# Activate the conda environment
# shellcheck disable=SC1090
source ~/miniforge3/etc/profile.d/conda.sh
conda activate genomatch_env

export NUMEXPR_MAX_THREADS=$NUMEXPR_MAX_THREADS


mpiexec -np $CPU --bind-to core --map-by core genomatch kmerize -g $FASTA -s $SPARSE -f $FRAGS -k $KSIZE -o $OUTDIR -b 20kb -F --plot-hic
