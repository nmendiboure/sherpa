#!/bin/bash

# Set home directory and data directories
GENOME=/home/nicolas/Documents/data/genomatch/inputs/S288c-Lys2.fa
SPARSE=/home/nicolas/Documents/data/genomatch/inputs/AD265-266/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_20kb.mat.tsv
FRAGS=/home/nicolas/Documents/data/genomatch/inputs/AD265-266/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_20kb.frags.tsv
KSIZE=8

export NUMEXPR_MAX_THREADS=20

mpiexec -np 14 --bind-to core --map-by core genomatch kmerize -g $GENOME -s $SPARSE -f $FRAGS -k $KSIZE -b 20kb -F
