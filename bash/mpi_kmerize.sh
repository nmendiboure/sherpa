#!/bin/bash

# Set home directory and data directories
GENOME=/home/nicolas/Documents/data/genomatch/inputs/S288c-Lys2.fa
SSHIC=/home/nicolas/Documents/data/genomatch/inputs/AD403.tsv
K=8

# Activate the conda environment
conda activate genomatch

export NUMEXPR_MAX_THREADS=20

mpiexec -n 14 genomatch kmerize -g $GENOME -s $SSHIC -k $K -p 18605 -p 18611 -p 18614 -p 18589