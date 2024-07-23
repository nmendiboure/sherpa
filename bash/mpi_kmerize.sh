#!/bin/bash

# Set home directory and data directories
GENOME=/home/nicolas/Documents/data/genomatch/inputs/S288c-Lys2.fa
SPARSE=/home/nicolas/Documents/data/genomatch/inputs/AD265-266/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20.txt
FRAGS=/home/nicolas/Documents/data/genomatch/inputs/AD265-266/fragments_list_S288c_chr3_DpnIIHinfI.txt
CHROM=/home/nicolas/Documents/data/genomatch/inputs/AD265-266/info_contigs_S288c_chr3_DpnIIHinfI.txt
K=8

# Activate the conda environment
source /mnt/56659411-fe0d-40c1-862a-8e4becb9acd8/miniforge3/etc/profile.d/conda.sh
conda activate genomatch

export NUMEXPR_MAX_THREADS=20

mpiexec -np 8 --bind-to core --map-by core genomatch kmerize -g $GENOME -s $SPARSE -f $FRAGS -c $CHROM -k $K -b 20kb -F