#!/usr/bin/bash

base_dir="/home/nicolas/Documents/Projects/dna_repair"
script="${base_dir}/main_hpc.py"
data_dir="${base_dir}/data"
inputs_dir="${data_dir}/inputs"
hic_contacts="${inputs_dir}/sshic/LeftDSB_sshic_contacts_20kb.tsv"
sequences="${inputs_dir}/sequences.tsv"
genome="S288c"
seed=999
timepoints=2000
cpu=1
cells=1
binsize=20000

run_batch() {
    python3 "$script" --data "$data_dir" \
                      --hic "$hic_contacts" \
                      --sequences "$sequences" \
                      --genome "$genome" \
                      --seed $seed \
                      --tp $timepoints \
                      --cpu $cpu \
                      --cells $cells \
                      --binsize $binsize \
                      --plot
}


run_batch