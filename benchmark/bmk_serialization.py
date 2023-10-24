import os
import pickle
import random
import numpy as np
from os.path import join, dirname
import classes.genome as gnm
import preprocess.create_index as ci
import utils.regex as bioreg
import utils.tools as tools

if "__main__" == __name__:
    cwd = os.getcwd()
    binning = 10**4
    random.seed(42)

    ########################
    # Load genome
    ########################
    genome = gnm.Genome("S288c")
    genome.read_file(join(dirname(cwd), "data", "inputs", "S288c.fa"))

    ########################
    # Generate kmer list
    ########################

    bases = ["a", "t", "g", "c"]
    kmers_list = []
    for k in range(10):
        kmer = "".join([random.choice(bases) for _ in range(8)])
        kmers_list.append(kmer)
    kmers_list = sorted(kmers_list)

    ###################################
    # Structure 1 : nested dicts
    ###################################
    res1 = {}
    for ii_k, kmer in enumerate(kmers_list):
        chr_bins_pos = {}
        genome_count = 0
        chr_count = {}

        for chr_id, chr_seq in genome.chr_sequences.items():
            chr_counter = 0
            nb_bins = len(chr_seq[0]) // binning + 1
            chr_bins_pos[chr_id] = {}
            for ii_bin in range(nb_bins):
                bin_start = ii_bin * binning
                bin_stop = (ii_bin + 1) * binning

                watson_seq = chr_seq[0][bin_start:bin_stop + 8]
                watson_positions = bioreg.find_kmers_index(watson_seq, kmer)

                if len(watson_positions) > 0:
                    chr_bins_pos[chr_id].setdefault(bin_start, ([], []))
                    chr_bins_pos[chr_id][bin_start][0].extend(watson_positions)

                crick_seq = chr_seq[1][bin_start:bin_stop + 8]
                crick_positions = bioreg.find_kmers_index(crick_seq, kmer)
                if len(crick_positions) > 0:
                    for ck in crick_positions:
                        ck_to_wt_bin, ck_to_wt_pos = tools.reverse_chr_bin_and_pos(
                            chr_len=genome.chr_lengths[chr_id],
                            current_bin=bin_start,
                            current_bin_pos=ck,
                            bin_size=binning
                        )
                        chr_bins_pos[chr_id].setdefault(ck_to_wt_bin, ([], []))
                        chr_bins_pos[chr_id][ck_to_wt_bin][1].append(ck_to_wt_pos)

                chr_counter += len(watson_positions) + len(crick_positions)
            chr_count[chr_id] = chr_counter
            genome_count += chr_counter

        res1[kmer] = {
            "genome_count": genome_count,
            "chr_count": chr_count,
            "chr_bins_pos": chr_bins_pos
        }

    #######################################
    # Structure 2 : mixed dicts and arrays
    #######################################
    tmp = []
    for ii_k, kmer in enumerate(kmers_list):
        tmp.append(ci.process_kmer([ii_k, kmer, genome]))
    res2 = {kmer: kmer_occ for kmer, kmer_occ in tmp}
    res2 = dict(sorted(res2.items(), key=lambda x: x[0].lower()))
