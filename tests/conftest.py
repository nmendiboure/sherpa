"""What the tests share: a tiny genome, its yaml, and `sherpa run` on them.

    tiny_genome     the fasta, the kmerus and the filament
    make_config     make_config(k_on=2) -> the path of a yaml
    run             run(config, "-A") -> the folder of the batch

helpers.py reads what a run has written.

Everything is built in a temporary directory from fixed seeds, so the tests need
neither resources/ archives nor cooler: three random chromosomes of 30 kb, a
copy of the filament sequence inserted on chr2 as the donor, and a synthetic
Hi-C map (intra-chromosomal decay, uniform inter-chromosomal floor).
"""

import json
import os
from os.path import join

import numpy as np
import pytest
import yaml
from helpers import sherpa

import sherpa.kmerization as km
import sherpa.model.genome as gn

KSIZE = 8
BIN_SIZE = 5_000
CHR_SIZE = 30_000
N_CHR = 3
DONOR_CHR, DONOR_START = 2, 10_000
DSB_POS = "1:15000"
FILAMENT_SIZE = 300
DONOR = {"name": "DONOR", "chr": DONOR_CHR, "strand": 0,
         "start": DONOR_START, "end": DONOR_START + FILAMENT_SIZE}

PARAMETERS = {
    "n_hours": 2, "dt": 2, "dump_every": 120,
    "k_on": 1.2, "k_off1": 0.7, "k_dloop": 0.2,
    "k_off2": 0.165, "k_dext": 0.2, "k_stop": 0.01, "k_clip": 0.05, "l_flap": 30,
    "koff1_adj": 0.7, "mm_gap_rad51": 4, "l_commit": 20,
    "l_ref": 100, "l_half": 25, "s_mm": 1.3,
    "k_jump1_max": 0.16, "k_jump2": 0.05, "tau_open": 180,
    "tau_cut": 22, "v_resec": 65,
    "hic_epsilon": 0.01, "kmer_spacing": 1, "rdh54_per_kb": 5,
    "rdh54_blocks_elongation": True, "n_cells": 4,
    "frags_on_move": "drop", "dloops_on_move": "anchor",
    "seed_zero": 1999,
}

AGGR = {
    "crosslinkers": [250, 500, 1000, 2000],
    "smoothing_dlc": 0, "smoothing_ratio": 240,
    "hours_4c": [1, 2], "smoothing_4c": 480, "convolution_4c": 10_000, "bin_size_4c": 1_000,
    "list": [],
}


def _random_seq(rng, n):
    return "".join(rng.choice(list("ACGT"), size=n))


@pytest.fixture(scope="session")
def tiny_genome(tmp_path_factory):
    """fasta, kmerus directory and filament sequence of the synthetic genome."""
    root = tmp_path_factory.mktemp("genome")
    rng = np.random.default_rng(7)

    filament = _random_seq(rng, FILAMENT_SIZE)
    chroms = {c: _random_seq(rng, CHR_SIZE) for c in range(1, N_CHR + 1)}
    s = chroms[DONOR_CHR]
    chroms[DONOR_CHR] = s[:DONOR_START] + filament + s[DONOR_START + FILAMENT_SIZE:]

    fasta = join(root, "tiny.fa")
    with open(fasta, "w", encoding="utf-8") as fh:
        for c, seq in chroms.items():
            fh.write(f">chr{c}\n")
            for i in range(0, len(seq), 80):
                fh.write(seq[i:i + 80] + "\n")

    n_per_chr = CHR_SIZE // BIN_SIZE
    bin_chr = np.repeat(np.arange(1, N_CHR + 1), n_per_chr).astype(np.uint8)
    bin_start = np.tile(np.arange(n_per_chr) * BIN_SIZE, N_CHR).astype(np.int64)
    same = bin_chr[:, None] == bin_chr[None, :]
    dist = np.abs(bin_start[:, None] - bin_start[None, :]) / BIN_SIZE
    hic = np.where(same, 100.0 / (1.0 + dist), 5.0)

    genome = gn.Genome(fasta_path=fasta, binsize=BIN_SIZE)
    cols = km.index_kmers(genome, KSIZE, BIN_SIZE, bin_chr, bin_start)
    cols.update(hic=hic, bin_chr=bin_chr, bin_start=bin_start)

    kmerus = join(root, f"tiny_kmerus_k{KSIZE}_{BIN_SIZE}bp_raw")
    os.makedirs(kmerus)
    for name, arr in cols.items():
        np.save(join(kmerus, f"{name}.npy"), np.ascontiguousarray(arr))
    meta = {
        "format": km.FORMAT, "version": km.VERSION,
        "ksize": KSIZE, "bin_size": BIN_SIZE, "balanced": False,
        "fasta": {"file": "tiny.fa", "sha1": km.sha1_file(fasta)},
        "mcool": {"file": "synthetic"},
        "chr_sizes": {str(c): CHR_SIZE for c in chroms},
        "n_occ": int(len(cols["occ_pos"])),
        "n_occ_outside_hic": int((cols["occ_bin"] < 0).sum()),
        "n_bins": int(len(bin_chr)),
    }
    with open(join(kmerus, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh)

    return {"fasta": fasta, "kmerus": kmerus, "filament": filament, "chroms": chroms}


@pytest.fixture
def make_config(tmp_path, tiny_genome):
    """make_config(k_on=2, plots={"list": ["ecdf"]}) -> the path of a yaml for the tiny genome.

    without: a parameter to leave out. plots, filament: keys to change in `plots: aggr:` and
    `filament:`. The parameters come last."""
    def _make(name="run.yaml", *, without=None, plots=None, plot_format="png", donors=None,
              filament=None, scan=None, **parameters):
        params = {**PARAMETERS, **parameters}
        params.pop(without, None)
        config = {
            "parameters": params,
            "plots": {"format": plot_format, "traj": {"n": 0, "list": []},
                      "aggr": {**AGGR, **(plots or {})}},
            "filament": {"name": "TINY", "sequence": tiny_genome["filament"], "dsb_pos": DSB_POS,
                         **(filament or {})},
            "donors": donors or [DONOR],
        }
        if scan:
            config["scan"] = scan
        path = tmp_path / name
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        return path
    return _make


@pytest.fixture
def run(tmp_path, tiny_genome):
    """run(config, "-A", command="grid", out="a") -> the folder of the batch, a/batch."""
    def _run(config, *options, command="run", out="out"):
        sherpa(command, "-f", tiny_genome["fasta"], "-k", tiny_genome["kmerus"], "-y", config,
               "-o", tmp_path / out, "-N", "batch", *options)
        return tmp_path / out / "batch"
    return _run
