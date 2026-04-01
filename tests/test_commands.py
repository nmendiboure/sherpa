import os
from os.path import join, dirname
import genomatch.commands as cmd


GENOME = "/home/nicolas/Documents/projects/genomatch/test_data/S288c-Can1.fa"
SSHIC = "/home/nicolas/Documents/projects/genomatch/test_data/AD403.tsv"
PROBES = ['18605', '18611', '18614', '18589']
FILAMENTS = "/home/nicolas/Documents/projects/genomatch/test_data/filaments-sequences.yaml"
binning = 20000
OUTPUT = "/home/nicolas/Documents/projects/genomatch/test_data/"
MAX_CPU = 14


def test_kmerize():
    args = (
        "-g {0} -s {1} {2} -k 8 -b {3} -t {4}"
    ).format(
        GENOME,
        SSHIC,
        " ".join(["-p " + probe for probe in PROBES]),
        binning,
        MAX_CPU
    )
    proc = cmd.Kmerize(args.split(" "), {})
    proc.execute()


def test_run():
    args = "-i {0}".format("/home/nicolas/Documents/projects/genomatch/yaml/Can1_LY.yaml")
    proc = cmd.Run(args.split(" "), {})
    proc.execute()
