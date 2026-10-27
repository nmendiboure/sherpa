"""
Genome k-mer index: where every k-mer of the genome sits, on both strands.
Depends on the fasta and k only. The Hi-C and its bins belong to qmap.

    genome      every sequence glued: chr1 watson, chr1 crick, chr2 watson ...
                crick is the reverse complement, so positions are strand-local like in SHERPA
    seq_*       one row per (chr, strand): chrom, strand, start in genome, size
    kmer_ptr    the occurrences of k-mer code c are occ[kmer_ptr[c]:kmer_ptr[c + 1]]
    occ         start of each occurrence in genome

Inside one k-mer, occurrences come in genome order (chr1 watson by position, chr1 crick, ...),
the same rows in the same order as kmerus[kmer][:, :3] in the SHERPA npz.

usage:
    python -m sherpa.reduced.kmerus.build -f FASTA -k 8 -o CACHES
"""

import argparse
import time
from os.path import basename, join

import numpy as np

from sherpa.reduced import cache
from sherpa.reduced.kmerus.store import Kmerus, encode


# complement of every IUPAC letter, so a reverse complement never loses a base
COMPLEMENT = bytes.maketrans(b"acgtrymkbdhvnswACGTRYMKBDHVNSW", b"tgcayrkmvhdbnswTGCAYRKMVHDBNSW")


def read_fasta(path):
    # {chr id: lowercase sequence as bytes}, in file order. Only "chr<int>" records are kept,
    # the id being the integer (">chr5  (576,874 bp)" -> 5).
    chroms, name, lines = {}, None, []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    chroms[name] = "".join(lines).lower().encode()
                head = line[1:].split()[0].lower()
                name = int(head[3:]) if head.startswith("chr") and head[3:].isdigit() else None
                if name is None:
                    print(f"[KMR] [WARN] {head} skipped, not chr<int>", flush=True)
                lines = []
            elif name is not None:
                lines.append(line.strip())
    if name is not None:
        chroms[name] = "".join(lines).lower().encode()
    return chroms


def describe(fasta_path, ksize):
    name = basename(fasta_path).split(".")[0]
    return cache.stamp({
        "block": Kmerus.BLOCK,
        "version": Kmerus.VERSION,
        "key": f"{name}_k{ksize}",
        "inputs": {"fasta": {"file": basename(fasta_path), "sha1": cache.sha1_file(fasta_path)}},
        "params": {"ksize": int(ksize)},
    })


def build(fasta_path, ksize):
    t0 = time.time()
    chroms = read_fasta(fasta_path)

    # Glue the sequences, chromosomes in fasta order, watson then crick
    parts, chrom, strand, start, size = [], [], [], [], []
    codes, where = [], []
    offset = 0
    for chr_id, watson in chroms.items():
        crick = watson.translate(COMPLEMENT)[::-1]
        for st, seq in ((0, watson), (1, crick)):
            c = encode(seq, ksize)
            ok = np.flatnonzero(c >= 0)
            codes.append(c[ok])
            where.append(ok + offset)
            parts.append(np.frombuffer(seq, dtype=np.uint8))
            chrom.append(chr_id)
            strand.append(st)
            start.append(offset)
            size.append(len(seq))
            offset += len(seq)
    codes = np.concatenate(codes)
    where = np.concatenate(where)
    print(f"[KMR] {len(codes):,} k-mers read ({time.time() - t0:.1f} s)", flush=True)

    # Group by code. Stable sort keeps genome order inside each k-mer.
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes, minlength=4 ** ksize)
    kmer_ptr = np.zeros(4 ** ksize + 1, dtype=np.int64)
    np.cumsum(counts, out=kmer_ptr[1:])
    print(f"[KMR] sorted ({time.time() - t0:.1f} s)", flush=True)

    cols = {
        "genome": np.concatenate(parts),
        "seq_chrom": np.array(chrom, dtype=np.uint8),
        "seq_strand": np.array(strand, dtype=np.uint8),
        "seq_start": np.array(start, dtype=np.int64),
        "seq_size": np.array(size, dtype=np.int64),
        "kmer_ptr": kmer_ptr,
        "occ": where[order].astype(np.uint32 if offset < 2 ** 32 else np.int64),
    }
    stats = {
        "genome_size": int(offset),
        "chromosomes": {int(c): len(s) for c, s in chroms.items()},
        "n_occ": int(len(codes)),
        "n_kmers_seen": int((counts > 0).sum()),
    }
    return cols, stats


def main():
    p = argparse.ArgumentParser(description="Build the k-mer index of one genome.")
    p.add_argument("-f", "--fasta", required=True)
    p.add_argument("-k", "--ksize", required=True, type=int)
    p.add_argument("-o", "--out", required=True, help="caches root, writes <out>/kmerus/<key>/")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    meta = describe(args.fasta, args.ksize)
    out_dir = join(args.out, Kmerus.BLOCK, meta["key"])
    if cache.is_built(out_dir, meta) and not args.force:
        print(f"[KMR] up to date -> {out_dir}", flush=True)
        return
    cols, stats = build(args.fasta, args.ksize)
    cache.save(out_dir, cols, dict(meta, stats=stats))
    print(f"[KMR] saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
