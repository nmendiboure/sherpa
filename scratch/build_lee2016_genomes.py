# Lee & Haber 2016 genomes: leu2 deleted (N) + LEU2 donors written by replacement at <pos_kb> * 1000.

from Bio import SeqIO
from Bio.Seq import Seq

# LEU2 XhoI-SalI fragment on chr3 (0-based, half-open) and the KpnI site where HO cuts in leu2::HOcs
LEU2_START = 90674
LEU2_END = 92896
LEU2_KPNI = 91569


def read_loci(path: str, dsb: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        lines = [line.split() for line in f if line.strip() and not line.startswith("#")]
    rows = [dict(zip(lines[0], values)) for values in lines[1:]]
    return [r for r in rows if r["dsb"] == dsb]


def build_genome(ref_fa: str, loci_txt: str, out_fa: str, dsb: str, loci: list[str] | None = None) -> None:
    records = list(SeqIO.parse(ref_fa, "fasta"))
    seqs = {r.id: str(r.seq) for r in records}

    leu2 = seqs["chr3"][LEU2_START:LEU2_END].upper()
    assert leu2.startswith("CTCGAG") and leu2.endswith("GTCGAC")
    assert seqs["chr3"][LEU2_KPNI:LEU2_KPNI + 6].upper() == "GGTACC"

    # leu2::KAN
    s = seqs["chr3"]
    seqs["chr3"] = s[:LEU2_START] + "N" * len(leu2) + s[LEU2_END:]

    rows = read_loci(loci_txt, dsb)
    if loci is not None:
        rows = [r for r in rows if r["locus"] in loci]
        assert len(rows) == len(loci), f"missing loci: {set(loci) - {r['locus'] for r in rows}}"

    for r in rows:
        chrom = f"chr{r['chr']}"
        start = int(r["pos_kb"]) * 1000
        s = seqs[chrom]
        assert "N" not in s[start:start + len(leu2)].upper(), f"locus {r['locus']} overlaps N"
        seqs[chrom] = s[:start] + leu2 + s[start + len(leu2):]

    for rec in records:
        assert len(seqs[rec.id]) == len(rec.seq)
        rec.seq = Seq(seqs[rec.id])

    with open(out_fa, "w", encoding="utf-8") as out:
        SeqIO.write(records, out, "fasta")
    print(f"{out_fa}: leu2 deleted, {len(rows)} LEU2 donor(s)")


if __name__ == "__main__":
    ref_fa = "resources/lee2016/genomes/S288c-Lys2.fa"
    loci_txt = "resources/lee2016/loci.txt"
    out_dir = "resources/lee2016/genomes"

    build_genome(ref_fa, loci_txt, f"{out_dir}/S288c-Leu2-pool24.fa", dsb="can1")
    build_genome(ref_fa, loci_txt, f"{out_dir}/S288c-Leu2-L1.fa", dsb="can1", loci=["1"])
    build_genome(ref_fa, loci_txt, f"{out_dir}/S288c-Leu2-L19.fa", dsb="can1", loci=["19"])
