# Lee & Haber 2016 configs: template parameters/plots kept, filament + donors replaced.
# Filament = right end of leu2::HOcs (KpnI -> SalI, 1321 nt) as the 3' tail, i.e. Crick strand,
# so donors are given in strand-1 coordinates like LYS2. The left end is skipped: its first
# ~310 nt (delta / tRNA upstream of LEU2) have copies on every chromosome.

from Bio import SeqIO
from Bio.Seq import Seq

from build_lee2016_genomes import LEU2_END, LEU2_START, read_loci

KPNI_END = 91575
FIL_OFFSET = KPNI_END - LEU2_START
FIL_LEN = LEU2_END - KPNI_END
DSB_POS = "5:32580"     # middle of CAN1


def make_yaml(ref_fa: str, template: str, loci_txt: str, out_yaml: str, n_cells: int,
              loci: list[str] | None = None, ratios: list[str] | None = None,
              reference: str | None = None) -> None:
    ref = {r.id: str(r.seq).upper() for r in SeqIO.parse(ref_fa, "fasta")}
    filament = str(Seq(ref["chr3"][KPNI_END:LEU2_END]).reverse_complement())

    with open(template, encoding="utf-8") as f:
        head = f.read()
    head = head[:head.index("\nfilament:")]
    head = head.replace("  n_cells: 5000", f"  n_cells: {n_cells}")
    anchor = "    bin_size_4c             : 1_000\n"
    assert anchor in head
    if reference:
        head = head.replace(anchor, anchor + f"    position_reference      : {reference}\n")
    if ratios:
        head = head.replace(anchor, anchor + "\n    donor_ratios:\n" + "".join(f"      - {r}\n" for r in ratios))
    last_plot = "      - log10_hom_het_frac_bp\n"
    assert last_plot in head
    extra = ["position_contact", "position_windows", "position_measured", "position_kinetics"]
    if reference:
        extra.insert(1, "position_reference")
    if ratios:
        extra += ["inter_donors_dlc", "inter_donors_dle"]
    head = head.replace(last_plot, last_plot + "".join(f"      - {k}\n" for k in extra))

    lines = [head, "", "filament:", "  name: L2R", f"  sequence: {filament}", f"  dsb_pos: {DSB_POS}", "", "donors:"]
    rows = read_loci(loci_txt, "can1")
    if loci is not None:
        rows = [r for r in rows if r["locus"] in loci]
    for r in rows:
        chr_id = int(r["chr"])
        w_end = int(r["pos_kb"]) * 1000 + FIL_OFFSET + FIL_LEN
        start = len(ref[f"chr{chr_id}"]) - w_end
        lines += [
            f"  - name  : LEU2_{r['locus']}",
            f"    chr   : {chr_id}",
            "    strand: 1",
            f"    start : {start}",
            f"    end   : {start + FIL_LEN}",
            f"    viability: {r['viability']}",
            "",
        ]

    with open(out_yaml, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(out_yaml)


if __name__ == "__main__":
    ref_fa = "test_data/lee2016/genomes/S288c-Lys2.fa"
    template = "yaml/Lys2_LY.yaml"
    loci_txt = "test_data/lee2016/loci.txt"
    out_dir = "yaml/lee2016"

    make_yaml(ref_fa, template, loci_txt, f"{out_dir}/Can1DSB_L2R_pool24.yaml", 20000,
              ratios=["LEU2_1/LEU2_2", "LEU2_19/LEU2_2"], reference="LEU2_2")
    make_yaml(ref_fa, template, loci_txt, f"{out_dir}/Can1DSB_L2R_L1.yaml", 10000, loci=["1"])
    make_yaml(ref_fa, template, loci_txt, f"{out_dir}/Can1DSB_L2R_L19.yaml", 10000, loci=["19"])
