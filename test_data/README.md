# test_data

Everything needed to build a kmerus, run the reference configurations and calibrate them. The large
files are 7z archives: unpack them outside the repository, for example into `~/sherpa-data/`.

```bash
7z x test_data/S288c_genomes.7z -o$HOME/sherpa-data && 7z x test_data/AD265_AD266_mcool.7z -o$HOME/sherpa-data/hic
```

## Files

| File | Content | Used by |
|---|---|---|
| `S288c_genomes.7z` | `S288c_genomes/*.fa`, the genomes below, and `lee2016/loci.txt` | `kmerize -g`, `run -f` |
| `AD265_AD266_mcool.7z` | `AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool`, metaphase Hi-C without a donor, resolutions 1, 2, 4, 5, 8, 10, 20, 40 kb | `kmerize -m` |
| `AD265_266_1kb.7z` | the same map at 1 kb as hicstuff `.mat.tsv`, `.frags.tsv`, `.chr.tsv` | to rebuild the `.mcool` |
| `AD265_266_graal.7z` | the raw pairs (graal format) with the DpnII-HinfI fragment and contig tables | `bash/hicstuff_rebin_sparse` |
| `filaments-sequences.yaml` | the sequences of every filament (`L500`, `L`, `LY`, `LY<B>x<n>`, `Ty1LTR-LY`) | copied into the yamls |
| `dlc/`, `dle/` | measured wild-type DLC and DLE curves | `calibrate --dlc / --dle` |
| `4c/` | donorless ssHi-C 4C-like profiles at 2 h and 4 h | `calibrate --4c2h / --4c4h` |

## Genomes

| File | Donors it carries | Configurations |
|---|---|---|
| `S288c-Lys2.fa` | LYS2 (chr II 339,258–341,327). Identical to the R64 reference | `Lys2_*` |
| `S288c-Can1.fa` | CAN1 (chr V 33,026–35,095) | `Can1_LY` |
| `S288c-Lys2-Can1.fa` | LYS2 + CAN1 | `Lys2-Can1_LY` |
| `S288c-Lys2-L200.fa`, `S288c-Lys2-L600.fa` | LYS2 + 200 / 600 nt of LY at CAN1 | `Lys2-L200_LY`, `Lys2-L600_LY` |
| `lee2016/S288c-Leu2-L1.fa`, `-L19.fa`, `-pool24.fa` | LEU2 at locus 1, at locus 19, or at all 24 loci | `yaml/lee2016/` |

`lee2016/loci.txt` lists the 24 loci of Lee et al. 2016 (chromosome, position, viability, low Hi-C).

## Experimental curves

DLC and DLE are TSV files with columns `time_hour time_frac mean sd n`. Their names read
`<assay>_WT_<donors>_<homology>(<filament>)_<who>[_variant].tsv`:

| Part | Values |
|---|---|
| `<donors>` | `LYS2_only`, `CAN1_only`; `INTER_LYS2_CAN1` / `INTRA_LYS2_CAN1`: strain with both donors, signal at LYS2 (interchromosomal) / at CAN1 (intrachromosomal) |
| `<homology>(<filament>)` | `2kb(LY)`, `1kb(L)`, `500bp(L500)`, `LTR-LY(LTR-TY)`, `LTR-LY(LY)` (Ty1LTR-LY strain, the bracket naming the part read) |
| `<who>` | `AP` Aurèle Piazza, `JS` Jérôme Savocco, `YD` Yasmina Djeghmoum |
| variant | `transcribed`: transcribed donor; `bis`: second series |

A curve with `n = 1` has `sd = 0` (for example the CAN1 curves): it cannot be scored with an error bar.

4C profiles: columns `chr chr_bins genome_bins frequency`, 1 kb bins. Names read
`<sample>_S288c_<time>_donorless_4C_avg_<side>_<window>_noly[_pool<n>]_freq_1kb.tsv`. The average is
taken over the probes of the left DSB end within `0-4kb` or `0-7kb` of the break. `AD403` / `AD404` are
the 2 h / 4 h pair, `AD619` / `AD621` a second 2 h / 4 h pair (0–7 kb, pool of 6).
