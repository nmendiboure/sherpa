# Resources

Every input SHERPA needs, ready to use from the repository root. The large files are compressed to
keep the repository small: unpack them **in place**, once.

```bash
bash bash/unpack_resources.sh
```

The script needs `7z` (`sudo apt install p7zip-full`, or `brew install p7zip`). Add `--all` to also
unpack the raw Hi-C contacts, which only `scratch/hic_scripts/rebuild_hic.py` needs. Running it twice is safe.

Git versions only the files shipped here: this README, the `.7z` archives,
`filaments-sequences.yaml` and the measured curves of `dlc/`, `dle/` and `4c/`. Everything else in
`resources/` is ignored: the unpacked genomes and Hi-C, the kmerus that `sherpa kmerize` writes into
`kmerus/`, any index or cache. A new measured curve goes into `dlc/`, `dle/` or `4c/` and is
versioned; any other new kind of input must be added to the `resources/` block of `.gitignore`.

| Path | Content | Ready? |
|---|---|---|
| `S288c_genomes.7z` → `genomes/` | genomes (FASTA, `chr1`…`chr16`), one per donor set | unpack |
| `hicmap/AD265_AD266_S288c_1kb.7z` → `hicmap/*.mcool` | the Hi-C map, see below | unpack |
| `hicmap/AD265_AD266_raw.7z` | the raw contacts and the fragment list the map is built from | `--all` (~270 MB) |
| `hicmap/S288c_DSB_chr3_rDNA.7z` | the genome the Hi-C reads were aligned on, **not for simulations** | `--all` (12 MB) |
| `dlc/`, `dle/` | measured D-loop capture and D-loop extension | yes |
| `4c/` | measured donorless 4C-like profiles | yes |
| `filaments-sequences.yaml` | the sequence of each filament (L500, L, LY, LY blocks, Ty1LTR-LY), to paste into a configuration's `filament:` block | yes |
| `kmerus/` | written by `sherpa kmerize` | generated |

## Genomes

| File | Donors it carries | Configurations |
|---|---|---|
| `S288c-Lys2.fa` | LYS2 (chr II 339,258–341,327); identical to the S288c reference R64 | `Lys2_*` |
| `S288c-Can1.fa` | CAN1 (chr V 33,026–35,095) | `Can1_LY` |
| `S288c-Lys2-Can1.fa` | LYS2 + CAN1 | `Lys2-Can1_LY` |
| `S288c-Lys2-L200.fa`, `S288c-Lys2-L600.fa` | LYS2 + 200 / 600 nt of LY at the CAN1 locus | `Lys2-L200_LY`, `Lys2-L600_LY` |
| `lee2016/S288c-Leu2-L1.fa`, `-L19.fa`, `-pool24.fa` | LEU2 at locus 1, at locus 19, or at all 24 loci of Lee et al. 2016 | `config/run/Leu2-*_L2R.yaml` |

The genome must carry the donors that the configuration lists (`donors:` in the YAML).
`lee2016/loci.txt` lists the 24 loci (chromosome, position, viability, low Hi-C).

## Hi-C map

`AD265_AD266_S288c_1kb.mcool` is the merged AD265 + AD266 contact map of S288c, without a donor.
Its positions are those of `genomes/`. It holds the resolutions 1, 2, 4, 5, 8, 10, 20 and 40 kb,
each with a balancing `weight` column. `sherpa kmerize --binning 5kb` reads the 5 kb matrix as is;
`--balanced` reads it balanced.

`AD265_AD266_raw.7z` holds what the map is built from:

| File | Content |
|---|---|
| `AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20.txt` | contacts between restriction fragments (graal format) |
| `fragments_list_S288c_DSB_chr3_rDNA_DpnIIHinfI.txt` | position of the 74 860 fragments, on the genome the reads were aligned on |

`S288c_DSB_chr3_rDNA.7z` holds that genome: S288c with the DSB construct on chr5 (+1739 bp) and N on
LYS2, on 3 regions of chr3, on chr4:46-48 kb and on one of the two rDNA copies. The fragment list
is its digestion by DpnII and HinfI. Do not simulate on it: LYS2 is erased.

To rebuild the map: `bash bash/unpack_resources.sh --all`, then
`python scratch/hic_scripts/rebuild_hic.py`.

**LYS2 is estimated, not measured.** Its right half is masked with N in the alignment genome
(chr2:471836-473926), and the 1.6 kb before the mask have no reads, so they are most likely deleted
in the strain. The 4 bins of 1 kb at chr2:470-474 kb get the mean contacts of the 25 bins on each
side, at the same distance for chr2. This replaces 2289 measured contacts, all from the fragment
that holds the mask: they most likely come from its 190 bp after LYS2, but fall in bin 472 kb, where
the middle of the fragment is. On regions with data, this estimate is off by
about 15 % for the other chromosomes and 20 % on the same one. Every other value is measured.

The map shipped before 2.0.0 (`AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool`) was
built with the fragments of another genome. Its positions are shifted, by up to 12 kb after the
rDNA. Do not use it, nor any kmerus built on it.

## Measured curves

DLC and DLE are TSV files with columns `time_hour  time_frac  mean  sd  n`. Their names read
`<assay>_WT_<donors>_<homology>(<filament>)_<series>[_variant].tsv`; for example
`DLC_WT_LYS2_only_2kb(LY)_AP.tsv` is the LY filament (2 kb) with the LYS2 donor alone, series AP.

| Part | Values |
|---|---|
| `<donors>` | `LYS2_only`, `CAN1_only`; `INTER_LYS2_CAN1` / `INTRA_LYS2_CAN1`: the strain with both donors, signal at LYS2 (interchromosomal) / at CAN1 (intrachromosomal) |
| `<homology>(<filament>)` | `2kb(LY)`, `1kb(L)`, `500bp(L500)`; `LTR-LY(LTR-TY)` and `LTR-LY(LY)` for the Ty1LTR-LY strain, the bracket naming the part read |
| `<series>` | `AP` Aurèle Piazza, `JS` Jérôme Savocco, `YD` Yasmina Djeghmoum |
| variant | `transcribed`: transcribed donor; `bis`: second series |

4C profiles have columns `chr  chr_bins  genome_bins  frequency`, in 1 kb bins. Their names read
`<sample>_S288c_<time>_donorless_4C_avg_<side>_<window>_noly[_pool<n>]_freq_1kb.tsv`: the average
over the probes of the left DSB end within `0-4kb` or `0-7kb` of the break. `AD403` / `AD404` are
a 2 h / 4 h pair, `AD619` / `AD621` a second one (0–7 kb, pool of 6).

| Folder | Used by |
|---|---|
| `dlc/`, `dle/` | `sherpa calibrate --dlc / --dle` |
| `4c/` | `sherpa calibrate --4c2h / --4c4h` |

`calibrate` weights each time point by its `sd`. A curve with `n = 1` has `sd = 0`, such as the
CAN1 curves: it can be plotted, not fitted on its own.
