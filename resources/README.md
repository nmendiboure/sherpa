# Resources

Every input SHERPA needs, ready to use from the repository root. The large files are compressed to
keep the repository small: unpack them **in place**, once.

```bash
bash bash/unpack_resources.sh
```

The script needs `7z` (`sudo apt install p7zip-full`, or `brew install p7zip`). Add `--all` to also
unpack the raw Hi-C matrices, which no command needs.

Git versions only the files shipped here: this README, the `.7z` archives, `filaments-sequences.yaml`
and the measured curves in `dlc/`, `dle/` and `4c/`. Everything else in `resources/` is ignored:
the unpacked genomes and Hi-C, the kmerus that `sherpa kmerize` writes into `kmerus/`, and any index
or cache. A new measured curve goes into `dlc/`, `dle/` or `4c/` and is versioned. Any other new
kind of input must be added to the `resources/` block of `.gitignore`.

| Path | Content | Ready? |
|---|---|---|
| `S288c_genomes.7z` → `genomes/` | genomes (FASTA, `chr1`…`chr16`), one per donor set | unpack |
| `hicmap/AD265_AD266_mcool.7z` → `hicmap/*.mcool` | Hi-C map, see below | unpack |
| `hicmap/AD265_266_1kb.7z`, `hicmap/AD265_266_graal.7z` | the same map as a raw 1 kb matrix and as a fragment-level graal matrix | `--all` (~670 MB) |
| `dlc/` | measured D-loop kinetics (DLC) | yes |
| `dle/` | measured D-loop extension (DLE) | yes |
| `4c/` | measured donorless 4C profiles | yes |
| `filaments-sequences.yaml` | sequence of each filament (L500, L, LY, LY blocks, Ty1LTR-LY), to paste into a configuration's `filament:` block | yes |
| `kmerus/` | written by `sherpa kmerize` | generated |

## Genomes

| File | Donors it carries |
|---|---|
| `S288c-Lys2.fa` | LYS2 (chr II); identical to the S288c reference R64 |
| `S288c-Can1.fa`, `S288c-Lys2-Can1.fa` | CAN1 (chr V), + LYS2 |
| `S288c-Lys2-L200.fa`, `S288c-Lys2-L600.fa` | a 200 / 600-nt donor at the CAN1 locus, + LYS2 |
| `lee2016/S288c-Leu2-*.fa` | the LEU2 donors of Lee et al. 2016; `lee2016/loci.txt` lists the loci |

The genome must carry the donors that the configuration lists (`donors:` in the YAML).

## Hi-C map

`AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool` is the merged AD265 + AD266
contact map of S288c. It holds the resolutions 1, 2, 4, 5, 8, 10,
20 and 40 kb, each with a balancing `weight` column. `sherpa kmerize -b 5kb` reads the 5 kb
matrix as is, and `--balanced` reads it balanced.

## Measured curves

The file names read `<observable>_WT_<donor>_<filament length>(<filament>)_<series>.tsv`:

- `DLC_WT_LYS2_only_2kb(LY)_AP.tsv` is the LY filament (2 kb) with the LYS2 donor alone, series AP.
- `INTER_LYS2_CAN1` and `INTRA_LYS2_CAN1` are the two LYS2 + CAN1 series.
- `transcribed` names a second series of the same construct.

| Folder | Columns | Used by |
|---|---|---|
| `dlc/`, `dle/` | `time_hour  time_frac  mean  sd  n` | `sherpa calibrate --dlc / --dle` |
| `4c/` | `chr  chr_bins  genome_bins  frequency` (1 kb bins) | `sherpa calibrate --4c2h / --4c4h` |

`calibrate` weights each time point by its `sd`. A curve without `sd`, such as the CAN1 curves
(one replicate), can be plotted but not fitted on its own.
