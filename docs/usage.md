# Usage (version 1.2)

`sherpa <command> -h` prints every option of a command. This page explains the inputs, the
simulation commands and what they write. Analyses: [analysis.md](analysis.md). Cores:
[parallel.md](parallel.md). Clusters: [cluster.md](cluster.md).

## Inputs

| Input | Format | Where |
|---|---|---|
| genome | FASTA, chromosomes named `chr1`…`chr16` as in the Hi-C map | `resources/genomes/` |
| Hi-C map | multi-resolution `.mcool` (1, 2, 4, 5, 8, 10, 20, 40 kb) | `resources/hicmap/` |
| configuration | YAML, see below | `config/` |
| measured DLC, DLE | TSV `time_hour  time_frac  mean  sd  n` | `resources/dlc/`, `resources/dle/` |
| measured 4C | TSV `chr  chr_bins  genome_bins  frequency` | `resources/4c/` |

`bash bash/unpack_resources.sh` unpacks the genomes and the Hi-C map in place, once.
[resources/README.md](../resources/README.md) describes every file.

The genome must carry the donors of the configuration:

| Genome | Donors it carries |
|---|---|
| `S288c-Lys2.fa` | LYS2 (chr II 339,258–341,327); identical to R64 |
| `S288c-Can1.fa`, `S288c-Lys2-Can1.fa` | CAN1 (chr V 33,026–35,095), + LYS2 |
| `S288c-Lys2-L200.fa`, `S288c-Lys2-L600.fa` | a 200 / 600-nt donor at the CAN1 locus, + LYS2 |
| `lee2016/S288c-Leu2-*.fa` | the LEU2 donors of Lee et al. 2016 |

## Configuration file

A YAML has four blocks. Start from [config/run/Lys2_LY.yaml](../config/run/Lys2_LY.yaml).

```yaml
parameters:          # model parameters (docs/model.md); a list = a sweep
  k_on: 1.2
  k_off1: [0.35, 0.7, 1.4]
  n_cells: 6000
  ...
plots:               # which figures to draw, and the readout settings
  format: pdf
  traj: {n: 5, list: [...]}           # single-cell figures, for n random cells
  aggr: {crosslinkers: [250, 500, 1000, 2000], step_4c_hour: [2, 4, 6, 8], list: [...]}
filament:
  name: LY
  sequence: ATGACTAACG...              # 5′→3′, the resected strand
  dsb_pos: 5:116167                   # chr:position of the break
donors:
  - {name: LYS2, chr: 2, strand: 1, start: 339258, end: 341327}
```

The folder of a yaml is the command that runs it:

| Folder | Content | Run with |
|---|---|---|
| `config/run/` | the reference `Lys2_LY.yaml`, the other filaments and donors, Lee et al. 2016 | `sherpa run` |
| `config/scan/` | calibration designs, one per construct, same `parameters` block | `sherpa scan` |
| `config/grid/` | one- or two-parameter grids | `sherpa grid` |

Every file is named `<donors>_<filament>[__<param>...].yaml`:

- `<donors>`: the genome without `S288c-`, donors joined by `-`. `Lys2-Can1_LY.yaml` runs on
  `S288c-Lys2-Can1.fa`, `Leu2-pool24_L2R.yaml` on `lee2016/S288c-Leu2-pool24.fa`.
- `<filament>`: the `filament.name` of the yaml (`LY`, `L500`, `Ty1LTR-LY`, `LY65x32`...).
- `__<param>`: in a grid, each swept parameter, by its yaml key.

So the scripts of `bash/` find the command and the genome on their own, and one regex reads every
name (in `tests/test_config_names.py`, which checks them all). A scan yaml has one more block,
`scan:`, its number of Sobol points (below).

| Filament | Length (nt) | What it is |
|---|---|---|
| `LY` | 2,069 | reference, homologous to LYS2 |
| `L`, `L500` | 1,045, 500 | first 1 kb / 500 nt of LY |
| `Ty1LTR-LY` | 2,469 | LY with a 0.4 kb Ty1 LTR on its 5′ side |
| `LY<B>x<n>` | 2,105–3,305 | LY in n blocks of B nt separated by 40-nt inserts |
| `L2R` | 1,321 | LEU2 filament at a CAN1 DSB (Lee et al. 2016) |

The sequences of every filament are in [resources/filaments-sequences.yaml](../resources/filaments-sequences.yaml).

## `kmerize`: index the genome once

```bash
sherpa kmerize -b 5kb -k 8 -g resources/genomes/S288c-Lys2.fa -m resources/hicmap/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool -o resources/kmerus
```

It writes the folder `resources/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw/` (230 MB, about 5 s): where
every 8-mer occurs on both strands, which Hi-C bin each occurrence falls in, and the Hi-C matrix at
that resolution. Its files are read by memory map, so every worker of a run shares them.

| Option | Meaning |
|---|---|
| `-b` | bin size, one of the resolutions of the `.mcool` |
| `--balanced` | ICE-balanced contacts instead of raw counts (folder suffix `_balanced`) |
| `-F` | overwrite an existing kmerus |

Build one kmerus per genome and per resolution. 5 kb is the working resolution.

## `run`: simulate one parameter set

```bash
sherpa run -f resources/genomes/S288c-Lys2.fa -k resources/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw -y config/run/Lys2_LY.yaml -o outputs/run -N Lys2_LY -A
```

`run` simulates the parameter set written in the yaml, `n_cells` cells each, on every physical
core of the machine. About 0.3 s per cell and per core: the 6,000 cells of the reference take 2 to
3 min on 14 cores. Lists of the same length in the yaml are read together: lists of 3 values make
3 parameter sets.

| Option | Meaning |
|---|---|
| `-N NAME` | batch folder `OUTDIR/NAME/` (default: a timestamp) |
| `-n N` | N cells instead of the yaml's `n_cells`, same uid: a quick try |
| `-A` | pool the cells and draw the figures at the end of each parameter set |
| `-K` | keep the per-cell files; without it they are deleted once pooled (`-A`) |
| `-C` | archive each `<uid>/` as `<uid>.tar` |
| `-w N` | worker processes (default: one per physical core); `-w 1` runs in one process, for a debugger |
| `-T TMPDIR` | write on a local disk, move each `<uid>.tar` to the batch at the end (implies `-C`) |

To step through a cell in a debugger, run one cell in one process: `-n 1 -w 1`.

A failed parameter set (an error in a cell, a worker killed for lack of memory) does not stop the
others. The run then ends with status 1 and names the failed uids.

## `scan`: sample the lists of a yaml with Sobol points

```bash
sherpa scan -p 16 -f resources/genomes/S288c-Lys2.fa -k resources/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw -y config/scan/Lys2_LY.yaml -o outputs/scan -N Lys2_LY -A -C
```

`scan` reads points of a scrambled Sobol sequence, a fixed list of points that covers the space
evenly, snaps each one onto the lists of the yaml, then runs them like `run`. How many points, and
which block of them, is written in the yaml:

```yaml
scan:
  points: 8192   # a power of 2: Sobol points are evenly spread only in blocks of 2^m
  block: 0       # 1: the next 8192 points, to extend a finished study
```

On the `config/scan/` grids no two points land on the same grid point: N points, N parameter sets.

| Option | Meaning |
|---|---|
| `-p N` | N points instead of the yaml's: `-p 16` for a quick try; `-p 18000` stops and proposes 16384 or 32768 |
| `--block B` | block B instead of the yaml's |
| `--shard-id K --n-shards S` | S a power of 2: this job reads the K-th of S equal blocks of the points ([cluster.md](cluster.md)) |
| `-E TSV` | skip the parameter sets of an earlier `parameters_space.tsv` or `completed_datasets.tsv` |

The other options are those of `run` (`-n`, `-A`, `-C`, `-w`...).

## `grid`: run every combination of the lists of a yaml

```bash
sherpa grid -f resources/genomes/S288c-Lys2.fa -k resources/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw -y config/grid/Lys2_LY__k_on__k_off1.yaml -o outputs/grid -N Lys2_LY__k_on__k_off1 -A -C
```

`grid` runs the full factorial grid: two lists of 30 values give 900 parameter sets. It has no cap:
it prints the number of sets and of cells first, and the user decides.

| Option | Meaning |
|---|---|
| `--part-id P --n-parts M` | this job runs every M-th set of the grid, from set P ([cluster.md](cluster.md)) |
| `-E TSV` | skip the parameter sets of an earlier `parameters_space.tsv` or `completed_datasets.tsv` |

The same command again on the same batch (`-N`) resumes it: the sets of its
`completed_datasets.tsv` are skipped, the failed or unfinished ones run again. This holds for `run`
and `scan` too.

## `aggregate`: pool the cells of one parameter set

```bash
sherpa aggregate -s outputs/run/Lys2_LY/<uid> -k resources/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw
```

This is what `run -A` does at the end of each set; use it after a run made without `-A`. `-k` is
only read by the Hi-C position figure.

## `compress`, `extract`, `merge`: move batches around

| Command | Does |
|---|---|
| `sherpa compress -s OUT/NAME/<uid> -r` | `<uid>/` → `<uid>.tar` (`-r` removes the folder) |
| `sherpa extract -b OUT/NAME` | every `<uid>.tar` under `NAME/` → `<uid>/`, in parallel; removes the archive unless `--keep-tar` |
| `sherpa merge -o OUT/NAME_merged -b OUT/NAME` | one batch from several runs, shards or parts, without moving the data |

`merge` writes a `manifest.tsv` that points at every `<uid>/`, wherever it is. Run `extract` first.

## `profile`

`sherpa profile` runs the first parameter set of a yaml under cProfile, in one process, and writes
`profiler.stats`. Open it with `snakeviz` or `tuna` (`pip install -e ".[profile]"`). `-n 200`
profiles 200 cells, about 1.5 min, instead of the whole yaml.

## Outputs

```
OUTDIR/NAME/
  Lys2_LY.yaml                  copy of the configuration
  parameters_space.tsv          every parameter set of the run, by uid
  completed_datasets.tsv        those already finished
  sobol_design.json             scan only: the Sobol points read, and the next block
  <uid>/                        (or <uid>.tar with -C)
    <uid>.yaml                  the exact parameters of this set
    bins_meta.yaml              bins, DSB bin, donor bins
    records/
      trajectories/ statistics/ occupancy/     per cell (see -K)
      aggregated/               pooled over cells
    plots/                      figures
```

| File in `records/aggregated/` | Content |
|---|---|
| `<fil>_<donor>_dlc_crosslinked_aggr.npz` | DLC per crosslink spacing (`arr250`, `arr500`…; `arr1` = raw bp) |
| `<fil>_<donor>_dlc_raw.npz` | bp of D-loop on the donor, per cell and time |
| `<fil>_ecdf_aggr.npz` | ECDFs: first association, first D-loop, first extension, stop; globally and per donor (`LYS2_t_1st_dext` = DLE) |
| `<fil>_4c_profiles_aggr.npz` | 4C-like profiles at `step_4c_hour` |
| `<fil>_bins_aggr.npz` | filament contacts per bin over time, all and D-loops only |
| `<fil>_frac_bp_aggr.npz` | fraction of the filament paired: total, per donor, off-target |
| `<fil>_mi_aggr.npz` | multi-invasions: cells holding several D-loops at once |
| `<fil>_dloops.tsv.gz` | one row per D-loop: times, size, 3′ tail, bin, donor |
| `<fil>_summary_stats.tsv.gz` | one column per cell: first-event times, counts |

Contacts per bin and occupancy are recorded every `capture_every_min`; event times are in steps of
`dt`.

## Tests

```bash
pip install -e ".[test]" && python -m pytest
```

About 270 tests, a few seconds, on a synthetic genome. `tests/test_run.py` compares a seeded run with
`tests/golden/tiny_run.json`; after a deliberate change of the model, regenerate it with
`SHERPA_UPDATE_GOLDEN=1 python -m pytest tests/test_run.py`.
