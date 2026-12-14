# Usage (version 1.0)

`sherpa <command> -h` prints every option of a command. This page explains the inputs, the commands
and what they write.

## Inputs

| Input | Format | Where |
|---|---|---|
| genome | FASTA, chromosomes named `chr1`…`chr16` as in the Hi-C map | `resources/genomes/` (from `S288c_genomes.7z`) |
| Hi-C map | multi-resolution `.mcool` | `resources/hicmap/` (from `AD265_AD266_mcool.7z`; 1, 2, 4, 5, 8, 10, 20, 40 kb) |
| configuration | YAML, see below | `yaml/` |
| measured DLC, DLE | TSV `time_hour  time_frac  mean  sd  n` | `resources/dlc/`, `resources/dle/` |
| measured 4C | TSV `chr  chr_bins  genome_bins  frequency` | `resources/4c/` |

Unpack the archives once with `bash bash/unpack_resources.sh`; [resources/README.md](../resources/README.md)
describes every file.

The genome must carry the donors of the configuration: use `S288c-Lys2-Can1.fa` for a LYS2 + CAN1
configuration, `S288c-Lys2-L200.fa` for L200, and so on.

| Genome | Donors it carries |
|---|---|
| `S288c-Lys2.fa` | LYS2 (chr II 339,258–341,327); identical to R64 |
| `S288c-Can1.fa`, `S288c-Lys2-Can1.fa` | CAN1 (chr V 33,026–35,095), + LYS2 |
| `S288c-Lys2-L200.fa`, `S288c-Lys2-L600.fa` | a 200 / 600-nt donor at the CAN1 locus (chr V from 33,026), + LYS2 |
| `lee2016/S288c-Leu2-*.fa` | the LEU2 donors of Lee et al. 2016 |

## Configuration file

A YAML file has four blocks. Start from [yaml/Lys2_LY.yaml](../yaml/Lys2_LY.yaml).

```yaml
parameters:          # model parameters, see docs/model.md; a list = a sweep
  r_on: 1.2
  r_off1: [0.35, 0.7, 1.4]
  n_cells: 5000
  ...
plots:               # which figures to draw, and the readout settings
  format: pdf
  traj: {n: 5, list: [...]}           # single-cell figures, for n random cells
  aggr: {crosslinkers: [500], step_4c_hour: [2, 4, 6, 8], bin_size_4c: 1000, list: [...]}
filament:
  name: LY
  sequence: ATGACTAACG...              # 5'→3', the resected strand
  dsb_pos: 5:116167                   # chr:position of the break
donors:
  - {name: LYS2, chr: 2, strand: 1, start: 339258, end: 341327}
```

| Folder | Content | Run with |
|---|---|---|
| `yaml/Lys2_LY.yaml` | reference: LY filament, LYS2 donor | `-m sequential` |
| `yaml/variants/` | other filaments and donors (L, L500, Ty1LTR-LY, LY blocks, CAN1, L200, L600) | `-m sequential` |
| `yaml/F/` | two-parameter grids, `<Donors>_<Filament>__<p1>__<p2>.yaml` | `-m factorial` |
| `yaml/X/` | calibration designs (one per construct, same parameter block) | `-m qmc` |
| `yaml/lee2016/` | DSB at CAN1, LEU2 donors of Lee et al. 2016 | `-m sequential` |
| `yaml/demo/` | small copies of the above (100 to 250 cells, a 6×6 grid, 12-set designs), used by the `.run/` and `.vscode/` configurations | as their source |

| Filament | Length (nt) | What it is |
|---|---|---|
| `LY` | 2,069 | reference, homologous to LYS2 |
| `L`, `L500` | 1,045, 500 | first 1 kb / 500 nt of LY |
| `Ty1LTR-LY` | 2,469 | LY with a Ty1 LTR on its 5′ side |
| `LY65x32` … `LY1040x2` | 2,105–3,305 | LY cut in n blocks of B nt by heterologous inserts |
| `L2R` | 1,321 | LEU2 filament at a CAN1 DSB (Lee et al. 2016) |

## Commands

### `kmerize`: index the genome once

```bash
sherpa kmerize -b 5kb -k 8 -g S288c-Lys2.fa -m hic.mcool -o kmerus/
```

Writes `kmerus/S288c-Lys2_kmerus_k8_5000bp_raw.npz` (~200 MB): the positions of every 8-mer on both
strands, their count per Hi-C bin, and the Hi-C matrix at that resolution. `-b` must be one of the
resolutions of the `.mcool`; `--balanced` uses ICE-balanced contacts instead of raw counts.

### `run`: simulate

```bash
sherpa run -f GENOME.fa -k KMERUS.npz -y CONF.yaml -o OUTDIR -N NAME -A
```

| Option | Meaning |
|---|---|
| `-N NAME` | batch folder `OUTDIR/NAME/` (default: a timestamp) |
| `-A` | pool the cells and draw the figures at the end of each parameter set |
| `-K` | keep the per-cell files; without it they are deleted once aggregated (`-A`) |
| `-C` | archive each `<uid>/` as `<uid>.tar` (after aggregation) |
| `-m sequential` (default) | the i-th values of every list go together; lists of equal length |
| `-m factorial` | every combination of the lists; refused above `-B` sets |
| `-m qmc -B 1000` | `-B` parameter sets drawn by a Sobol sequence on the yaml grids |
| `-P cells` / `-P datasets` | under MPI (required): spread the cells of each set, or the sets themselves |
| `-T TMPDIR` | write on the node's local disk, move `<uid>.tar` to the batch at the end (implies `-C`) |
| `-E params.tsv` | skip the parameter sets of an earlier `parameters_space.tsv` |
| `--shard-id`, `--n-shards` | qmc: one shard of a larger Sobol design |
| `--part-id`, `--n-parts` | factorial: one slice of the grid |

**Parallel runs.** Without `mpiexec`, everything runs on one core. With MPI:

```bash
mpiexec -n 16 sherpa run -f G.fa -k KMERUS.npz -y CONF.yaml -o OUT -N NAME -A -P cells
```

| `-P` | When |
|---|---|
| `cells` | few parameter sets, many cells; one machine |
| `datasets` | many parameter sets (factorial, qmc); several nodes |

### `aggregate`: pool the cells of one parameter set

```bash
sherpa aggregate -s OUT/NAME/<uid> -k KMERUS.npz
```

What `run -A` does at the end of each set; use it after a run made without `-A`. `-k` is only needed
for the Hi-C-position figure.

### `compress`, `extract`, `merge`: move batches around

| Command | Does |
|---|---|
| `sherpa compress -s OUT/NAME/<uid> -r` | `<uid>/` → `<uid>.tar` (`-r` removes the folder) |
| `sherpa extract -b OUT/NAME` | every `<uid>.tar` under `NAME/` → `<uid>/` (removes the archive unless `--keep-tar`) |
| `sherpa merge -o OUT/NAME_merged -b OUT/NAME_part1 -b OUT/NAME_part2` | one batch from several runs or shards, without moving the data |

### `importance`, `calibrate`, `compare`, `combine`: analyse a batch

These read a batch (extracted, or merged) of many parameter sets, typically a `yaml/X/` design.

| Command | Reads | Writes | Does |
|---|---|---|---|
| `importance -b BATCH` | the simulations only | `BATCH/importance/` | random forest + permutation importance: what each parameter does to each observable |
| `calibrate -b BATCH -n NAME --dlc F --dle F [--4c2h F --4c4h F]` | simulations + data | `BATCH/calib-NAME/` | fit → noise floor → joint fit → ABC posterior → figures |
| `compare -o OUT -c B1/calib-A -c B2/calib-A` | several calibrations | `OUT/` | a chain of designs (X1 → X2 → …): does the posterior tighten? |
| `combine -o OUT -n NAME -c L/calib-A -c LY/calib-A` | several calibrations | `OUT/combine-NAME/` | parameter sets accepted by several constructs at once |

`calibrate -s figures --recompute` redraws the figures of a calibration from its cached tables.
`-t` sets the number of worker processes (default 8).

The figures of the factorial grids (`yaml/F/`) are drawn by scripts, one per grid:

```bash
python src/sherpa/analysis/sweep/Lys2-LY__jump/main.py -b OUT/STUDY
```

### `profile`

`sherpa profile` runs one parameter set under cProfile and writes `profiler.stats`; open it with
`snakeviz` or `tuna`.

## Outputs

```
OUTDIR/NAME/
  CONF.yaml                     copy of the configuration
  parameters_space.tsv          every parameter set of the run, by uid
  completed_datasets.tsv        those already finished
  sobol_design.json             qmc only: where the Sobol stream stopped
  <uid>/
    <uid>.yaml                  the exact parameters of this set
    bins_meta.yaml              bins, DSB bin, donor bins
    records/
      trajectories/ statistics/ occupancy/     per cell (see -K)
      aggregated/               pooled over cells
    plots/                      figures
```

| File in `records/aggregated/` | Content |
|---|---|
| `<fil>_<donor>_dlc_crosslinked_aggr.npz` | DLC per crosslink spacing (`arr500`, …) |
| `<fil>_<donor>_dlc_raw.npz` | bp of D-loop on the donor, per cell and time |
| `<fil>_ecdf_aggr.npz` | ECDFs: first association, first D-loop, extension (`<donor>_t_recombination` = DLE) |
| `<fil>_4c_profiles_aggr.npz` | 4C-like profiles at `step_4c_hour` |
| `<fil>_bins_aggr.npz` | filament contacts per bin over time, all and D-loops only |
| `<fil>_frac_bp_aggr.npz` | fraction of the filament paired: total, per donor, elsewhere |
| `<fil>_dloops.tsv.gz` | one row per D-loop: times, size, mismatches, bin, donor |
| `<fil>_summary_stats.tsv.gz` | one row per cell: first-event times, counts |

Contacts per bin and occupancy are recorded every `capture_every_min`; the other arrays and the event
times are in steps of `dt`.

## Clusters

`bash/` holds the scripts used on three clusters (Slurm). They are examples: paths, accounts and
environment names are those of the author; adapt them. How the work is split, and how to run on CC-IN2P3:
[parallel.md](parallel.md).

| Folder | Cluster | Typical script |
|---|---|---|
| `bash/MPI_RUN.sh` | a workstation | one yaml, `-P cells` |
| `bash/psmn/` | PSMN (ENS de Lyon) | one yaml, `-P datasets` |
| `bash/in2p3/` | CC-IN2P3 | job arrays: factorial parts, qmc shards |
| `bash/ifb/` | IFB | job arrays: qmc shards |

After a sharded run: `sherpa extract -b OUT/STUDY`, then `sherpa merge -o OUT/STUDY_merged -b OUT/STUDY`,
then `importance` and `calibrate` on `STUDY_merged`.
