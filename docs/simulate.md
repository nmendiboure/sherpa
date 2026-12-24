# Running simulations

From the yaml to the results, on a laptop or on a cluster.

## 1. Choose the command

| I want to… | Command | Yaml folder |
|---|---|---|
| simulate one parameter set | `sherpa run` | `config/run/` |
| test **every combination** of one or two parameters | `sherpa grid` | `config/grid/` |
| explore **many parameters** at once | `sherpa scan` | `config/scan/` |

In a grid, you choose the values. In a scan, you give the range, and sherpa places the values
([parameters.md](parameters.md#scan)):

| Command | In the yaml | Parameter sets simulated |
|---|---|---|
| `grid` | `k_on: [0.6, 1.2, 2.4]`<br>`k_off1: [0.35, 0.7, 1.4]` | 9: all the combinations |
| `scan` | `k_on: [0.05, 3, log]`<br>`k_off1: [0.04, 3, log]` | `points` of the yaml, spread evenly over the ranges |

A scan covers many parameters with a few thousand sets, where a grid would need billions.

## 2. Run on your machine

The simplest way. The script finds the command and the genome from the yaml:

```bash
bash bash/run_local.sh config/run/Lys2_LY.yaml
```

Try a scan quickly, with 16 sets of 50 cells:

```bash
NAME=quick POINTS=16 EXTRA="-n 50" bash bash/run_local.sh config/scan/Lys2_LY.yaml
```

Results go to `outputs/<command>/<yaml name>/`, or `outputs/<command>/<NAME>/`.

If a run is interrupted or a set fails, launch the same command again: it runs only what is missing.
**One folder is one study**: if the yaml, the genome or the bins changed, sherpa stops and says what
differs. Give the new one, or a quick try, its own `NAME`. Only two things may change:

- `points` and `block` in `scan:`, to extend a study with `block: 1`
- the figures: `format`, `traj` and `list` in `plots:`

### The same with `sherpa`

Index the genome, once per genome:

```bash
sherpa kmerize -f resources/genomes/S288c-Lys2.fa -m resources/hicmap/AD265_AD266_S288c_1kb.mcool -o resources/kmerus
```

Bins of 5 kb by default; `--binning 10kb` for others.

Then simulate:

```bash
sherpa run -f resources/genomes/S288c-Lys2.fa -k resources/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw -y config/run/Lys2_LY.yaml -o outputs/run -N Lys2_LY -A
```

Replace `run` by `grid` or `scan`, with a yaml of the matching folder.

| Option | Role |
|---|---|
| `-N NAME` | name of the output folder |
| `-A` | pool the cells and draw the figures |
| `-n N` | N cells instead of `n_cells`, for a quick try |
| `-w N` | N cores instead of all |
| `-C` | archive each result as `.tar` |
| `-K` | also write the files of each cell, and keep every record |
| `-p N` | scan only: N sets instead of the yaml's `points` |
| `--job 3/8` | grid and scan: cut the study into 8 shards, run the third ([on a cluster](#3-run-on-a-cluster), `submit.sh` does it) |

`sherpa run -h` lists them all.

### Cores

Cells are independent, so they run in parallel: one cell per core. By default `sherpa` uses every
physical core. The reference run (6,000 cells) takes about 20 s on 8 cores, figures included.

### Progress

In a terminal, `run`, `importance`, `calibrate` and `extract` show a bar, one colour per step. In a file,
such as the log of a cluster, they write lines instead. `grid`, `scan` and `-w 1` always write lines. In
PyCharm, a launcher needs *Emulate terminal in output console*: those of `.run/` have it.

## 3. Run on a cluster

A large scan or grid is cut in shards: **a shard is one part of the study, run by one node of the
cluster**, on all its cores.

### Prepare, once

On the login node (the jobs have no internet):

1. Install SHERPA and unpack the resources, as in the [README](../README.md). uv needs no
   administrator rights. If your home is small, set `UV_CACHE_DIR` to a larger storage before.
2. Index the genome, from the `sherpa` folder with `.venv` activated. For the yamls `Lys2_*`:

   ```bash
   sherpa kmerize -f resources/genomes/S288c-Lys2.fa -m resources/hicmap/AD265_AD266_S288c_1kb.mcool -o resources/kmerus
   ```

3. Copy the settings of the cluster, then edit the copy:

   ```bash
   cp bash/site.example.sh bash/site.sh
   ```

| Line of `bash/site.sh` | Role |
|---|---|
| `CLUSTER` | the cluster: `in2p3/run_htc.sh` (default), `in2p3/run_hpc.sh`, `ifb/run.sh` or `psmn/run.sh` |
| `OUTDIR` | where the results go: a large storage |
| `SBATCH_ACCOUNT` | Slurm account, if the cluster needs one (IFB) |

The time limit, the cores and the memory of a node are at the top of the script, for example
`bash/in2p3/run_htc.sh`. Check the time limit: it is only 10 minutes in `psmn/run.sh`.

### Run

A scan and a grid are submitted the same way; only the yaml changes. From the `sherpa` folder:

```bash
bash bash/submit.sh config/scan/Lys2_LY.yaml 8 pilot
```

| Step | Command |
|---|---|
| 1. Pilot: only the first of N shards, to check that all works and get the time | `bash bash/submit.sh <yaml> <N> pilot` |
| 2. Follow the jobs | `squeue -u $USER` |
| 3. Once the pilot has ended, start the whole study. Its sets are kept | `bash bash/submit.sh <yaml> <N>` |
| 4. Once all the shards have ended, unpack them | `sherpa extract -b <OUTDIR>/<command>/<yaml name>` |
| 5. Merge them into one folder | `sherpa merge -o <OUTDIR>/<command>/<yaml name>_merged -b <OUTDIR>/<command>/<yaml name>` |

`<command>` is `scan` or `grid`. Step 3 prints the commands of steps 4 and 5 with the right paths.
The merged folder is ready for [analysis.md](analysis.md).

A `config/run/` yaml is one job: give no number, and no `pilot`.

**Choose N.** For a scan, a power of 2: with 8, the 8,192 sets of `Lys2_LY` become 8 shards of
1,024 sets. For a grid, any number up to the number of combinations. The pilot takes about as long
as each shard of the whole study: if it comes close to the time limit, take a larger N.

For a quick pilot, take a large N, then a smaller one for the whole study. From 64 to 8, for
example, each shard takes 8 times longer than the pilot. Keep the second N a divisor of the first:
the sets of the pilot are then reused.

**In the folder of the study**, `<OUTDIR>/scan/Lys2_LY/`:

| File | Content |
|---|---|
| `logs/` | one log per shard: progress, errors |
| `job_1/`, `job_2/`… | the results of each shard: `<uid>.tar`, one per parameter set |

**If something goes wrong:**

| Problem | What to do |
|---|---|
| A shard failed or ran out of time | read its log, then submit the same command again: only the missing sets run |
| Shards run out of time again and again | submit again until all is done, or raise `--time` at the top of the Slurm script |
| More sets wanted in a scan | `block: 1` in the yaml, submit again: the results go to `<yaml name>_block1/` |
| sherpa says that the yaml, the genome or the bins changed | take a new name: `NAME=<name> bash bash/submit.sh …` |
| Stop everything | `scancel <job>`: the number is shown at submission and by `squeue` |

> Wait until no job of the study is left in `squeue` before submitting it again: two at once would
> write in the same files.

## 4. Read the results

```
outputs/run/Lys2_LY/
  config.yaml                 the yaml, and what it was made with: version, genome, map, bins
  parameters_space.tsv        the parameter sets
  completed_datasets.tsv      those that are finished
  <uid>/                      one folder per parameter set
    plots/                    the figures
    records/aggregated/       the numbers behind them
```

The cells run in batches of up to 50. What stays in `records/` depends on the options:

| Options | `batches/`: one file per batch | `trajectories/`, `statistics/`: files of each cell | `aggregated/` |
|---|---|---|---|
| `-A` | removed once aggregated | – | yes |
| `-A -K` | yes | yes | yes |
| none | yes | – | – |
| `-K` | yes | yes | – |

`sherpa aggregate -s <uid folder>` reads `batches/` only: it aggregates a simulation run without `-A`,
or draws its figures again after `-A -K`.

The `uid` is the identifier of a parameter set: same parameters, same uid, in any command. It leaves
out `n_cells`, `seed_zero` and `dump_every`, and does not know the filament, the donors, the genome
or the bins. These are in `config.yaml`, which sherpa compares before it puts simulations together:

| Command | Must be the same | May differ |
|---|---|---|
| the same `NAME` again | everything | `points` and `block`, the figures |
| `merge` | everything but the parameters of the uid | those parameters |
| `combine` | version, map, bins, k-mer size, `scan: values` | filament, donors, genome, `n_cells` |
| `compare` | the donor and the data; it only warns about the rest | |

`config.yaml` can be given to `-y`: with the same genome and kmerus, it gives the same results again.

| File in `records/aggregated/` | Content |
|---|---|
| `*_dlc_crosslinked_aggr.npz` | DLC, one curve per crosslink distance |
| `*_ecdf_aggr.npz` | fraction of the cells with a first pairing, D-loop, extension; `LYS2_t_1st_dext` is the DLE |
| `*_4c_profiles_aggr.npz` | 4C profiles |
| `*_dloops.tsv.gz` | one row per D-loop: position, size, times |
| `*_summary_stats.tsv.gz` | one column per cell: counts of the events, first times |

**Times.** In the tables they are in **seconds** after the start, exact to a step `dt`. The curves
have one point every `dump_every`: point `i` is at `i × dump_every` seconds, the last one at `n_hours`.

| Column of `*_dloops.tsv.gz` | Meaning |
|---|---|
| `donor`, `bin` | donor (`H`: elsewhere), bin of the genome |
| `size`, `tail_3p` | paired nt, free nt on the 3′ side |
| `t_microhomology` | the fragment pairs |
| `t_creation` | it becomes a D-loop |
| `t_clip` | its 3′ flap is cut; empty if it never is |
| `t_dext` | it is extended; empty if it never is |
| `t_disruption` | it is reversed; empty if it never is |
| `period` | how long it lasted, until one of the last two or the end of the search |

## 5. Write your own yaml

Copy the closest file of `config/` and name it `<donors>_<filament>.yaml`. For a grid, add the
varied parameters: `<donors>_<filament>__<parameter>.yaml`.

The donors give the genome: `Lys2-Can1_LY.yaml` uses `S288c-Lys2-Can1.fa`.

| Filament | Length | What it is |
|---|---|---|
| `LY` | 2,069 nt | reference, homologous to LYS2 |
| `L`, `L500` | 1,045 and 500 nt | start of LY |
| `Ty1LTR-LY` | 2,469 nt | LY with a Ty1 LTR on its 5′ side |
| `LY<B>x<n>` | 2,105 to 3,305 nt | LY cut into n blocks of B nt |
| `L2R` | 1,321 nt | LEU2 filament of Lee et al. 2016 |

Their sequences are in [filaments-sequences.yaml](../resources/filaments-sequences.yaml). Every key
of the yaml is explained in [parameters.md](parameters.md).
