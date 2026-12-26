# Changelog

## 2.0.0

The same model, a new code: about 10 times faster, and nothing kept to read older results.
**Install again (`uv sync`), rebuild the kmerus, simulate again.**

### A compiled engine

The cells now run in numba: 1,200 cells of `Lys2_LY` take 4 s instead of 41 s on 8 cores. The model
and its parameters do not change.

- **Same seed, other cells.** The random numbers are not drawn in the same order: only the averages
  are the same.
- The first run compiles the engine (about 15 s), the next ones read it from the disk. The log gives
  the signature of the code.
- The files of each cell (`-K`, `*_track_traj_cell_*.npz`) keep only the contacts that are not 0:
  `bins_contacts` becomes `bins_contacts_at` (dump × number of bins + bin) and `bins_contacts_nt`.
- A worker runs its cells in batches of up to 50 and writes one file per batch, in `records/batches/`:
  the aggregation reads nothing else. The three files per cell are written with `-K` only; a run
  without `-A` wrote them too. A scan takes 30 % less time, the results are the same.
- The figures of a `run` with one parameter set, and of `sherpa aggregate`, are drawn on every core
  (on Linux). They do not change.
- The Python engine stays on the branch `dev`; the tests compare the new one with its averages.

How it works: [docs/development.md](docs/development.md).

### Installation

[uv](https://docs.astral.sh/uv/) replaces conda: `uv sync` installs Python and the versions of `uv.lock`
in `.venv/`. The dependencies are now in `pyproject.toml`; `requirements.txt` and
`environment.yml` are gone. The scripts of `bash/` activate `.venv`, on a machine as on a cluster.

### Commands

One option has the same name and the same meaning in every command.

| Before | Now |
|---|---|
| `run`, `grid`, `scan`, `profile`: `--outdir` | `--output` (`-o` does not change) |
| `kmerize -g`, `--genome` | `-f`, `--fasta` |
| `kmerize -b 5kb` | `--binning`, 5kb by default |
| `kmerize -k 8` | `--ksize`, 8 by default |
| `importance`, `calibrate`: `-t`, `--threads` | `-w`, `--workers`: one per physical core by default |
| `calibrate -n`, `combine -n` | `-N` |
| `calibrate -s` | `--stages` |
| `aggregate -f` | `--format` |
| `compare --p_point` | `--p-point` |
| `extract.sh`, written by `-C` | `sherpa extract` |
| `grid`, `scan`: `--job K/N`, folders `job_K` | `--shard K/N`, folders `shard_K`: a shard is a part of a study, a job belongs to Slurm |
| sweep scripts: `--out`, `--fmt`, `-t`, `-k` | `--output`, `--format`, `-w`, `--k-best` |

`compare` also follows the calibrations made on DLC alone, or on DLC and DLE: it looked for the set `all`,
which they do not have, and left the accepted ranges out of its figures. `--set` refuses an unknown set.

`run` has a progress bar, and so have all the long steps of `importance` and `calibrate`: one colour per
step, as wide as the terminal. In a file, they write lines: a bar left there each of its redraws.

The analyses refuse a batch still in `.tar`, and `merge` a batch already merged.

### On a cluster

| Before | Now |
|---|---|
| `bash/submit.sh JOB YAML [N] [AT_ONCE]` | `bash/submit.sh YAML [N_SHARDS] [pilot]`; `pilot` runs the first shard only |
| `JOB` in each command | `CLUSTER` in `bash/site.sh` |
| `ONLY=3`, to run a failed job again | the same command again: the finished sets are skipped |
| `AT_ONCE` | removed; the limit of 300 CPUs of IFB is still applied |
| `in2p3/run_hpc.sh`, one Slurm job of N nodes | removed: `in2p3/run_htc.sh`, one node per shard |

### The yaml

- A missing or an unknown parameter is refused.
- `strict_rates` and `force_seed` are removed.
- **Every value is checked, and none is adjusted** ([docs/parameters.md](docs/parameters.md)). `l_commit: 15.7`
  was cut to 15, `rdh54_blocks_elongation: ture` was read as false, `k_on: -1` and `n_cells: 0` were
  accepted. `1e-3` is read as a number. A value twice in a list is refused in `grid` and `scan`.
- The type and the limits of each parameter are in one table, `src/sherpa/parameters.py`.
- `hic_epsilon` and `kmer_spacing` take one value, not a list.
- An unknown key of `plots:` is refused too.

| Before | Now |
|---|---|
| `capture_every`, in steps, or `capture_every_min`, in min | `dump_every`, in s |
| `dlc_smoothing`, whole width in steps | `smoothing_dlc`, s on each side |
| `step_4c_hour` | `hours_4c`, right for any `n_hours` |
| `step_4c_smoothing`, in records | `smoothing_4c`, s on each side |
| `convolution_4c`, whole width in bins | `convolution_4c`, bp on each side |
| a fixed window in the figures of ratios | `smoothing_ratio`, s on each side |
| `calibrate --dlc-smoothing-k`, in steps, 20 by default | `--smoothing-dlc`, s on each side, 0 by default |

### Time

`dt` computes, `dump_every` records. Before, some curves had a point per step and others one every
2 or 4 min, and the times of the tables were numbers of steps.

- **`dt: 1` in every yaml**, instead of 2 s: closer to the exact rates, for a run hardly longer. The uid
  changes with it.
- **Every curve has the same points**: 0, `dump_every`, … `n_hours`, so 241 for 8 h and 120 s.
- **Every time of a table is in seconds**, exact to a step: `t_creation`, `period`, `t_1st_dloop`…
- `dump_every` must be a multiple of `dt`, and `n_hours` of `dump_every`: nothing is rounded.
- `*_dloops.tsv.gz` has `t_disruption`, and no more `time_to_dloop` (`t_creation - t_microhomology`).
  `period` is now `t_disruption` or `t_dext` less `t_creation`: one step shorter than before.
- `*_summary_stats.tsv.gz`: `n_time_intra`, `n_time_inter`, `n_time_at_dsb` become `time_intra`,
  `time_inter`, `time_at_dsb`; `n_contacts*`, a sum over the records, becomes `nt_in_contact*`, a mean.
  `avg_dloop_stay` becomes `avg_dloop_period`, as in the D-loops table. `<donor>_n_bp_total` is removed.
- `n_moves` counted one move too many in the cells whose search stops.
- Tables of the sweeps: `th__*`, the median times, are in hours.
- `*_mi_aggr.npz`: `mi_cell_steps` becomes `time_in_mi`, in s.
- The window of `convolution_4c` is centred, and no longer runs over the next chromosome.
- The saved DLC is never smoothed: `smoothing_dlc` only changes the figure.

### Ranges in the scans

- A scan gives the range of a parameter, not its values: `k_on: [0.05, 3, log]`, or `linear`.
  `values: 16` in `scan:` says how many, the same for all. Categories keep their list.
- The six yamls of `config/scan/` have the same bounds as before, with other values in between: their
  `uid` change. Before, a parameter had 9 to 24 values, which biased the importances by up to 15 %.
- `l_half` is read in log by the analyses (PCA, entropies, axes), as it is drawn. `tau_open` is drawn in
  linear, as it is read. The log axes of `main_effects.pdf` have their values written again.
- A list of numbers is refused in a scan, and the yaml of a scan in `run` and `grid`.

### Importance

- **13 metrics instead of 11**, that follow the search step by step ([docs/analysis.md](docs/analysis.md)).
  Five of the former ones asked the same question, whether `l_commit` is small: it had 42 % of the
  total influence. The DLC and the DLE, the measured quantities, are now among them.
- One name per metric, the same in the table and on the figures: `dloop_size`, "D-loop size".
  `metrics_table.tsv` has about 20 metrics instead of 189.
- A cell that never gets to the donor counts in the times. It was left out, so a set where few cells
  succeed could look fast.
- `doubling.tsv` and `doubling.pdf`: what doubling each parameter does to each metric. They replace
  `direction_matrix.pdf` and the Spearman correlation, which gave the direction without the size. It
  stays in `calibrate` (`fit_sensitivity`).
- In the tables, the column `target` is now `metric`: "target" is also the donor.
- `--explain` writes one PDF per metric, and also works when the rest is already computed.
- 3 times faster on 8 cores: they are spread over the metrics, not over the trees of one forest. The
  numbers do not depend on `-w`.

### Checks in the analyses

- `importance` and `calibrate` say when the results already there come from another number of
  simulations: a study extended with `block: 1` needs `--recompute`.
- `calibrate` refuses a curve whose `time_frac` is not a fraction of the simulated `n_hours`.
- `compare` refuses calibrations scored with other settings (`--sem`, `--smoothing-dlc`).
- `compare` no longer stops when a calibration accepts no set. Its figures on the summed score (`pca_*`,
  `joint_*`) work with any curves, not only with the four, and their legend gives the `--p-point` asked.
- `calibration.yaml` has changed: run `calibrate` again before `compare` or `combine`.
- One table where there were two: `fit_sensitivity_<donor>.tsv` has the 4C, `chi2_top_p.tsv` the summed score.
  `pca_summary.tsv` has the numbers of a whole batch.
- `sherpa aggregate` draws in the format of the yaml, unless `--format` is given.

### No figure or table twice

| Removed | Read instead |
|---|---|
| `importance_matrix.pdf` | `importance_composition.pdf`: same numbers, and the direction |
| `pareto_front_dlc_dle.pdf` | `acceptance_dlc_dle.pdf`: same points, now with the Pareto front |
| `fourc_profile_2h.pdf`, `_4h.pdf` | the first panel of `4c2h_best_fits_grid.pdf`, `4c4h_best_fits_grid.pdf` |
| `accepted_*.tsv`, one per set of curves | the columns `in_*` of `jointfit/pareto_<donor>.tsv`, which now has the parameters, and of `combined_scores.tsv` in `combine` |

### Figures

- **Every figure is in Arial**, the font that journals ask for, instead of Carlito. Where it is not
  installed (a cluster), sherpa takes the Liberation Sans that it ships: free, same widths, same layout.
  There is no font to install.
- The figures of the grids write their log axes 0.2, 0.5, 1: the values no longer overlap.

### One folder, one study

The `uid` only names the parameters of the model. With the same `-N`, another filament, `n_cells` or
`seed_zero` was taken for a study already finished, and nothing was simulated.

- **`config.yaml`** in every batch: the yaml, comments kept, and a block `made_with:` (version, genome,
  Hi-C map, bins, k-mer size). It replaces the copy under the name of the yaml.
- The same `-N` with anything else changed is **refused**, and the message names what differs. A
  refused yaml writes nothing. A batch of 1.x cannot be completed.
- `merge` and `combine` compare the same file: other bins, map or version are refused. `compare` warns.
- `merge` prefers the copy that is finished when a simulation is in two batches.
- `scan: block: 1` under the same `-N` keeps the first block in the tables.
- The `uid` of a set is the same in `run`, `grid` and `scan`, and for `2` or `2.0`. **The `uid` of a
  `sherpa run` without a list changes**, and so do its random numbers; not those of grids.
- One value only for `n_cells`, `seed_zero`, `dump_every`, `dt` and `n_hours`: a list is refused.
- Without `-N`, the folder is `<yaml>_<date>`.

### Removed

- Reading older results: folders `part_K`, `.tar.gz` archives, cells and calibrations of
  1.x. The module `analysis/compare/across.py`, which no command used.
- In a merged batch, `manifest.tsv` gives the folders relative to it: the batch and its shards can move
  together. Its column `job` is now `batch`.

### The Hi-C map

The Hi-C map was shifted, by up to 12 kb after the rDNA: it was built with the fragments of another
genome than the one the reads were aligned on. `AD265_AD266_S288c_1kb.mcool` replaces it.

LYS2 has almost no reads in this experiment. Its 4 bins of 1 kb (chr2:470-474 kb) are now estimated from
their neighbours: left as measured, LYS2 was found 3 times less than the DNA next to it, and never with
`--balanced`.

**Delete every kmerus built before: its name does not tell which map it comes from, and
`run_local.sh` would reuse it. Unpack the resources again, rebuild the kmerus, re-simulate.**

| Before | Now |
|---|---|
| `AD265_AD266_mcool.7z` | `AD265_AD266_S288c_1kb.7z` |
| `AD265_266_graal.7z` | `AD265_AD266_raw.7z`, with the right fragment list |
| `AD265_266_1kb.7z` | removed |
| – | `S288c_DSB_chr3_rDNA.7z`: the genome the reads were aligned on |
| `graal2cool.sh`, `hicstuff_rebin.sh`, extra `[hic]` | `scratch/hic_scripts/rebuild_hic.py` |

## 1.3.0

`koff2` has its own rate, `k_off2`, and no longer depends on `k_dext`:
`koff2 = k_off2 · 2^(−(L − l_ref)/l_half) · s_mm^m`. Sweeping `k_dext` now changes the probability
of extension, not only its pace.

- `k_off2` is new: 0.165 at 100 nt gives the same rates as before (`l_mid: 93`, `k_dext: 0.2`).
- `l_mid` is renamed `l_ref`: it is only the length `k_off2` refers to, fixed at 100 nt.
- `reject_stringency_S` is renamed `s_mm` (still S in the figures).

A yaml without one of these three keys is refused.

`grid` and `scan` are cut the same way, `--job 3/8`, written in `<NAME>/job_3`:

| Before | Now |
|---|---|
| `scan --shard-id 2 --n-shards 8`, `grid --part-id 2 --n-parts 8` | `--job 3/8`: jobs are counted from 1 |
| folders `shard_2`, `part_2` | `job_3`, created by `sherpa` |
| `-E completed_datasets.tsv` | the same command again: it runs only what is missing |
| `scan --block 1` | `scan: block: 1` in the yaml |
| `--hyperthreads`, `aggregate --savez` | removed |

## From 1.0 to 1.2.0

What changed between the model of the thesis chapter (tag `v1.0.0`, the B1–B4 calibration) and
1.2.0. The `v1.1.0*` tags are an intermediate step; their names appear in the middle column.

**Batches and kmerus from 1.0 or 1.1 are not read by 1.2.0: re-simulate them, rebuild the kmerus.**

### Parameters

| 1.0 | 1.1 | 1.2.0 | Change |
|---|---|---|---|
| `r_on` | `r_on` | `k_on` | renamed |
| `r_off1` | `r_off1` | `k_off1` | renamed |
| `r_dloop` | `r_dloop` | `k_dloop` | renamed |
| `r_dext` | `r_dext` | `k_dext` | renamed; now the only extension rate (flat, one step) |
| `r_jump1_max`, `r_jump2` | same | `k_jump1_max`, `k_jump2` | renamed |
| `t_cut_tau` | `t_cut_tau` | `tau_cut` | renamed |
| `r_resec` | `r_resec` | `v_resec` | renamed; now drives a moving front (see below) |
| `koff1_clip_nt`, `dloop_min_size` | `l_commit` | `l_commit` | two lengths merged into one |
| `r_off2` | `l_mid`, `l_half` | `l_mid`, `l_half` | flat koff2 replaced by a length-dependent koff2 |
| `joint_l_min`, `joint_hill_n` | – | – | removed with the Hill extension gate |
| `reject_stringency_S` | same | same | now multiplies koff2 per mismatch (was a gate on extension) |
| `dloop_mean_spacing` | `rdh54_per_kb` | `rdh54_per_kb` | spacing → density: 200 nt = 5 per kb; one map per cell |
| – | `rdh54_blocks_elongation` | same | new: an Rdh54 also stops fragment growth |
| – | `r_stop` | `k_stop` | new: the search ends after the first extension |
| – | – | `k_clip`, `l_flap` | new: internal joints need a 3′ flap clip first |
| `r_elong` | – | – | removed: elongation is instantaneous |
| `reset_sc_level` | `shed_frags`, `anchor_dloops` | `frags_on_move`, `dloops_on_move` | see the table below |
| `dt: 1` | `dt: 2` | `dt: 2` | reference time step, s |

What a move of the filament does:

| `reset_sc_level` (1.0) | `shed_frags`, `anchor_dloops` (1.1) | `frags_on_move`, `dloops_on_move` (1.2.0) |
|---|---|---|
| 0 | – | `keep`, `keep` |
| 1 | – | `drop`, `keep` |
| 2 | `true`, `false` | `drop`, `drop` |
| – | `false`, `true` | `keep`, `anchor` |
| – | `true`, `true` | `drop`, `anchor` |

1.1 could not keep the D-loops on a move. 1.2.0 refuses to drop the D-loops while keeping the
fragments (`false`, `false` in 1.1).

### Model

| 1.0 | 1.2.0 |
|---|---|
| all sites open at once, `L / v_resec` after the cut | a resection front exposes the tract from its 3′ end |
| elongation at `r_elong` = 300 nt/min | instantaneous jump to a wall fixed when the seed pairs |
| two lengths: koff1 plateau and D-loop minimum | one `l_commit` for both |
| exponential roadblock spacing | one Poisson map of Rdh54 per cell |
| flat koff2, extension gated by `Hill(L / L_1/2) · S^(−d)` | `koff2 = k_dext · 2^(−(L − l_mid)/l_half) · S^mm`, flat `k_dext` |
| every joint extends at the same pace | internal joints (3′ tail ≥ `l_flap`) are clipped first, at `k_clip` |
| the first extension ends the run | the search goes on, stopped after the first extension at `k_stop` |
| DLC = D-loop length / 500, capped at 1 | DLC = `1 − exp(−L / xc)` for several crosslink spacings xc |

With bins of 1 kb, the middle of a donor longer than two bins was counted as off-target: half of LYS2.
The cells do not change, only what is counted on the donor. Bins of 5 kb were right.

### Outputs

| 1.0 | 1.2.0 |
|---|---|
| `homologous_…`, `n_bp_homologous` | `ontarget_…`, `n_bp_ontarget` |
| `heterologous_…` | `offtarget_…` |
| `t_recombination` (per cell / per D-loop), `recombination_donor` | `t_1st_dext` / `t_dext`, `donor_1st_dext` |
| counter `n_recomb` | counter `n_kdext` |
| `<uid>.tar.gz` | `<uid>.tar` (`extract` still reads `.tar.gz`) |
| kmerus: one `.npz` | kmerus: a folder of `.npy` read by memory map (since 1.1) |

### Running

| 1.0 | 1.2.0 |
|---|---|
| `mpiexec -n N sherpa run … -P …` | `sherpa run … -w N` (a process pool on one node; default: one worker per physical core) |
| `sherpa run -m qmc`, `-B` (sets kept), `--stride` | `sherpa scan`: the Sobol points of the yaml (`scan: points:`, a power of 2, and `block:` to extend a study); `--job K/N` cuts them, N a power of 2 |
| `sherpa run -m factorial`, `-B` (cap on the grid) | `sherpa grid`: every combination, no cap |
| `sherpa run -m sequential` | `sherpa run`: the sets written in the yaml |
| – | `-n N` (`--cells`) on `run`, `scan`, `grid` and `profile`: N cells instead of the yaml's `n_cells`, same uid |
| Slurm: several tasks, possibly several nodes | Slurm: one `sherpa` per node, `--cpus-per-task=N`; more nodes = more jobs, as a job array or one job of N nodes (srun). A job of several nodes running one `sherpa` is refused |
| a failed job: `-E completed_datasets.tsv` and a new name | the same command again resumes the batch: the sets of its `completed_datasets.tsv` are skipped |
| docopt | argparse: same commands, `sherpa <command> -h` |
| `src/sherpa/classes/`, `main.py`, `commands.py`, `plot.py` | `cli/`, `model/`, `run/`, `records/`, `plots/` (see [development.md](docs/development.md)) |

After updating, reinstall with `pip install -e .`: the entry point moved to `sherpa.cli:main`.

### Repository

`v1.0.1` (branch `main`) already has `resources/`, `docs/` and the IDE configurations;
1.2.0 has the same layout, with its own scripts and configurations (no MPI).

| 1.0.0 | 1.2.0 |
|---|---|
| `test_data/`, unpacked by hand outside the repository | `resources/`, unpacked in place by `bash/unpack_resources.sh`; `genomes/`, `hicmap/`, `kmerus/` are ignored by git |
| one README holding everything | a short README, and `docs/`: model, usage, analysis, parallel, architecture |
| – | `.run/` (PyCharm) and `.vscode/launch.json`: every command, ready to run, paths relative to the project |
| `bash/MPI_RUN.sh`, `bash/*/run_lys2_*.sh`, `submit_lys2_htc_*_array.sh`, paths of one account in every script | `bash/run_local.sh` and `bash/submit.sh JOB YAML [N] [AT_ONCE]` for every cluster; `bash/<cluster>/run*.sh` hold only the Slurm resources; the paths of a machine in `bash/site.sh`, ignored by git |
| `yaml/`: the reference, `variants/`, `F/`, `X/` (`*_X1000.yaml`), `lee2016/` (`Can1DSB_L2R_*`) | `config/run/`, `config/scan/`, `config/grid/`: the folder is the command; every name is `<donors>_<filament>[__<param>...].yaml` (see [simulate.md](docs/simulate.md)) |
| grids `…__k_jump1__…`, `__mm_gap__`, `__S__`, `__S_stringency` | the yaml keys: `__k_jump1_max__`, `__mm_gap_rad51__`, `__reject_stringency_S` |
| filament `LY260X8` | `LY260x8` |
| `analysis/sweep/Lys2-LY__k_on__k_off1`, `Lys2-LY__jump`, `Lys2-L500-L-LY` | `Lys2_LY__k_on__k_off1`, `Lys2_LY__k_jump1_max`, `Lys2_L-L500-LY` |
