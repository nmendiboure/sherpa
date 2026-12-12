# bash — running SHERPA locally and on clusters

## How the parallelism works

`sherpa run` is one Python process. It reads the yaml, builds the design (the list of parameter sets),
the genome and the filament, then starts a pool of worker processes. Every cell of every parameter set
is one task of a single queue, so the workers stay busy whatever the design: one set of 10,000 cells or
4,000 sets of 300. When the last cell of a set is back, its aggregation, pruning and archiving go on
the same pool. A cell's seed depends on `seed_zero`, the uid and the cell number only: the records
are the same whatever the number of workers.

`-w N` sets the number of workers. By default it is one per physical core this process may use (its
CPU affinity, which Slurm sets to the job's allocation). Hyperthreads are not counted:
on a 14-core laptop with 6 hyperthreaded cores, 20 workers ran 25 % slower than 14. `--hyperthreads`
counts them anyway, and `-w 1` runs everything in the main process, for a debugger.

On Linux the workers are forked, so they share the genome, the kmerus and the filament with the main
process instead of holding a copy each. The main process takes about 1 GB at 5 kb, and each worker
adds 0.1 to 0.4 GB (measured on S288c-Lys2: 14 workers, 1.5 GB in all). The `--mem` of the scripts
below were sized for MPI, at about 1 GB per rank: they are now generous, and can be lowered once a
job's peak is known (`sacct -j JOBID -o MaxRSS`).

`-T $TMPDIR` writes each set on the node's local disk, archives it and moves it to `-o` at the end. `-C`
turns each `<uid>/` into a `<uid>.tar`, so a study is a few thousand files instead of millions.

A cell that raises fails its parameter set only, and a worker killed (out of memory) fails the sets
it held; the other sets run on. After three killed pools the run stops. The job then ends with
status 1, so Slurm and the `if [ $? -ne 0 ]` of the scripts see it as failed, and the log names the
failed uids. Those sets are neither aggregated nor written to `completed_datasets.tsv` (their records
are kept, archived with `-T`): run the same command again with `-E <batch>/completed_datasets.tsv` and
a new `-N` to redo only them, then `merge` both batches.

One job runs on one node. To use several nodes, split the study into a Slurm array: `--shard-id` (QMC)
or `--part-id` (factorial), as the submit scripts below do.

## Local

[run_local.sh](run_local.sh): uncomment one `FASTA`, one `BINNING`, the matching `KMERUS` and one `YAML`,
then:

```bash
bash bash/run_local.sh
```

It runs `sherpa run -A -K` on every physical core (set `WORKERS` to choose).

## Clusters (Slurm)

Each script asks for one task and `--cpus-per-task` cores with `--hint=nomultithread` (one core per
CPU), and passes `-w "${SLURM_CPUS_PER_TASK}"`.

| Cluster | Scripts | Notes |
|---|---|---|
| CC-IN2P3 (`htc`, `hpc`) | `in2p3/submit_lys2_htc_qmc_array.sh` → `run_lys2_htc_qmc_shard.sh` | sharded QMC study, one node (52 cores, 150 GB) per shard |
| | `in2p3/submit_lys2_htc_F_array.sh` → `run_lys2_htc_F_part.sh` | factorial grid cut into parts, one node per part |
| IFB core (`fast`, account `genomatch2`) | `ifb/submit_qmc.sh` → `run_qmc_shard.sh` | same QMC layout, 54 cores, 120 GB; 300-CPU cap per user |
| PSMN (`Cascade`) | `psmn/run_lys2_s.sh` | single job |

`ifb/run_lys2.sh`, `in2p3/run_lys2_hpc.sh` and `psmn/run_lys2_s.sh` used to spread MPI ranks over two
nodes: they now ask for one node with half the cores. Split the study to use more.

Paths (`FASTA`, `KMERUS`, `YAML`, `OUTDIR`, conda root) are hard-coded at the top of each
script. Set `YAML` before submitting: every run script still names a yaml that is no longer in `yaml/`
(`Lys2_LY_X0100.yaml`, `Lys2-LY-X1.yaml`, `Lys2-LY__r_on__r_off1.yaml`, ...). The factorial wrapper
takes the yaml as its first argument.

The kmerus must exist on the cluster: build it there with `sherpa kmerize` (a few seconds) or copy the
folder with `rsync -a`.

### QMC study (calibration batches, `yaml/X/`)

```bash
./bash/in2p3/submit_lys2_htc_qmc_array.sh STUDY N_SHARDS BUDGET_PER_SHARD [MAX_CONCURRENT] [CURSOR_OFFSET] [STRIDE]
```

The design is the scrambled Sobol sequence fixed by the yaml (`seed_zero`, number of swept parameters).
Each shard takes a block of `stride` points, a power of 2, by default `next_pow2(3 × budget)`, and keeps
the first `budget` distinct grid points. To extend a study with the same sequence, pass the
`CURSOR_OFFSET` printed by the previous submission (`previous offset + N_SHARDS × stride`), the same
stride and an identical `parameters` block.

### Factorial grid (mechanistic grids, `yaml/F/`)

```bash
./bash/in2p3/submit_lys2_htc_F_array.sh yaml/F/Lys2_LY__r_on__r_off1.yaml STUDY [N_PARTS] [NCPUS] [MAX_CONCURRENT]
```

The grid is the product of the yaml lists, cut into `N_PARTS` interleaved slices (`--part-id`,
`--n-parts`). The union of the parts is exactly the full grid.

### After the jobs

```bash
sherpa extract -b OUTDIR/STUDY --workers 16
```

```bash
sherpa merge -o OUTDIR/STUDY_merged -b OUTDIR/STUDY
```

`extract` unpacks every `<uid>.tar` (and deletes it unless `--keep-tar`). `merge` finds the shards or
parts at any depth and writes one `completed_datasets.tsv` plus a `manifest.tsv` pointing at each
simulation, without moving it. The merged folder is what `importance` and `calibrate -b` read.

## Hi-C rebinning

`hicstuff_rebin_sparse` rebins the raw AD265-266 pairs (`test_data/AD265_266_graal.7z`) with hicstuff.
It is only needed to rebuild a Hi-C map; the `.mcool` in `test_data` already has the usual resolutions.
