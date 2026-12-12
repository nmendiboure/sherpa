# bash — running SHERPA with MPI, locally and on clusters

## How the parallelism works

`sherpa run` is one MPI program. Rank 0 reads the yaml, builds the design (the list of parameter sets),
the genome and the filament, and broadcasts them. Then every rank simulates its share:

| `-P` | Split | Use it when |
|---|---|---|
| `cells` | the cells of each parameter set are shared by all ranks, one set after the other | a few parameter sets with many cells (a single configuration, a short `sequential` list) |
| `datasets` | each rank runs whole parameter sets, all their cells | a design of hundreds or thousands of sets (`qmc`, `factorial`) |

`-P` is required as soon as `mpiexec -n` > 1 (on a single process it is ignored). `-T $TMPDIR` writes each
set on the node's local disk, archives it and moves it to `-o` at the end (with `-P cells`, single node
only). `-C` turns each `<uid>/` into a `<uid>.tar`, so a
study is a few thousand files instead of millions.

One rank uses about 1 GB at 5 kb. Budget 2 to 3 GB per rank in `--mem`.

If a rank crashes, the others finish their work and the job ends with status 1, so Slurm and the
`if [ $? -ne 0 ]` of the scripts see it as failed. The log ends with the failed uids. Those
simulations are neither aggregated nor written to `completed_datasets.tsv` (their records are kept,
except with `-T` and `-P datasets`, where they stay on the node's scratch): run the same command
again with `-E <batch>/completed_datasets.tsv` and a new `-N` to redo only them, then `merge` both
batches.

## Local

[MPI_RUN.sh](MPI_RUN.sh): uncomment one `FASTA`, one `BINNING`, the matching `KMERUS` and one `YAML`, set
`CPU`, then:

```bash
bash bash/MPI_RUN.sh
```

It runs `mpiexec --bind-to core --map-by core -np $CPU` with `-P cells -A -K`.

## Clusters (Slurm)

| Cluster | Scripts | Notes |
|---|---|---|
| CC-IN2P3 (`htc`, `hpc`) | `in2p3/submit_lys2_htc_qmc_array.sh` → `run_lys2_htc_qmc_shard.sh` | sharded QMC study, one node (52 ranks, 150 GB) per shard |
| | `in2p3/submit_lys2_htc_F_array.sh` → `run_lys2_htc_F_part.sh` | factorial grid cut into parts, one node per part |
| IFB core (`fast`, account `genomatch2`) | `ifb/submit_qmc.sh` → `run_qmc_shard.sh` | same QMC layout, 54 ranks, 120 GB; 300-CPU cap per user |
| PSMN (`Cascade`) | `psmn/run_lys2_s.sh` | single job |
| all | `*/hello-world.sh` | checks that MPI starts on the allocation |

Paths (`FASTA`, `KMERUS`, `YAML`, `OUTDIR`, `MAINPY`, conda root) are hard-coded at the top of each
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
./bash/in2p3/submit_lys2_htc_F_array.sh yaml/F/Lys2_LY__r_on__r_off1.yaml STUDY [N_PARTS] [NTASKS] [MAX_CONCURRENT]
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
