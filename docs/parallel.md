# Parallel runs: a process pool, a workstation, a cluster

One cell takes about 0.3 s on one core. The 6,000 cells of the reference run take half an hour on
one core; a calibration design (thousands of parameter sets) would take months. `sherpa run` and
`sherpa scan`
therefore spreads the cells over every core of a machine, and a study too large for one machine is
cut into independent jobs, one machine each.

## 1. Cores, threads, processes

| Word | What it is |
|---|---|
| core | a physical computing unit of the CPU: it runs one program at full speed |
| hyperthread | a second "virtual" lane on the same core; the two share the core's computing units, so they are not twice as fast |
| process | a running program with its own memory; here, the main process and its **workers** |
| node | one machine of a cluster: tens of cores, its own memory and local disk |

SHERPA spends its time computing and jumping around the kmerus in memory. Two workers on the two
hyperthreads of one core get in each other's way: on a 14-core laptop, 20 workers ran 25 % slower
than 14. Count **one worker per physical core**, which is the default (`lscpu` shows
`Core(s) per socket` and `Thread(s) per core`).

## 2. How `sherpa run` and `sherpa scan` use the cores

`run` (the parameter set of a yaml) and `scan` (a design of many) share one engine. It is one
Python process: it reads the yaml, builds the list of parameter sets, the genome and the
filament, then starts a pool of worker processes
([`concurrent.futures.ProcessPoolExecutor`](https://docs.python.org/3/library/concurrent.futures.html)).
No MPI, no `mpiexec`.

- **One queue.** Every cell of every parameter set is one task of a single queue. Workers take the
  next task as soon as they are free, so one set of 10,000 cells and 4,000 sets of 300 keep every
  core busy alike.
- **In order, a few at a time.** The queue hands out the cells of set 0, then those of set 1, and
  so on, with only 4 tasks per worker waiting at any time. A scan of 16,384 sets of 6,000 cells
  never holds its 100 million tasks in memory, each set ends as early as it can, and a killed job
  leaves its finished sets in `completed_datasets.tsv`.
- **Pooling on the fly.** When the last cell of a set comes back, its pooling (`-A`), cleaning and
  archiving (`-C`) go on the same pool as one more task, while the other workers keep simulating.
- **Shared memory.** On Linux the workers are forked: they share the genome, the kmerus and the
  filament with the main process instead of holding a copy each. The main process takes about
  1 GB at 5 kb, and each worker adds 0.1 to 0.4 GB. On macOS each worker gets its own copy.
- **One thread per worker.** NumPy could otherwise start one thread per CPU inside every worker,
  and the workers would fight over the cores.
- **Same results.** A cell's seed depends on `seed_zero`, the uid and the cell number only, never on
  the worker: the records are the same with 1 or 50 workers.
- **Failures stay local.** A cell that raises fails its parameter set only; a worker killed for lack
  of memory fails the sets it was holding, the pool is restarted, and the rest goes on. After three
  broken pools the run stops. The run ends with status 1 and names the failed uids, which
  `-E <batch>/completed_datasets.tsv` reruns.

`-w N` sets the number of workers, `--hyperthreads` counts the hyperthreads too, and `-w 1` runs
everything in the main process, in order: what a debugger and `sherpa profile` need.

**Why not MPI any more.** Version 1.0 used MPI, but the cluster jobs only ever ran on one node,
where Python can start processes by itself. The pool is simpler and faster, on the same inputs and
with byte-identical records:

| Case (S288c-Lys2, 5 kb) | MPI | Pool | Memory, MPI → pool |
|---|---|---|---|
| 9 parameter sets × 40 cells, 9 processes | 43.8 s | 29.5 s | 5.5 → 3.5 GB |
| 1 parameter set × 280 cells, 14 processes | 24.3 s | 14.5 s | 4.9 → 1.5 GB |

The gain comes from the single queue (better balance), from pooling while others compute, and from
the MPI ranks that waited at 100 % CPU while rank 0 was pooling.

## 3. On a workstation

```bash
sherpa run -f resources/genomes/S288c-Lys2.fa -k resources/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw -y yaml/Lys2_LY.yaml -o outputs -N Lys2_LY -A
```

Every physical core by default: the 6,000 cells take about 3 min on 14 cores.
[bash/run_local.sh](../bash/run_local.sh) does the same and builds the kmerus first if it is
missing:

```bash
bash bash/run_local.sh yaml/variants/Can1_LY.yaml S288c-Can1
```

## 4. On a cluster

### One job, one node

A Slurm job asks for one task and N cores, and gives them all to `sherpa run` or `sherpa scan`:

```bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=52
#SBATCH --hint=nomultithread       # one core per CPU: no hyperthreads
...
python3 -m sherpa run ... -w "$SLURM_CPUS_PER_TASK" -A -C -T "$TMPDIR/sherpa_$SLURM_JOB_ID"
```

`-T` writes each parameter set on the node's local disk, archives it as `<uid>.tar` and moves it
to `-o`: a study is then a few thousand files on the shared storage instead of millions.

### HTC or HPC (CC-IN2P3)

CC-IN2P3 has two CPU platforms, each a Slurm partition ([documentation](https://doc.cc.in2p3.fr/),
Computing → Slurm, checked in December 2026):

| | HTC (`--partition=htc`, the default) | HPC (`--partition=hpc`) |
|---|---|---|
| meant for | many independent jobs | one parallel job over several nodes (MPI over InfiniBand) |
| size | most of the capacity (hundreds of nodes) | a few nodes |
| one job | one node at most: ~64 cores, at most 150 GB | may span several nodes |
| wall time | 7 days | 7 days |

**Use HTC.** SHERPA needs one node per job and nothing more, and HTC almost always has a free node;
HPC has few nodes and a longer queue. The same holds for the other clusters: ask for whole nodes,
never for several nodes in one job.

### Cutting a study into jobs

A study is a list of independent parameter sets, so it can be cut into jobs that never talk to each
other. Slurm runs them as a **job array** (`sbatch --array=0-7`); each job reads its index from
`$SLURM_ARRAY_TASK_ID` and runs its part. Every job reads the same YAML and options.

**Factorial grid: `--part-id P --n-parts M`.** Part P runs sets P, P + M, P + 2M… of the grid.
Interleaving gives every part cheap and costly corners alike, and the parts together are exactly
the grid. `-B` must cover the full grid, not one part.

**QMC design: `--shard-id K --n-shards S`.** A QMC design reads its parameter sets along a Sobol
sequence: a fixed, ordered list of points that covers the space evenly, the same for a given YAML.
Each point is snapped onto the YAML grids, and several can land on the same grid point, so a shard
reads more points than it keeps.

| Word | Meaning |
|---|---|
| budget `-B` | parameter sets kept by one shard |
| stride | Sobol points read by one shard: `next_pow2(3 × budget)` by default, a power of 2 because Sobol blocks are balanced only on powers of 2 |
| shard K | reads points `[c + K × stride, c + (K+1) × stride)` and keeps the first `budget` distinct grid points |
| study | S shards: the block `[c, c + S × stride)`, `c` = `-c` (0 by default) |

To extend a finished study, give the new one the next block: `-c` = old `-c` + S × stride, the same
YAML and the same stride. `submit_qmc.sh` prints that value. Shards do not check each other for
duplicates.

**After all jobs**, gather them into one batch, then analyse it:

```bash
sherpa extract -b OUT/X_LY
```

```bash
sherpa merge -o OUT/X_LY_merged -b OUT/X_LY
```

```bash
sherpa calibrate -b OUT/X_LY_merged -n DLC_JS --dlc "resources/dlc/DLC_WT_LYS2_only_2kb(LY)_JS.tsv"
```

`extract` and `merge` find every `shard_*/` or `part_*/` folder under `-b`, at any depth.

### Ready-made scripts

[bash/](../bash/README.md) has one folder per cluster (CC-IN2P3, IFB, PSMN), all built the same
way: a block to edit once (clone, output storage, conda), then the run. The submit scripts take the
YAML as first argument:

```bash
bash/in2p3/submit_qmc.sh yaml/X/Lys2_LY_X1000.yaml X_LY 8 500 4
```

```bash
bash/in2p3/submit_factorial.sh yaml/F/Lys2_LY__k_on__k_off1.yaml F_kon_koff1 4 52
```
