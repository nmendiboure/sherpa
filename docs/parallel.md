# Parallel runs: MPI, workstation, CC-IN2P3

One cell takes about 0.4 s on one core, so a reference run (5000 cells) takes about half an hour
on one core, and a calibration design (thousands of parameter sets) months. SHERPA spreads that work over
many cores with MPI. This page explains how in four parts: the vocabulary, the two ways to split the
work, a workstation run, and a cluster run on CC-IN2P3.

## 1. Cores, threads, processes

| Word | What it is |
|---|---|
| core | a physical computing unit of the CPU: it runs one program at full speed |
| thread (hyper-thread) | a second "virtual" lane on the same core. Two threads share the same computing units, so they are not twice as fast |
| process | a running program with its own memory. Under MPI each process is a *rank* (0, 1, 2…) |
| node | one machine of a cluster: one or two CPUs, tens of cores, its own memory and local disk |

A SHERPA simulation spends its time computing, never waiting for a disk or a network. Two processes
on the two threads of the same core share that core's computing units, so they run about as fast as one.
Count **one process per physical core**, not per thread: `lscpu` shows `Core(s) per socket`
and `Thread(s) per core`. This is also why the cluster scripts set `OMP_NUM_THREADS=1`: otherwise
NumPy could start its own threads inside each process and the processes would fight over the cores.

### What MPI does in SHERPA

`mpiexec -n N sherpa run …` starts N copies of the same program. They do not share memory:
each loads the genome and the kmerus itself (about 0.5 GB per process measured on a workstation
with the 5 kb kmerus; the CC-IN2P3 scripts reserve 2 to 3 GB per process).

The ranks then play two roles:

- **rank 0, the master**, keeps the list of tasks and hands them out. It simulates nothing.
- **ranks 1 to N−1, the workers**, ask for a task, run it, then ask for the next one.

A worker that finishes early just takes another task. This keeps every worker busy even when some
tasks are much longer than others: a parameter set with a high `r_on` costs far more than one with a
low `r_on`. Note that `-n 4` gives 3 workers.

## 2. Two ways to split the work: `-P cells` or `-P datasets`

Under `mpiexec`, `-P` is required and decides what a *task* is.

| | `-P cells` | `-P datasets` |
|---|---|---|
| one task is | one cell | one parameter set, all its cells |
| use it for | one or a few parameter sets with many cells (reference runs, variants) | many parameter sets (factorial grids, qmc designs) |
| typical place | workstation | cluster |
| who writes the parameter set's folder and aggregates | rank 0, at the end | the worker that ran it, right away |
| `-T` (node-local disk) | one node only | yes, on one or several nodes |

Rule of thumb: with fewer parameter sets than workers, `datasets` leaves workers idle, so use `cells`.
With many more sets than workers, `datasets` is better: each worker aggregates its own sets while the
others keep simulating.

## 3. On a workstation

`bash/mpi_run.py` finds the `mpiexec` of the active environment and uses one process per physical
core by default:

```bash
python bash/mpi_run.py run -f G.fa -k KMERUS.npz -y yaml/Lys2_LY.yaml -o OUT -N Lys2_LY -A -P cells
```

```bash
python bash/mpi_run.py -n 8 run -f G.fa -k KMERUS.npz -y yaml/demo/X_Lys2_LY.yaml -o OUT -N X_LY -m qmc -B 12 -A -P datasets
```

The PyCharm and VS Code configurations "run reference (MPI)", "sweep (factorial)" and "design (QMC)" call
it this way. On a 14-core workstation, the 5000 cells of `yaml/variants/Can1_LY.yaml` run in about
40 s.

## 4. On CC-IN2P3

### HTC or HPC

CC-IN2P3 offers two CPU platforms, each a Slurm partition. Facts from the
[CC-IN2P3 documentation](https://doc.cc.in2p3.fr/) (Computing → Slurm), checked in December 2026:

| | HTC (`--partition=htc`, the default) | HPC (`--partition=hpc`) |
|---|---|---|
| meant for | many independent jobs | one parallel job over several nodes (MPI over InfiniBand) |
| size | most of the capacity (hundreds of nodes) | a reduced capacity (a few nodes) |
| one job | **one node at most**: ~64 cores, at most 150 GB of memory | may span several nodes |
| wall time | 7 days | 7 days |

The documentation does not compare the two on CPU age or cost per hour. In practice, HPC has
few nodes and many users want them, so a job may wait longer in the queue. HTC almost always
has a free node.

**Recommendation: HTC.** The only limit is one node per job. A study is a list of independent
parameter sets, so you can cut it into independent jobs, one node each, and merge their outputs
afterwards. Slurm runs all these jobs at once as a *job array* (`sbatch --array=0-7`), and each job
reads its own index from `$SLURM_ARRAY_TASK_ID`.

### Cutting a study into jobs

The cut is made by `sherpa run`. Every job reads the same YAML and the same options, but runs a
different part of the design, so the union of all jobs is exactly the full design.

**Factorial grid: `--part-id P --n-parts M`.** The grid's parameter sets are numbered 0, 1, 2…
Part P keeps sets P, P+M, P+2M… Interleaving gives every part a share of every region of the grid,
cheap corners and costly corners alike. The parts never overlap, nothing is lost, and nothing has to
be passed from one job to the next.

```bash
mpiexec -n 52 python3 main.py run -y yaml/F/Lys2_LY__r_on__r_off1.yaml -m factorial \
        --part-id $SLURM_ARRAY_TASK_ID --n-parts 4 -N F_r_on__r_off1/part_$SLURM_ARRAY_TASK_ID \
        -P datasets -A -C -T $TMPDIR  …
```

`-B` must be at least the size of the full grid (default 4000), not of one part.

**qmc design: `--shard-id K --n-shards S`.** A qmc design draws its parameter sets from a Sobol
sequence. This is a fixed, ordered list of points: point i is always the same for a given YAML
(`seed_zero` and the parameter ranges), and any first block of points covers the parameter space
evenly. Each drawn point is snapped onto the YAML's grids, and several points can land on the same
grid point. A run therefore reads more points than it keeps.

| Word | Meaning |
|---|---|
| budget `-B` | parameter sets kept by **one** shard |
| stride | Sobol points read by one shard: `next_pow2(3 × budget)` by default, a power of 2 because Sobol blocks are only balanced on powers of 2 |
| shard K | reads points `[c + K × stride, c + (K+1) × stride)` and keeps the first `budget` distinct grid points |
| study | S shards = the block `[c, c + S × stride)` of the sequence, `c` = `-c` (0 by default) |

All shards of a study must use the same YAML, budget and stride. Shards do not check each other
for duplicates.

To extend a finished study later, give the new study the next block: `-c` = the old study's
`-c` + S × stride, with the same YAML and stride (`submit_lys2_htc_qmc_array.sh` prints this value).
Shard K of the new study then starts at `c + K × stride`.

```bash
mpiexec -n 52 python3 main.py run -y yaml/X/Lys2_LY_X0100.yaml -m qmc -B 500 \
        --shard-id $SLURM_ARRAY_TASK_ID --n-shards 8 -N X_LY/shard_$SLURM_ARRAY_TASK_ID \
        -P datasets -A -C -T $TMPDIR  …
```

**After all jobs have finished**, gather the parts or shards into one batch, then analyse it:

```bash
sherpa extract -b OUT/X_LY
```

```bash
sherpa merge -o OUT/X_LY_merged -b OUT/X_LY
```

```bash
sherpa calibrate -b OUT/X_LY_merged -n DLC_JS --dlc "resources/dlc/DLC_WT_LYS2_only_2kb(LY)_JS.tsv"
```

`merge` finds every `part_*/` or `shard_*/` folder under `-b`, whatever its depth.

### Ready-made scripts

`bash/in2p3/` has one submit script per kind of study. Each submit script computes the job array and
calls the matching job script once per part or shard:

| Script | Submits |
|---|---|
| `submit_lys2_htc_F_array.sh YAML STUDY [N_PARTS] [NTASKS] [MAX_CONCURRENT]` | a factorial grid in N_PARTS jobs |
| `submit_lys2_htc_qmc_array.sh STUDY N_SHARDS BUDGET [MAX_CONCURRENT] [CURSOR_OFFSET] [STRIDE]` | a qmc study in N_SHARDS jobs; prints the `CURSOR_OFFSET` of the next study |
| `run_lys2_htc.sh` | one YAML on one HTC node |
| `run_lys2_hpc.sh` | one YAML over two HPC nodes |

Before a first use, edit in the job scripts:

- the paths under `/sps/…` and `/pbs/home/…`;
- the conda environment;
- `--ntasks`, `--mem` and `--time`.

The job scripts already include what a CC-IN2P3 job needs:

- `OMP_NUM_THREADS=1`;
- outputs written first to the node's local disk (`-T $TMPDIR`, which is erased when the job ends);
  each parameter set is archived as `<uid>.tar` and moved to `-o` on `/sps`;
- `-P datasets -A -C`.

Logs are written as `output_<job>_<index>.log` and `error_<job>_<index>.log` in the folder where
`sbatch` was run.
