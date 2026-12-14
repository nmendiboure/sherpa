# Parallel runs on one machine

One cell takes about 0.3 s on one core: the 6,000 cells of the reference run take half an hour on
one core, 3 minutes on 14. `run`, `scan` and `grid` spread the cells over every core of one
machine. A study too large for one machine is cut into jobs, one machine each: see
[cluster.md](cluster.md).

## Cores and workers

| Word | What it is |
|---|---|
| core | a physical computing unit of the CPU |
| hyperthread | a second lane on the same core, sharing its computing units: not twice as fast |
| worker | a process of the pool, one cell at a time |
| node | one machine of a cluster |

Two workers on the two hyperthreads of one core get in each other's way: on a 14-core laptop, 20
workers ran 25 % slower than 14. So the default is **one worker per physical core** (`lscpu`:
`Core(s) per socket`).

| Option | Meaning |
|---|---|
| `-w N` | N workers |
| `--hyperthreads` | count the hyperthreads too |
| `-w 1` | everything in the main process, in order: for a debugger and `sherpa profile` |

## How the pool works

One Python process reads the yaml, builds the parameter sets, the genome and the filament, then
starts a pool of workers
([`concurrent.futures.ProcessPoolExecutor`](https://docs.python.org/3/library/concurrent.futures.html)).
No MPI.

- **One queue.** Every cell of every parameter set is one task. A free worker takes the next one,
  so one set of 10,000 cells and 4,000 sets of 300 keep the cores busy alike.
- **In order, a few at a time.** The cells of set 0 go first, then set 1, with 4 tasks per worker
  waiting at most. A scan of 16,384 sets never holds its 100 million tasks in memory, each set ends
  as early as it can, and a killed job leaves its finished sets in `completed_datasets.tsv`.
- **Pooling on the fly.** When the last cell of a set returns, its pooling (`-A`) and archiving
  (`-C`) run on the pool as one more task, while the others keep simulating.
- **Shared memory.** On Linux the workers are forked and share the genome and the kmerus: the main
  process takes about 1 GB at 5 kb, each worker 0.1 to 0.4 GB more. On macOS each worker has a copy.
- **One thread per worker**, so that NumPy threads do not fight over the cores.
- **Same results.** A cell's seed depends on `seed_zero`, the uid and the cell number only: the
  records are the same with 1 or 50 workers.
- **Failures stay local.** A cell that raises fails its set only. A worker killed for lack of memory
  fails the sets it held, the pool restarts, the rest goes on (three broken pools stop the run). The
  run then ends with status 1 and names the failed uids; `-E <batch>/completed_datasets.tsv` reruns
  them.

**Why not MPI any more.** Version 1.0 used MPI, but its jobs only ever ran on one node. On the same
inputs, with byte-identical records:

| Case (S288c-Lys2, 5 kb) | MPI | Pool | Memory, MPI → pool |
|---|---|---|---|
| 9 parameter sets × 40 cells, 9 processes | 43.8 s | 29.5 s | 5.5 → 3.5 GB |
| 1 parameter set × 280 cells, 14 processes | 24.3 s | 14.5 s | 4.9 → 1.5 GB |

## On a workstation

```bash
bash bash/run_local.sh config/run/Can1_LY.yaml
```

The folder of the yaml picks the command, its name the genome; the kmerus is built the first time.
Outputs go to `outputs/<command>/<yaml name>/`. See [bash/README.md](../bash/README.md) for the
options, and [usage.md](usage.md) for the `sherpa` commands themselves.
