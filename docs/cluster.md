# Running on a cluster (Slurm)

A scan or a grid is a list of independent parameter sets: it is cut into jobs that never talk to
each other, one node each. Inside a node, `sherpa` uses every core ([parallel.md](parallel.md)).
One script submits everything, [bash/submit.sh](../bash/submit.sh); the folder of the yaml says
what to submit.

| yaml | Submitted as | N |
|---|---|---|
| `config/run/` | one job | – |
| `config/scan/` | N shards: shard k reads points/N of the Sobol points of the yaml | a power of 2 |
| `config/grid/` | N parts: part p runs every N-th combination of the grid | any |

## Once per cluster

From a login node, in the folder that will hold the clone:

```bash
git clone https://github.com/nmendiboure/sherpa.git && cd sherpa
```

```bash
mamba env create -f environment.yml && mamba activate sherpa_env && pip install -e .
```

```bash
bash bash/unpack_resources.sh
```

```bash
sherpa kmerize -b 5kb -k 8 -g resources/genomes/S288c-Lys2.fa -m resources/hicmap/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool -o resources/kmerus
```

One kmerus per genome you will run (`S288c-Can1.fa` for `Can1_LY.yaml`...). Then write the paths
of this cluster in `bash/site.sh`, which git ignores:

```bash
cp bash/site.example.sh bash/site.sh
```

| Variable | Meaning |
|---|---|
| `OUTDIR` | where the outputs go, a large storage (default: `outputs/` in the clone) |
| `CONDA_ROOT`, `CONDA_ENV` | conda and the environment (default: `conda info --base`, `sherpa_env`) |
| `SBATCH_ACCOUNT` | the Slurm account, when the cluster asks for one (IFB: the project) |

## Submit

```bash
bash bash/submit.sh JOB YAML [N] [AT_ONCE]
```

`JOB` is the Slurm script of the cluster: the resources of one node. `AT_ONCE` keeps at most that
many jobs running together, so as not to take the whole cluster: 8 shards 4 at a time run in two
waves.

```bash
bash bash/submit.sh in2p3/run_htc.sh config/run/Lys2_LY.yaml
```

```bash
bash bash/submit.sh in2p3/run_htc.sh config/scan/Lys2_LY.yaml 8 4
```

```bash
bash bash/submit.sh in2p3/run_htc.sh config/grid/Lys2_LY__k_on__k_off1.yaml 4
```

Before anything waits in the queue, `submit.sh` checks the yaml, the genome, the kmerus and N, then
prints the plan:

```
sherpa scan, run_htc (in2p3)
  plan    8 shards x 1024 Sobol points = 8192 (block 0: points 0 to 8191)
  slurm   job array 0-7 of 0-7, 4 at a time
  outputs <OUTDIR>/scan/Lys2_LY/
```

Outputs and logs go to `OUTDIR/<command>/<yaml name>/`, one `shard_<k>/` or `part_<p>/` per job.

| Variable | Meaning |
|---|---|
| `NAME` | the study (default: the yaml's name) |
| `ONLY` | the shards or parts to submit: `3`, `0-1`, `2,5` |
| `EXTRA` | more options of `sherpa`: `EXTRA="-n 100"` for a quick try |

**A job failed or ran out of time?** Submit the same command again, with `ONLY` for the shards
concerned: each batch resumes, the sets already in its `completed_datasets.tsv` are skipped. The log
of a failed job names its failed uids. The `--mem` of the scripts are generous: lower them once a
job's peak is known (`sacct -j JOBID -o MaxRSS`).

## Scan: points and shards

The number of Sobol points is in the yaml, not on the command line:

```yaml
scan:
  points: 8192   # a power of 2
  block: 0       # 1: the next 8192 points, to extend a finished study
```

Sobol points are evenly spread only in blocks of 2^m. With N shards a power of 2, every shard reads
a block of `points / N` points, evenly spread on its own, and the shards together are the study.
So the budget is chosen in two numbers that cannot disagree: the points of the study and the number
of nodes. For about 1,500 sets per node on 8 nodes, take `points: 8192` (1,024 each) or `16384`
(2,048 each). A wrong value stops with the powers of 2 around it: `points: 12000` proposes 8192
or 16384, 6 shards propose 4 or 8.

**Extend a study.** Set `block: 1` (same `points`, same `parameters`) and submit again: the study
`<yaml name>_block1` reads the next 8192 points. Merged with block 0, it is the first 16,384 points
of the sequence. Each shard writes its block in `sobol_design.json`.

## HTC or HPC (CC-IN2P3)

| | `in2p3/run_htc.sh` (partition htc) | `in2p3/run_hpc.sh` (partition hpc) |
|---|---|---|
| a scan or a grid of N | a job array: N jobs of one node, `AT_ONCE` at a time | one job of N nodes, all at once |
| queue | most of the capacity, short wait | a few nodes, longer wait |

On HPC the job holds N nodes; `srun` starts one `sherpa` per node, shard k on node k. `sherpa`
itself checks it: a job of several nodes that would run one `sherpa` (all nodes but one idle) stops
with an error, and a `config/run/` yaml asks for one node.

## After the jobs

```bash
sherpa extract -b <OUTDIR>/scan/Lys2_LY
```

```bash
sherpa merge -o <OUTDIR>/scan/Lys2_LY_merged -b <OUTDIR>/scan/Lys2_LY
```

`extract` and `merge` find every `shard_*/` or `part_*/` under `-b`. Then copy the merged batch to
a workstation and analyse it ([analysis.md](analysis.md)):

```bash
rsync -av <login>@<cluster>:<OUTDIR>/scan/Lys2_LY_merged <local folder>/
```

## Scripts

| File | Role |
|---|---|
| `bash/submit.sh` | checks, then submits one yaml |
| `bash/common.sh` | what every job does: the command, genome and kmerus from the yaml, then `sherpa` |
| `bash/site.example.sh` | template of `bash/site.sh`, the paths of one machine |
| `bash/in2p3/run_htc.sh`, `run_hpc.sh` | CC-IN2P3, partitions htc and hpc |
| `bash/ifb/run.sh` | IFB core cluster (300 CPUs per user: `submit.sh` lowers `AT_ONCE` to fit) |
| `bash/psmn/run.sh` | PSMN (ENS de Lyon) |

A new cluster needs one more Slurm script: copy `bash/psmn/run.sh` and change its `#SBATCH` lines.
