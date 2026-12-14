# bash — scripts to run SHERPA

How the cores are used, and why one job runs on one node: [docs/parallel.md](../docs/parallel.md).

| Script | Does |
|---|---|
| `unpack_resources.sh` | unpacks the genomes and the Hi-C map in `resources/`, in place (`--all`: the raw Hi-C too) |
| `run_local.sh [YAML] [GENOME] [BIN]` | one yaml on this machine, every physical core; builds the kmerus if missing |
| `hicstuff_rebin.sh BIN` | rebins the raw Hi-C pairs with hicstuff, to build another map |
| `in2p3/` | CC-IN2P3: `run_htc.sh`, `run_hpc.sh`, `submit_scan.sh` → `run_scan_shard.sh`, `submit_grid.sh` → `run_grid_part.sh` |
| `ifb/` | IFB core cluster: `run.sh`, `submit_scan.sh` → `run_scan_shard.sh` (300-CPU cap per user) |
| `psmn/` | PSMN (ENS de Lyon): `run.sh` |

## Local

```bash
bash bash/run_local.sh                                         # config/run/Lys2_LY.yaml, S288c-Lys2, 5 kb
```

```bash
bash bash/run_local.sh config/run/Can1_LY.yaml
```

```bash
POINTS=64 bash bash/run_local.sh config/scan/Lys2_LY.yaml
```

The folder of the yaml picks the command (`run`, `scan`, `grid`), its name the genome
(`Can1_LY.yaml` → `S288c-Can1.fa`, see [docs/usage.md](../docs/usage.md)). A second argument
changes the Hi-C resolution (`10kb`). Outputs go to `outputs/<command>/<yaml name>/`.
`WORKERS=8`, `NAME=...`, `POINTS=...` and `EXTRA="-K"` change the number of workers, the batch
name, the Sobol points of a scan and add options (`EXTRA="-n 100"` for a quick try).

## Clusters

Every Slurm script is built the same way:

1. **A block to edit once**: where the clone is (`SHERPA_SRC`), where outputs go (`OUTDIR`, large
   storage), the conda installation and environment.
2. **Inputs from the clone**: the genome and the kmerus are read in `$SHERPA_SRC/resources/`, as on
   a workstation. `FASTA` and `KMERUS` override them.
3. **One node per job**: `--ntasks=1 --cpus-per-task=N --hint=nomultithread`, and
   `sherpa run`, `scan` or `grid` with `-w $SLURM_CPUS_PER_TASK -A -C`, with `-T` on the node's local disk when the cluster
   provides `$TMPDIR`.

Once per cluster, set up the clone like on a workstation:

```bash
git clone https://github.com/nmendiboure/sherpa.git sherpa-src && cd sherpa-src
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

### One yaml

```bash
sbatch bash/in2p3/run_htc.sh
```

```bash
sbatch --export=ALL,YAML=$PWD/config/run/Can1_LY.yaml bash/in2p3/run_htc.sh
```

The folder of the yaml picks the command, its name the genome and the kmerus (5 kb), as for
`run_local.sh`. Variables: `YAML` (default `config/run/Lys2_LY.yaml`), `POINTS` (`-p` of a scan, a
power of 2, default 1024), `NAME` (`-N`, default `<yaml>_<job id>`), and to override: `COMMAND`,
`GENOME`, `FASTA`, `KMERUS`, `OUTDIR`. The same works with `ifb/run.sh` and `psmn/run.sh`.

### A Sobol scan (`config/scan/`)

```bash
bash/in2p3/submit_scan.sh config/scan/Lys2_LY.yaml Lys2_LY 8 512 4
```

Arguments: `YAML STUDY N_SHARDS POINTS_PER_SHARD [MAX_CONCURRENT] [CURSOR_OFFSET]`. Each shard is
one job of the array, reads its block of `POINTS_PER_SHARD` Sobol points (a power of 2) and writes
`OUTDIR/STUDY/shard_<k>/`. The script refuses a wrong number of points before submitting, and
prints the `CURSOR_OFFSET` that extends the study later. `ifb/submit_scan.sh` takes the same
arguments.

### A factorial grid (`config/grid/`)

```bash
bash/in2p3/submit_grid.sh config/grid/Lys2_LY__k_on__k_off1.yaml Lys2_LY__k_on__k_off1 4 52
```

Arguments: `YAML STUDY [N_PARTS] [NCPUS] [MAX_CONCURRENT]`. Part p runs every N_PARTS-th point of
the grid and writes `OUTDIR/STUDY/part_<p>/`.

### After the jobs

```bash
sherpa extract -b OUTDIR/STUDY
```

```bash
sherpa merge -o OUTDIR/STUDY_merged -b OUTDIR/STUDY
```

The merged folder is what `importance` and `calibrate` read ([docs/analysis.md](../docs/analysis.md)).

### Memory and failures

The main process takes about 1 GB at 5 kb, and each worker 0.1 to 0.4 GB more. The `--mem` of the
scripts are generous; lower them once a job's peak is known (`sacct -j JOBID -o MaxRSS`).

A failed parameter set does not stop the others, but the job ends with status 1 and its log names
the failed uids. Rerun the same command with `-E OUTDIR/<batch>/completed_datasets.tsv` and a new
`NAME`, then `merge` both batches.
