# bash — scripts to run SHERPA

The folder of a yaml picks the command (`config/run`, `config/scan`, `config/grid`), its name the
genome (`Can1_LY.yaml` → `S288c-Can1.fa`). Every script below relies on it.

| Script | Does |
|---|---|
| `unpack_resources.sh` | unpacks the genomes and the Hi-C map in `resources/` (`--all`: the raw Hi-C too) |
| `run_local.sh [YAML] [BIN]` | one yaml on this machine, every physical core; builds the kmerus if missing |
| `submit.sh JOB YAML [N] [AT_ONCE]` | one yaml on a Slurm cluster: one job, N shards or N parts ([docs/cluster.md](../docs/cluster.md)) |
| `in2p3/`, `ifb/`, `psmn/` | the Slurm script of each cluster: the resources of one node |
| `common.sh` | what every job does, sourced by the others |
| `site.example.sh` | template of `site.sh`: the paths of one machine, ignored by git |
| `hicstuff_rebin.sh BIN` | rebins the raw Hi-C pairs with hicstuff, to build another map |

## On this machine

```bash
bash bash/run_local.sh config/run/Can1_LY.yaml
```

```bash
POINTS=16 EXTRA="-n 50" bash bash/run_local.sh config/scan/Lys2_LY.yaml
```

No argument runs `config/run/Lys2_LY.yaml`; a second argument changes the Hi-C resolution (`10kb`).
Outputs go to `outputs/<command>/<yaml name>/`. Variables: `WORKERS` (`-w`), `NAME`, `POINTS` (the
Sobol points of a scan instead of the yaml's), `EXTRA` (more options: `-n 100` for 100 cells, `-K`
to keep the per-cell files). The same command again resumes the batch.

## On a cluster

```bash
bash bash/submit.sh in2p3/run_htc.sh config/scan/Lys2_LY.yaml 8 4
```

8 shards of the scan, 4 at a time. Setup, scans, HTC or HPC, reruns: [docs/cluster.md](../docs/cluster.md).
