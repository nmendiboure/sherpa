![strip](img/logos/strip.png)

# SHERPA — Stochastic Homology Exploration and Recognition Pathway Analysis

SHERPA simulates the homology search of a Rad51–ssDNA filament in budding yeast, one cell at a time,
from the double-strand break (DSB) to the extension of a D-loop, at nucleotide resolution. It takes a
genome and a Hi-C map, simulates thousands of cells and pools them into the profiles measured in the
lab: D-loop capture (DLC), D-loop extension (DLE) and 4C-like contact profiles.

Reference system: a DSB on chr V exposes the 2,069-nt **LY** filament, homologous to the **LYS2**
donor on chr II.

> **Version 1.2** (branch `feature`) succeeds version 1.0, the version of the PhD manuscript
> (branches `main` and `dev`, tags `v1.0.0` and `v1.0.1`). What changed: new parameter names, a
> resection front, length-dependent D-loop reversal, a process pool instead of MPI
> ([docs/changes_1.2.0.md](docs/changes_1.2.0.md)).

| Documentation | |
|---|---|
| [docs/model.md](docs/model.md) | the model step by step, its formulas and its parameters |
| [docs/usage.md](docs/usage.md) | configuration files, simulation commands, outputs |
| [docs/analysis.md](docs/analysis.md) | importance, calibration, comparison of designs, combination of constructs |
| [docs/parallel.md](docs/parallel.md) | the process pool, workstation and cluster runs (CC-IN2P3, IFB, PSMN) |
| [docs/architecture.md](docs/architecture.md) | the source tree: which file does what |
| [docs/references.md](docs/references.md) | the literature behind each part of the model |
| [resources/README.md](resources/README.md) | the input files: genomes, Hi-C map, measured curves |

## Installation

Needs [Miniforge](https://github.com/conda-forge/miniforge) (conda + mamba), on Linux or macOS.

```bash
git clone https://github.com/nmendiboure/sherpa.git
```

```bash
cd sherpa && mamba env create -f environment.yml
```

```bash
mamba activate sherpa_env && pip install -e .
```

Check that the command is installed (prints `sherpa 1.2.0`):

```bash
sherpa -v
```

Extras: `pip install -e ".[test]"` (pytest), `".[profile]"` (snakeviz, tuna), `".[hic]"` (hicstuff).

## Quick start

Everything the model needs is in [`resources/`](resources/README.md). The genomes and the Hi-C map
ship compressed: unpack them in place once (`7z` comes with `p7zip`: `sudo apt install p7zip-full`,
or `brew install p7zip`):

```bash
bash bash/unpack_resources.sh
```

**1. Index the genome** on the Hi-C bins, once per genome and resolution (5 s, 230 MB):

```bash
sherpa kmerize -b 5kb -k 8 -g resources/genomes/S288c-Lys2.fa -m resources/hicmap/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool -o resources/kmerus
```

**2. Simulate** the reference configuration (6,000 cells):

```bash
sherpa run -f resources/genomes/S288c-Lys2.fa -k resources/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw -y config/run/Lys2_LY.yaml -o outputs/run -N Lys2_LY -A
```

About 2 to 3 minutes on 14 cores: `run` uses every physical core of the machine (`-w N` to choose,
[docs/parallel.md](docs/parallel.md)).

**3. Look** at `outputs/run/Lys2_LY/<uid>/plots/`: DLC, DLE (ECDF of extension times), 4C
profiles, D-loop histograms and a few single-cell trajectories. The numbers behind them are in
`<uid>/records/aggregated/`.

The same steps, and every other command, are ready to run from PyCharm (`.run/`) and VS Code
(`.vscode/launch.json`). `resources/kmerus/` and `outputs/` are ignored by git.

## Pipeline

```
genome .fa + Hi-C .mcool ──kmerize──> kmerus/                       once per genome × resolution
yaml + genome + kmerus ────run──────> OUT/NAME/<uid>/                one parameter set
                       ────scan─────> OUT/NAME/<uid>/ ...            Sobol points (config/scan/)
                       ────grid─────> OUT/NAME/<uid>/ ...            every combination (config/grid/)
                           -A or aggregate ──> <uid>/records/aggregated/ + <uid>/plots/
many jobs (shards, parts) ──extract, merge──> one batch
batch ──importance──> what each parameter does (no data)
batch ──calibrate───> fit to DLC / DLE / 4C, posteriors
calibrations ──compare / combine──> across designs / across constructs
```

## Commands

`sherpa <command> -h` lists every option.

| Command | Typical call | Does |
|---|---|---|
| `kmerize` | `sherpa kmerize -b 5kb -k 8 -g G.fa -m H.mcool -o resources/kmerus` | k-mer index of the genome on the Hi-C bins |
| `run` | `sherpa run -f G.fa -k KMERUS -y CONF.yaml -o OUT -N NAME -A` | simulates the parameter set of the yaml (`-n 1 -w 1`: one cell, for a debugger) |
| `scan` | `sherpa scan -p 1024 -f G.fa -k KMERUS -y X.yaml -o OUT -N NAME -A -C` | samples the lists of the yaml with Sobol points (a power of 2) |
| `grid` | `sherpa grid -f G.fa -k KMERUS -y F.yaml -o OUT -N NAME -A -C` | runs every combination of the lists of the yaml |
| `profile` | `sherpa profile -f G.fa -k KMERUS -y CONF.yaml -o OUT -n 200` | one run under cProfile |
| `aggregate` | `sherpa aggregate -s OUT/NAME/<uid> -k KMERUS` | pools the cells of one parameter set, draws the figures |
| `compress` / `extract` | `sherpa extract -b OUT/NAME` | `<uid>/` ↔ `<uid>.tar` |
| `merge` | `sherpa merge -o OUT/NAME_merged -b OUT/NAME` | one batch from several runs, shards or parts |
| `importance` | `sherpa importance -b BATCH` | sensitivity of each observable to each parameter |
| `calibrate` | `sherpa calibrate -b BATCH -n NAME --dlc DLC.tsv --dle DLE.tsv` | fit → noise floor → joint fit → posterior → figures |
| `compare` | `sherpa compare -o OUT -c X1/calib-A -c X2/calib-A` | calibrations along a chain of designs |
| `combine` | `sherpa combine -o OUT -n NAME -c L/calib-A -c LY/calib-A` | parameter sets accepted by several constructs |

## Scripts

| Script | Does |
|---|---|
| `bash/unpack_resources.sh` | unpacks the genomes and the Hi-C map in `resources/` (`--all`: the raw Hi-C too) |
| `bash/run_local.sh [YAML] [GENOME] [BIN]` | one yaml on this machine; builds the kmerus if missing |
| `bash/in2p3/`, `bash/ifb/`, `bash/psmn/` | Slurm jobs: one yaml, scan shards, grid parts ([bash/README.md](bash/README.md)) |
| `bash/hicstuff_rebin.sh BIN` | rebins the raw Hi-C pairs, to build another map |
| `src/sherpa/analysis/sweep/<grid>/main.py` | figures of one factorial grid ([docs/analysis.md](docs/analysis.md)) |

## Repository

| Path | Content |
|---|---|
| `src/sherpa/` | the package: `cli/` (commands), `model/` (one cell), `run/` (a study), `records/` (outputs), `plots/`, `analysis/` |
| `config/` | run configurations, one folder per command: `run/`, `scan/`, `grid/` ([docs/usage.md](docs/usage.md)) |
| `resources/` | genomes, Hi-C map, measured DLC / DLE / 4C |
| `bash/` | local and Slurm scripts |
| `tests/` | pytest suite on a synthetic genome (`python -m pytest`, a few seconds) |
| `docs/` | documentation, release notes, references |
| `scratch/` | one-off scripts, not part of the package |

## License, citation, credits

[AGPLv3](LICENSE). Cite as: Mendiboure N., sherpa (2026), https://github.com/nmendiboure/sherpa.

Genome Mechanics team, LBMC, ENS de Lyon. Computing resources: PSMN (ENS de Lyon), CC-IN2P3, IFB.
