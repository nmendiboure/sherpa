![strip](img/logos/strip.png)

# SHERPA — Stochastic Homology Exploration and Recognition Pathway Analysis

SHERPA simulates the homology search of a Rad51–ssDNA filament in budding yeast, one cell at a time,
from the double-strand break (DSB) to the first D-loop extension. It takes a genome and a Hi-C map,
simulates thousands of cells and pools them into the profiles measured in the lab: D-loop capture
(DLC), D-loop extension (DLE) and 4C-like contact profiles.

Reference system: a DSB on chr V exposes the 2,069-nt **LY** filament, homologous to the **LYS2**
donor on chr II.

> **Version 1.0** (branches `main` and `dev`) is the version used for the PhD manuscript: tag
> `v1.0.0`, and `v1.0.1` for its bug fixes. Its successor is developed on branch `feature` and will replace it.

| Documentation | |
|---|---|
| [docs/model.md](docs/model.md) | the model step by step, its formulas and its parameters |
| [docs/usage.md](docs/usage.md) | configuration files, every command, outputs, cluster runs |
| [docs/parallel.md](docs/parallel.md) | MPI, `-P cells` or `-P datasets`, CC-IN2P3 (HTC, HPC, parts and shards) |
| [docs/architecture.md](docs/architecture.md) | the source tree: which file does what |
| [docs/references.md](docs/references.md) | the literature behind each part of the model |

## Installation

Needs [Miniforge](https://github.com/conda-forge/miniforge) (conda + mamba), on Linux or macOS.
The environment brings Python 3.14 and MPI.

```bash
git clone https://github.com/nmendiboure/sherpa.git
```

```bash
cd sherpa && mamba env create -f environment.yml
```

```bash
mamba activate sherpa_env && pip install -e .
```

Check that the command is installed (prints `1.0.1`):

```bash
sherpa -v
```

## Quick start

Everything the model needs is in [`resources/`](resources/README.md): genomes, Hi-C map, measured
curves. The large files ship compressed; unpack them in place once (`7z` comes with `p7zip`:
`sudo apt install p7zip-full`, or `brew install p7zip`):

```bash
bash bash/unpack_resources.sh
```

**1. Index the genome** on the Hi-C bins, once per genome and resolution (under a minute, 200 MB):

```bash
sherpa kmerize -b 5kb -k 8 -g resources/genomes/S288c-Lys2.fa -m resources/hicmap/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool -o resources/kmerus
```

**2. Simulate** a demo copy of the reference configuration (200 cells instead of 5,000):

```bash
sherpa run -f resources/genomes/S288c-Lys2.fa -k resources/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw.npz -y yaml/demo/Lys2_LY.yaml -o outputs -N demo_Lys2_LY -A
```

About 0.4 s per cell on one core. To use several cores, prefix with `mpiexec -n 4` and add `-P cells`
(see [docs/parallel.md](docs/parallel.md)).

**3. Look** at `outputs/demo_Lys2_LY/<uid>/plots/`: DLC, DLE (ECDF of extension times), 4C
profiles, D-loop histograms and a few single-cell trajectories. The numbers behind them are in
`<uid>/records/aggregated/`.

The same steps, and every other command, are ready to run as PyCharm (`.run/`) and VS Code
(`.vscode/launch.json`) configurations. `resources/kmerus/` and `outputs/` are ignored by git.

## Pipeline

```
genome .fa + Hi-C .mcool ──kmerize──> kmerus .npz                  once per genome × resolution
yaml + genome + kmerus ────run──────> OUT/NAME/<uid>/               one uid per parameter set
                           -A or aggregate ──> <uid>/records/aggregated/ + <uid>/plots/
many parameter sets ──(extract, merge)──> one batch
batch ──importance──> what each parameter does (no data)
batch ──calibrate───> fit to DLC / DLE / 4C, posteriors
calibrations ──compare / combine──> across designs / across constructs
```

## Commands

`sherpa <command> -h` lists every option. Details in [docs/usage.md](docs/usage.md).

| Command | Typical call | Does |
|---|---|---|
| `kmerize` | `sherpa kmerize -b 5kb -k 8 -g G.fa -m H.mcool -o DIR` | k-mer index of the genome joined to the Hi-C map |
| `run` | `sherpa run -f G.fa -k KMERUS.npz -y CONF.yaml -o OUT -N NAME -A` | simulates every parameter set of the yaml |
| `aggregate` | `sherpa aggregate -s OUT/NAME/<uid> -k KMERUS.npz` | pools the cells of one parameter set, draws the figures |
| `profile` | `sherpa profile -f G.fa -k KMERUS.npz -y CONF.yaml -o OUT` | one run under cProfile |
| `compress` / `extract` | `sherpa extract -b OUT/NAME` | `<uid>/` ↔ `<uid>.tar` |
| `merge` | `sherpa merge -o OUT/NAME_merged -b OUT/NAME` | one batch from several runs or shards |
| `importance` | `sherpa importance -b BATCH -t 16` | sensitivity of each observable to each parameter |
| `calibrate` | `sherpa calibrate -b BATCH -n NAME --dlc DLC.tsv --dle DLE.tsv` | fit → noise floor → joint fit → posterior → figures |
| `compare` | `sherpa compare -o OUT -c X1/calib-A -c X2/calib-A` | calibrations of a chain of designs |
| `combine` | `sherpa combine -o OUT -n NAME -c L/calib-A -c LY/calib-A` | parameter sets accepted by several constructs |

## Repository

| Path | Content |
|---|---|
| `src/sherpa/` | the package: `commands.py` (CLI), `classes/` (one cell), `aggregate.py`, `plot.py`, `analysis/` |
| `yaml/` | run configurations: reference, variants, factorial grids, calibration designs |
| `resources/` | genomes, Hi-C map, measured DLC / DLE / 4C ([README](resources/README.md)) |
| `bash/` | example scripts for a workstation and Slurm clusters |
| `scratch/` | one-off scripts, not part of the package |

## License, citation, credits

[AGPLv3](LICENSE). Cite as: Mendiboure N., sherpa (2026), https://github.com/nmendiboure/sherpa.

Genome Mechanics team, LBMC, ENS de Lyon. Computing resources: PSMN (ENS de Lyon), CC-IN2P3, IFB.
