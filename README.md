![strip](img/logos/strip.png)

# SHERPA

**Stochastic Homology Exploration and Recognition Pathway Analysis**

After a double-strand break, a Rad51 filament searches the genome for a homologous donor. SHERPA
simulates this search in budding yeast, cell by cell, from the break to the extension of a D-loop.

| It takes | It gives |
|---|---|
| a genome | D-loop capture (DLC) |
| a Hi-C map | D-loop extension (DLE) |
| a yaml file with the parameters | 4C-like contact profiles |

## Documentation

| Question | Page |
|---|---|
| What does the model do? | [docs/model.md](docs/model.md) |
| What does this parameter mean, and in which unit? | [docs/parameters.md](docs/parameters.md) |
| How do I run it, on my machine or on a cluster? | [docs/simulate.md](docs/simulate.md) |
| How do I compare it with experiments? | [docs/analysis.md](docs/analysis.md) |
| Which genomes and data are provided? | [resources/README.md](resources/README.md) |
| How do I change the code? | [docs/development.md](docs/development.md) |

## Installation

You need Linux or macOS, [uv](https://docs.astral.sh/uv/getting-started/installation/) and `7z`
(`sudo apt install p7zip-full` or `brew install p7zip`).

```bash
git clone https://github.com/nmendiboure/sherpa.git
```

```bash
cd sherpa && uv sync
```

`uv sync` installs Python 3.14 and the exact versions of `uv.lock` in `.venv/`. The scripts of `bash/`
find it by themselves; to type `sherpa` commands, activate it:

```bash
source .venv/bin/activate
```

Unpack the genomes and the Hi-C map:

```bash
bash bash/unpack_resources.sh
```

## First simulation

```bash
bash bash/run_local.sh config/run/Lys2_LY.yaml
```

It simulates 6,000 cells: an LY filament (2 kb) and its LYS2 donor. It takes about 20 seconds
on 8 cores, plus 15 the first time. For a quick try with 100 cells:

```bash
NAME=quick EXTRA="-n 100" bash bash/run_local.sh config/run/Lys2_LY.yaml
```

The figures are in `outputs/run/Lys2_LY/<uid>/plots/`.

Ready-made launchers for PyCharm and VS Code are in `.run/` and `.vscode/`.

## About

Version history: [CHANGELOG.md](CHANGELOG.md). Literature: [docs/references.md](docs/references.md).
License: [AGPLv3](LICENSE).

Cite as: Mendiboure N., sherpa (2026), https://github.com/nmendiboure/sherpa.

Genome Mechanics team, LBMC, ENS de Lyon. Computing resources: PSMN (ENS de Lyon), CC-IN2P3, IFB.
