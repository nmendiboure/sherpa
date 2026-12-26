# Changing the code

## Where things are

| Folder of `src/sherpa/` | Content |
|---|---|
| `cli/` | the `sherpa` commands and their options |
| `model/` | one cell |
| `run/` | preparing and launching many cells |
| `records/` | pooling, archiving and merging the results |
| `plots/` | figures of a simulation |
| `analysis/` | importance, calibration, comparison |
| `parameters.py` | the type and the limits of each parameter |
| `design.py` | sets of a grid or a scan, `uid` |
| `kmerization.py` | index of the genome |

| To change… | Open |
|---|---|
| what an event does | `model/engine/events.py` |
| the order of the events | `model/engine/loop.py` |
| a rate formula | `model/rates.py` |
| what the engine receives | `model/inputs.py` (genome, filament, donors), `model/rates.py` (`make_params`) |
| where a fragment or a D-loop stops | `model/engine/homology.py` |
| time steps, dumps, units of time, DLC capture | `model/kinetics.py` |
| smoothing of a curve | `smoothing.py` |
| what a cell records | `model/tracker.py` |
| the sequences and bins, the donors | `model/genome.py`, `model/donor.py` |
| what is added up over the cells | `records/totals.py` |
| DLC, DLE, 4C of a simulation | `records/aggregate.py` |
| the figures of a simulation | `records/figures.py`, `plots/` |
| the type or the limits of a parameter | `parameters.py` |
| what else is checked in the yaml | `run/prepare.py` |
| which sets are left to run, the tables of a batch | `run/plan.py` |
| what may differ between simulations put together | `records/config.py` |
| the names of the files and folders | `records/layout.py` |
| the use of the cores | `run/executor.py`, `run/orchestrator.py` |
| the progress bars, their colours | `progress.py` |
| what `importance` and `calibrate` do, and in which order | `analysis/pipeline/stages.py`, then one file per stage |
| how a simulation is scored | `analysis/pipeline/scorer.py` |
| a metric of `importance` | `analysis/pipeline/metrics.py` |
| `compare`, `combine` | `analysis/compare/`, `analysis/combine/`: start with `report.py` |
| the symbol of a parameter in the figures | `analysis/figures/style.py` |

To understand the model, read in this order:

1. [model.md](model.md): the steps of one cell;
2. `model/engine/loop.py`: the loop over time;
3. `model/engine/events.py`: the events, in the order of the steps of model.md.

## How a file is laid out

- A docstring says what the file is for.
- Constants, then classes, then functions. The small functions come first, in the order they are
  called, and the main one last: to discover a file, start from its end.
- In a class, the public methods come first, then the private ones in the order they are called.
- A name that starts with `_` is used only in its file.
- One name means the same thing everywhere: `-o` is the output, `-N` the name, `-w` the workers,
  `-b` a batch, `-s` a simulation.

## The compiled engine

The cells run in `model/engine/`, compiled by numba. `model/engine/__init__.py` says what each file
holds. The first run after a change of the engine compiles it (about 15 s); the next ones read it
from the disk. The log gives the signature of the code that made the cells:

```
[ORC] :: [INFO ] : Engine: code 9569a3f8b3c61901, ready in 0.1 s
```

Three rules:

- all the numba code stays in `model/engine/`: any change there compiles it again, a change
  elsewhere would go unnoticed;
- `@inline` for the small functions, `@allocates` for those that create arrays, `@compiled` for those
  called from Python (`model/engine/compiler.py`);
- in a table, set every field at birth: the row still holds the previous fragment.

To put breakpoints in it, turn the compilation off:

```bash
NUMBA_DISABLE_JIT=1 python -m pytest tests/test_engine.py -k every_event
```

To find an index out of an array:

```bash
NUMBA_BOUNDSCHECK=1 python -m pytest tests/test_engine.py -k every_event
```

## Adding a parameter

1. Read it in the class that uses it.
2. Add its line in the table of `parameters.py`: type, limits, log or not. Everything else reads it there.
3. Add its symbol in `analysis/figures/style.py`.
4. Add it to the yamls and to [parameters.md](parameters.md).

## Debugging

One cell, one process:

```bash
sherpa run -n 1 -w 1 -f resources/genomes/S288c-Lys2.fa -k resources/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw -y config/run/Lys2_LY.yaml -o outputs/run -N debug
```

`sherpa profile` takes the same inputs and measures where the time goes.

## Figures

Their font and sizes are set once, in `plots/style.py`: Arial, or the Liberation Sans of `plots/fonts/`
where Arial is not installed. The PDFs keep their text as text, so it can be edited (Affinity, Illustrator).

## Tests

```bash
uv sync --extra test
```

```bash
python -m pytest
```

They run on a tiny genome made on the spot. `conftest.py` makes it, `helpers.py` reads what a run has
written.

| File of `tests/` | What it checks |
|---|---|
| `test_run.py` | what `sherpa run` writes, its options, the yamls it refuses |
| `test_results.py` | the numbers: stored result, Python engine, clock |
| `test_workers.py` | the same results whatever the workers |
| `test_failures.py` | a cell that fails, a worker killed, a run started again |
| `test_identity.py` | the uid, what can be resumed, merged and combined |
| `test_study.py` | shards, archives, merge |
| `test_importance.py` | the metrics, the forests, the effect of doubling a parameter |
| `test_calibrate.py` | `calibrate` from the scores to the figures, then `compare` and `combine` on its results |
| `test_compare.py` | the accepted sets that `compare` follows |
| `test_figures.py` | the figures of a simulation |
| `test_engine.py` | the engine, event by event |
| `test_cli.py` | what each command receives |
| `test_configs.py` | the yamls of `config/` |
| the others | the module of the same name |

One test compares a small simulation with a stored result. After a deliberate change of the model,
update it:

```bash
SHERPA_UPDATE_GOLDEN=1 python -m pytest tests/test_results.py -k stored
```

### The Python engine

The model was first written in plain Python. That engine is on the branch `dev`, about 10 times
slower. The same seed gives another cell in each engine, only the averages are the same.

Its averages on a small simulation (4,000 cells) are in `tests/golden/python_averages.json`, in the
units of sherpa 2, and a test compares the engine with them. After a change of the model they are
wrong: this command makes the engine its own reference.

```bash
SHERPA_UPDATE_AVERAGES=1 python -m pytest tests/test_results.py -k averages
```
