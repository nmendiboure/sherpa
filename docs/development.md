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
| `design.py` | parameter sets of a grid or a scan |
| `kmerization.py` | index of the genome |

| To change… | Open |
|---|---|
| what an event does | `model/filament.py` |
| the order of the events | `model/simulation.py` |
| a rate formula | `model/rates.py` |
| where a fragment or a D-loop stops | `model/homology.py` |
| time steps and rounding, DLC capture | `model/kinetics.py` |
| what a cell records | `model/tracker.py` |
| DLC, DLE, 4C of a simulation | `records/aggregate.py` |
| the use of the cores | `run/executor.py`, `run/orchestrator.py` |
| the symbol of a parameter in the figures | `analysis/figures/style.py` |

To understand the model, read in this order:

1. [model.md](model.md): the steps of one cell;
2. `_run` in `model/simulation.py`: the loop over time;
3. `model/filament.py`: the events, in the order of the steps of model.md.

In the other files, the small functions come first and the main one last.

## Adding a parameter

1. Read it in the class that uses it.
2. Add its type in `design.py`.
3. Add its symbol in `analysis/figures/style.py`.
4. Add it to the yamls and to [parameters.md](parameters.md).

## Debugging

One cell, one process:

```bash
sherpa run -n 1 -w 1 -f resources/genomes/S288c-Lys2.fa -k resources/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw -y config/run/Lys2_LY.yaml -o outputs/run -N debug
```

`sherpa profile` takes the same inputs and measures where the time goes.

## Tests

```bash
pip install -e ".[test]"
```

```bash
python -m pytest
```

One test compares a small simulation with a stored result. After a deliberate change of the model,
update it:

```bash
SHERPA_UPDATE_GOLDEN=1 python -m pytest tests/test_run.py
```
