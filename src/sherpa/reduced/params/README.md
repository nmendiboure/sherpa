# params

`registry.tsv` lists every parameter once: which layer of the reduced model it belongs to, its
unit, scale, prior and its key in the SHERPA yaml. Everything else reads it.

| module | theta | |
|---|---|---|
| visit | `ThetaM` | what a filament does inside one bin: inputs of the table |
| fate, nucleus | `ThetaN` | D-loop fate, onset delay, jumps, stop |
| obs | `ThetaObs` | crosslink spacing of the DLC |
| walls, qmap | - | fixed when that cache is built |
| run, classic | - | numerics and seeds, classic-only (r_resec) |

Free = `lo < hi` (uniform prior on the `scale`), fixed = `lo` and `hi` set to `-`.
Priors are the X1000 grids where there is one. `onset_mean` and `onset_k` are reduced-only:
the onset delay is Erlang(onset_k) with mean onset_mean, and maps to `t_cut_tau` with k = 1
in the classic.

```python
from sherpa.reduced.params.registry import Registry
from sherpa.reduced.params.theta import ThetaM

m = ThetaM()                    # free visit parameters, names in m.names
x = m.from_unit(u)              # Sobol points (n, len(m)) -> natural values, integers rounded
m.full(x[0])                    # one point, fixed ones included
Registry().write_sherpa(values, "yaml/Lys2_LY.yaml", "theta.yaml")   # same point for the classic
```

Three coordinates per theta: `x` natural, `w` log10 for the log parameters, `u` unit cube on the
prior (what Sobol draws and the emulator reads). Integers get half a step on each side, so each
value has the same share of the cube.

`design.py` turns the lists of a yaml into a plan, one row per point, with the modes of `sherpa run`.
