# Analysing a batch (version 1.2)

A **batch** is the folder of one study: many parameter sets (θ), each simulated with thousands of
cells. Four commands read a batch and tell what it means. They never simulate: they only read what
`sherpa scan` or `sherpa grid` wrote, so they take minutes, not days.

| Question | Command | Reads data? | Writes |
|---|---|---|---|
| What does each parameter do to the model? | `importance` | no | `<batch>/importance/` |
| Which θ reproduce a set of measured curves? | `calibrate` | yes | `<batch>/calib-<NAME>/` |
| Is a chain of designs converging? | `compare` | via the calibrations | `-o` folder |
| Which θ fit several constructs at once? | `combine` | via the calibrations | `<OUT>/combine-<NAME>/` |

`-b` takes a batch as `run` wrote it (with its `<uid>/` folders extracted) or a merged batch
(`sherpa merge`). `-t` sets the number of worker processes (default 8); `-t 1` runs everything in
one process, for a debugger.

## Where a batch comes from

The two kinds of study of [usage.md](usage.md), `sherpa scan` and `sherpa grid`, answer two
questions:

| Design | yaml | Covers | Read with |
|---|---|---|---|
| `scan` (Sobol points) | `config/scan/` | many parameters at once, a few thousand points spread evenly | `importance`, `calibrate`, `compare`, `combine` |
| `grid` (factorial) | `config/grid/` | one or two parameters, every combination | a figure script per grid (below), and `calibrate` |

The `config/scan/` files share one `parameters` block: their batches simulate the same θ under the same
uid, which is what `combine` needs.

## `importance`: what the parameters do

```bash
sherpa importance -b outputs/scan/Lys2_LY_merged
```

It reads every simulation once and summarises it into a few observables: how many cells form a
D-loop, which share of them on the donor, how often D-loops extend, their size and lifetime. Then,
per observable, a random forest learns it from the parameters, and permutation importance tells
which parameters it relies on. It uses no measured curve, so a batch has one importance analysis,
whatever it is later calibrated on.

| File | Content |
|---|---|
| `metrics_table.tsv` | one row per θ: its parameters and observables (cached; `--recompute` reads the batch again) |
| `importance_table.tsv` | per observable and parameter: importance, and whether the forest is trusted (cross-validated R²) |
| figures | one panel per observable, parameters ranked |

`--explain` adds SHAP and two-parameter partial-dependence plots (`explain.pdf`), slower.

## `calibrate`: which θ reproduce the data

```bash
sherpa calibrate -b outputs/scan/Lys2_LY_merged -n DLC_DLE_AP --dlc "resources/dlc/DLC_WT_LYS2_only_2kb(LY)_AP.tsv" --dle "resources/dle/DLE_WT_LYS2_only_2kb(LY)_AP.tsv"
```

A calibration compares every θ of the batch with one set of measured curves, and keeps those a
correct model could have produced. It runs five stages, each in its own sub-folder of
`<batch>/calib-<NAME>/`:

| Stage | Question | In one sentence |
|---|---|---|
| `fit` | how far is each θ from each curve? | a χ² per curve, each scored on its own; for the DLC, the best crosslink spacing per θ |
| `noisefloor` | how finely can θ be ranked? | the same θ re-simulated scores differently; two θ closer than that spread are a tie |
| `jointfit` | which θ are acceptable? | below the 95 % quantile of χ², per curve and per combination of curves |
| `posterior` | what do the acceptable θ say about each parameter? | per parameter: most likely value, spread, and whether the data pinned it |
| `figures` | | every figure, next to its table |

**The score.** A θ is scored at the measured time points only, as χ² = Σ ((sim − mean) / σ)². σ
combines the measured spread and the sampling noise of a finite number of cells. No time point may
weigh more than 4 times another, because a handful of replicates cannot support a larger ratio.

**The acceptance.** A correct model scores about one unit of χ² per time point. A θ is accepted
when its χ² is below the 95 % quantile of a χ² with that many degrees of freedom. The threshold
depends on the measured curve only, never on the batch.

**Acceptance sets.** Each curve gives its own set (`dlc`, `dle`, `4c2h`, `4c4h`), and so does each
combination (`dlc+dle`, `all`). Which parameters get pinned changes from one set to the next, and
that tells which experiment carries the constraint.

| Option | Meaning |
|---|---|
| `-n NAME` | the calibration's name, and its folder `calib-NAME/` |
| `--dlc`, `--dle` | measured DLC, DLE; one alone is a complete calibration |
| `--4c2h`, `--4c4h` | measured donorless 4C profiles at 2 h and 4 h |
| `--sem` | score with sd/√n instead of sd where the file has n > 1 |
| `--dlc-smoothing-k K` | half-width of the moving average applied to each simulated DLC (default 20) |
| `-s figures --recompute` | redraw the figures from the cached tables, in seconds |

A batch can carry as many calibrations as there are data sets to fit. `calibration.yaml` records
the files used and their checksum: running the same `-n` on other files is refused.

A measured curve with a single replicate has `sd = 0` (the CAN1 curves): it can be plotted, not
fitted on its own.

## `compare`: is a chain of designs converging?

```bash
sherpa compare -o outputs/compare/Lys2_LY -c outputs/scan/X1/calib-DLC_JS -c outputs/scan/X2/calib-DLC_JS -c outputs/scan/X3/calib-DLC_JS
```

A calibration campaign is a chain: X2 is drawn inside what X1 accepted, X3 inside X2. Each
calibration says how good its own batch is; `compare` says whether the chain narrows down. Give the
calibrations in chain order, on the same measured curves. Per parameter, it shows how much of the
first design's uncertainty is left at each link, and which part the YAML narrowed versus what the
data pinned.

## `combine`: θ that fit several constructs

```bash
sherpa combine -o outputs/combine -n L_LY_L500_JS -c outputs/scan/Lys2_L/calib-DLC_JS -c outputs/scan/Lys2_LY/calib-DLC_JS -c outputs/scan/Lys2_L500/calib-DLC_JS
```

Each construct (L, LY, L500…) is first calibrated on its own data, in its own batch. `combine` keeps
the θ simulated in every batch (same uid) and tells which of them every construct accepts: all at
once, all but one (which one is the odd one out), and per construct. It re-scores nothing, so it
runs in seconds. `--min-common` refuses a combination with too few common θ; `--top K` draws, per
construct, its K best θ on every other construct.

## Figure scripts of the factorial grids

Each grid of `config/grid/` has its figures drawn by a script of
[analysis/sweep/](../src/sherpa/analysis/sweep/), run with `python`:

| Script | Grid |
|---|---|
| `Lys2_LY__k_on__k_off1/main.py -b BATCH` | association against dissociation |
| `Lys2_LY__k_jump1_max/main.py -b STUDY` | mobility: `k_jump1_max` against `k_jump2` or `tau_open` |
| `Lys2_L-L500-LY/main.py -b DIR` | homology length: LY, L and L500 on LYS2 |

They read the batch once into a cached table (`--recompute` reads it again) and write their
figures next to the batch (`-o` to choose). `--pareto <calib>/jointfit/pareto_LYS2.tsv` marks, on the grid, the θ that fit a
calibration best. Shared style and helpers: [analysis/sweep/common.py](../src/sherpa/analysis/sweep/common.py).
