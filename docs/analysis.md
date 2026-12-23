# Analysing a grid or a scan

Four commands read the results of many parameter sets. They do not simulate.

| Question | Command |
|---|---|
| Which parameters matter? | `sherpa importance` |
| Which parameter sets reproduce the experiments? | `sherpa calibrate` |
| Do successive scans converge? | `sherpa compare` |
| Which sets fit several constructs at once? | `sherpa combine` |

## Importance

```bash
sherpa importance -b outputs/scan/Lys2_LY_merged
```

No experimental data is used. Two readings of the same simulations, in `<batch>/importance/`:

| Question | Method | Figure |
|---|---|---|
| Which parameters matter? | a random forest predicts each metric from the parameters, then tells which ones it relies on | `importance_composition.pdf` |
| Which way, and by how much? | a regression gives the mean effect of doubling each parameter | `doubling.pdf` |

In `importance_composition.pdf`, the width of a segment is how much the parameter matters, its colour
which way it acts. Hatched: the forest cannot predict that metric, so it cannot rank its parameters.

In `doubling.pdf`, `+8` is 8 points of percentage (20 % to 28 %) and `×1.3` is 30 % more. A blank cell is an effect
that cannot be told from 0. It is a mean over the tested range: a parameter that acts by a threshold,
as `l_commit` does, is better read in `main_effects.pdf`.

`forest_trust.pdf` tells how well the forest predicts each metric, on simulations that it has not
seen, and how many parameter sets it was given. `--explain` adds one PDF per metric in `explain/`:
how the parameters act together.

### The metrics

| Step | Metric | Column of `metrics_table.tsv` | How it is computed |
|---|---|---|---|
| Search | Filament occupancy | `filament_occupancy` | % of the filament that is paired, mean over time |
| | Inter-chromosomal contacts | `interchrom_contacts` | % of the paired nt that are off the broken chromosome |
| | Time to donor encounter | `encounter_time` | mean time of the first pairing with a donor, in h |
| Formation | D-loop formation | `dloop_formation` | % of the cells that met a donor and form a D-loop on it |
| | On-target D-loops | `ontarget_dloops` | % of all the D-loops |
| | Multi-invasion | `multi_invasion` | % of the cells that hold two D-loops at once, at least once |
| On-target D-loops | D-loop size | `dloop_size` | median, in nt |
| | D-loop size spread | `dloop_size_spread` | 90th percentile / 10th percentile |
| | D-loop lifetime | `dloop_lifetime` | median, in min, until it is extended or reversed |
| Outcome | D-loop extension | `dloop_extension` | % of the on-target D-loops |
| | DLC (2 h), DLC (6 h) | `dlc_2h`, `dlc_6h` | as measured, with one crosslink per 500 bp |
| | DLE (8 h) | `dle_8h` | % of the cells that have extended a D-loop on a donor |

- **On-target** is on a donor, **off-target** anywhere else in the genome.
- A cell that never meets a donor counts for the whole simulation in the time to donor encounter.
- Sizes, lifetimes, spreads and DLC vary over decades: they are analysed in log.
- A metric computed on fewer than 30 cells or D-loops is left empty.
- With several donors, one more metric per donor but the last: its share of the on-target D-loops.

The table also has the DLC and the DLE at 2, 4, 6 and 8 h, the extension of the off-target D-loops
(`offtarget_extension`) and the numbers of D-loops. They are not ranked: they repeat the others, or
exist in too few parameter sets.

## Calibration

```bash
sherpa calibrate -b outputs/scan/Lys2_LY_merged -N DLC_DLE_AP --dlc "resources/dlc/DLC_WT_LYS2_only_2kb(LY)_AP.tsv" --dle "resources/dle/DLE_WT_LYS2_only_2kb(LY)_AP.tsv"
```

Each parameter set gets a distance to the measured curves:

$$
\chi^2 = \sum_{t} \left( \frac{\mathrm{simulated}(t) - \mathrm{measured}(t)}{\sigma(t)} \right)^2
$$

$\sigma$ combines the error of the measure and the noise of the simulation. A set is **accepted**
when its $\chi^2$ is below the 95 % threshold of the $\chi^2$ law.

Results: `<batch>/calib-<NAME>/`, one folder per stage.

| Folder | Content |
|---|---|
| `fit` | distance of each set to each curve |
| `noisefloor` | difference expected between two identical simulations |
| `jointfit` | `pareto_<donor>.tsv`: one row per set, its parameters, its distances, and whether each curve accepts it (`in_dlc`), or all of them (`in_each_all`) |
| `posterior` | for each parameter, the values the data accept |

| Option | Role |
|---|---|
| `-N NAME` | name of the calibration |
| `--dlc`, `--dle` | measured DLC, measured DLE |
| `--4c2h`, `--4c4h` | measured 4C at 2 h and 4 h |
| `--sem` | use the standard error instead of the standard deviation |
| `--smoothing-dlc S` | smooth each simulated DLC first, over S seconds on each side; 0 by default |
| `--recompute` | redo what is already done, for instance once the scan has more points |
| `--stages figures --recompute` | redraw the figures only |

A curve measured once (the CAN1 curves) has no error bar: it can be drawn, not fitted alone.

## Comparing successive scans

```bash
sherpa compare -o outputs/compare/Lys2_LY -c outputs/scan/X1/calib-DLC_JS -c outputs/scan/X2/calib-DLC_JS
```

Give the calibrations in order, all on the same measured curves. The figures show, per parameter,
how much the accepted range shrinks from one scan to the next. Some of them (`pca_*`, `joint_*`) need
the four curves: DLC, DLE, 4C at 2 h and at 4 h.

## Combining several constructs

```bash
sherpa combine -o outputs/combine -N L_LY_JS -c outputs/scan/Lys2_L/calib-DLC_JS -c outputs/scan/Lys2_LY/calib-DLC_JS
```

Calibrate each construct first. `combine` keeps the parameter sets accepted by all of them. It
works on the yamls of `config/scan/`, which simulate the same sets. If too few sets are common, it
names the fixed parameters that differ.

## Figures of a grid

```bash
python src/sherpa/analysis/sweep/Lys2_LY__k_on__k_off1/main.py -b outputs/grid/Lys2_LY__k_on__k_off1
```

The results are read as they are, extracted or still in `.tar`. The figures go to `<batch>/sweep/`,
or to `-o`; `-h` lists the other options.

| Script of `src/sherpa/analysis/sweep/` | Shows |
|---|---|
| `Lys2_LY__k_on__k_off1` | pairing against dissociation |
| `Lys2_LY__k_jump1_max` | mobility |
| `Lys2_L-L500-LY` | effect of the homology length |
