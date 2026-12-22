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

A random forest learns each result (number of D-loops, their size, their lifetime…) from the
parameters, then tells which parameters it relies on. No experimental data is used.

Results: `<batch>/importance/`.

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
| `jointfit` | accepted sets, per curve and for all curves together |
| `posterior` | for each parameter, the values the data accept |
| `figures` | the figures |

| Option | Role |
|---|---|
| `-N NAME` | name of the calibration |
| `--dlc`, `--dle` | measured DLC, measured DLE |
| `--4c2h`, `--4c4h` | measured 4C at 2 h and 4 h |
| `--sem` | use the standard error instead of the standard deviation |
| `--smoothing-dlc S` | smooth each simulated DLC first, over S seconds on each side; 0 by default |
| `--stages figures --recompute` | redraw the figures only |

A curve measured once (the CAN1 curves) has no error bar: it can be drawn, not fitted alone.

## Comparing successive scans

```bash
sherpa compare -o outputs/compare/Lys2_LY -c outputs/scan/X1/calib-DLC_JS -c outputs/scan/X2/calib-DLC_JS
```

Give the calibrations in order, all on the same measured curves. The figures show, per parameter,
how much the accepted range shrinks from one scan to the next.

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
