# sherpa.reduced

Two-layer model of the homology search. A molecular layer computes, without any simulation, what a
filament does inside one Hi-C bin. A nuclear layer follows whole cells for 8 h and reads that table.

```
fasta  -> kmerus -> walls -+
                           +-> qmap (+ construction yaml)
.mcool -> hicmap ----------+
                              |
theta_M ----> molecular/table.py: Table          ~1 s
theta_N ----> nuclear/cells.py: Run              ~10 s for 6000 cells, every cell and D-loop
        \---> nuclear/master.py: Curves          ~2 s, the same on average, no noise (calibration)
                              |
              outputs/records.py -> records/aggregated/, plots/   same as a classic run
```

| | |
|---|---|
| `construct.py` | `Construct`: walls, qmap, Hi-C and what is derived from them once |
| `model.py` | `Model`: one table per theta_M, kept, then runs of cells |
| `run.py` | one run, also `sherpa reduced` |
| `sweep.py` | a plan of runs by the master equation, also `sherpa sweep` |
| `params/` | the registry of every parameter, theta split by layer |
| `molecular/gas.py` | fragments at steady state: hard rods, exact transfer matrix |
| `molecular/seed.py` | what a seed is worth, recursion on its length; length of a fragment at formation |
| `molecular/filling.py` | the visit in time: filling, delay, ceiling |
| `molecular/table.py` | `Table`: rates per bin, pairs to draw D-loops from |
| `nuclear/search.py` | onset, jumps |
| `nuclear/dloop.py` | a D-loop is an interval: placed from a walls pair, koff2, extension |
| `nuclear/cells.py` | every cell, one step at a time; `Run` |
| `nuclear/master.py` | the same as a master equation, no draw; `Curves`: DLE, DLC, capture per crosslink, extensions, occupancy |
| `outputs/` | numbers of a run, folder of a run |
| `validation/` | only part allowed to import the classic: reference cells, checks, visit block |

```python
from sherpa.reduced.construct import Construct
from sherpa.reduced.model import Model
from sherpa.reduced.outputs import metrics
from sherpa.reduced.params.registry import Registry

m = Model(Construct(walls, qmap, hicmap))
p = Registry().from_sherpa(yaml_parameters)     # by registry name, what is missing stays at ref
res = m.run(dict(p, r_on=2.0), 20000)           # the table is computed once per theta_M
metrics.dle(res), metrics.dlc(res)
cur = m.solve(dict(p, r_on=2.0))                # the same on average, no noise: cur.dle, cur.dlc, cur.capture
```

```bash
sherpa reduced -y Lys2_LY.yaml -W WALLS -Q QMAP -H HICMAP -o OUT/uid -n 20000 --set l_min=14
sherpa reduced -y Lys2_LY.yaml -W WALLS -Q QMAP -H HICMAP -o OUT/uid --equations --set l_min=14
```

`--equations` writes `curves.tsv`, `occupancy.npz`, a yaml with the parameters and the caches they ran
on, and one figure. Without it, the same folder as a classic run. A folder that is not empty is
refused without `--force`, a yaml that is not the construction of the caches always, and so is an
l_min under the one of the walls. A value outside its prior only gives a warning: nothing was checked
there (at r_dext = 0, equations and cells disagree). A parameter the code or a cache holds fixed
(`koff1_adj`, `kmer_spacing`, `rdh54_blocks_elongation`, `mm_gap_rad51`, `hic_epsilon`) is refused if
the yaml says otherwise, and so is a yaml key the registry does not know. `koff1_clip_nt` follows the
yaml, with no prior: it does not vary in a sweep.

## Sweeps

```bash
sherpa sweep -y yaml/F/Lys2_LY__r_on__r_off1.yaml -W WALLS -Q QMAP -H HICMAP -o OUT/r_on__r_off1 -m factorial -j 12
sherpa sweep -y yaml/Lys2_LY.yaml -W WALLS -Q QMAP -H HICMAP -o OUT/s -m factorial --set r_stop=0.003,0.01,0.03
sherpa sweep -y yaml/X/Lys2_LY_X1000.yaml -W WALLS -Q QMAP -H HICMAP -o OUT/x -m qmc -B 4000 -j 12
sherpa reduced -y yaml/Lys2_LY.yaml -W WALLS -Q QMAP -H HICMAP -o OUT/one --point OUT/s/UID
```

The plan is the lists of a yaml, as in `sherpa run`, and `--set` can fix one or add one. `-m` is
required: `factorial`, `sequential` or `qmc` (the Sobol stream of the classic for the same yaml).
Only a free parameter of the molecular or nuclear layer can vary: a cache gives one
sweep per cache, and `--point` runs one point alone, in cells unless `--equations`.

| in OUT | |
|---|---|
| `sweep.yaml` | what was asked: plan, caches, code |
| `parameters_space.tsv` | every point, every parameter |
| `results.tsv` | one row per point: what varies, DLE at the end, its t50, DLC mean and max, extensions |
| `curves.npz` | the curves of each point, see `outputs/sweep.py` |
| `failed.tsv` | the points that did not solve, if any |
| `sweep_<a>__<b>.png` | one or two factorial parameters drawn |

Points are saved every 16. The same command again carries on and tries the failed points again; a
bigger `-B` extends a qmc plan. A folder refuses other caches, other code, a plan that drops points, and
a second sweep at the same time. About 3.5 s of processor per point, so 0.3 s at `-j 12`.

## What the model assumes

Resection is over at onset and the delay is Erlang(onset_k). A bin acts through q only. Jumps clear
the fragments and a D-loop anchors the filament. Fragments are a mean background: they have no
cells, so contacts and fractions of bp are a steady state, not a noise (`outputs/records.py`). A
first association has no counterpart per donor. `<donor>_dlc_raw` has one column per record (2 min).

The classic is a reference, not a target: the model is meant to carry its own hypotheses.
`tests/reduced/test_model.py` holds the numbers of the checked version, change them on purpose.

## Caches

A cache is a folder `<root>/<block>/<key>/` with one `.npy` per column and a `meta.json`
(`block`, `version`, `inputs`, `params`, `id`, `stats`, `sherpa` commit, `-dirty` if the
tree had changes).
`id` hashes block + version + inputs + params; a downstream cache stores the `id` of its inputs.
Columns are read with `mmap_mode="r"` through the classes in `<block>/store.py`.
A build is skipped if a cache with the same `id` exists (`--force` to redo). It is written in
`<key>.tmp.<host>.<pid>` then renamed, so concurrent builds of the same key never mix.
