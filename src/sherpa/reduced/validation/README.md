# validation

The only part of `sherpa.reduced` that imports the classic. Nothing here feeds the model.

| | |
|---|---|
| `reference.py` | whole classic cells at near-instant resection, k = 1, one folder per point with `cells.npz` |
| `points.py` | where the model is checked: reference, theta_N, theta_M, blind points, other constructions |
| `check.py` | the model against those cells, per donor |
| `table_check.py` | the computed table against the visits |
| `master_check.py` | the master equation against the cells, on points drawn before anything runs |
| `visit/` | the visit block: the classic Filament pinned in a bin, Sobol design, cluster fill |

```bash
python -m sherpa.reduced.validation.check -I INPUTS -C CACHES -o OUT -y YAMLS --sets lys2_ly new seen multi
```

A classic reference missing from OUT is computed first (6000 cells). `multi` is Lys2-Can1_LY.
The yamls of the constructions are on the `reduced` branch, `yaml/variants/`.
