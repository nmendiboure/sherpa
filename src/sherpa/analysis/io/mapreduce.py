"""The one streaming driver. Every analysis that touches raw per-sim data goes
through here: a worker loads ONE sim's `what`, a module-level reduce_fn collapses
it to a small record, the parent only ever keeps the small rows. RAM/IPC stay
O(one sim) -- no all-sims dict, no pickle cache.

Constraints (Py3.14 forkserver): reduce_fn must be an importable module-level
function; ctx/items must be picklable; launch via the CLI or a .py file, never
`python -c`."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import pandas as pd
from tqdm import tqdm

import sherpa.analysis.io.loader as loader


def _chunksize(n: int) -> int:
    return max(1, min(16, n // 256))


def _run_one(task, *, filament, donors, what, strict, reduce_fn, ctx):
    uid, sim_path, item = task
    try:
        sim = loader.load_simulation(uid=uid, batch_dir=os.path.dirname(sim_path),
                                     filament=filament, donors=donors, what=what, strict=strict)
        if not sim.ok:
            return uid, None, (sim.error or "load failed")
        return uid, reduce_fn(sim, item, ctx), None
    except Exception as e:  # noqa: BLE001
        return uid, None, f"{type(e).__name__}: {e}"


def stream_map_reduce(
    *,
    sim_dirs: Mapping[str, str],
    filament: str,
    donors: Sequence[str],
    what: Sequence[str],
    reduce_fn: Callable[[loader.SimulationData, Any, Dict], Any],
    items: Optional[Mapping[str, Any]] = None,
    ctx: Optional[Mapping[str, Any]] = None,
    n_threads: int = 8,
    strict: bool = True,
    desc: str = "[stream]",
    flatten: bool = True,
) -> pd.DataFrame:
    """Load each sim's `what`, reduce it in-worker, collect the small rows.

    reduce_fn(sim, item, ctx) -> dict | list[dict] | None. `items[uid]` is the
    per-sim payload (e.g. its param row), `ctx` is the small shared constant.
    """
    items = items or {}
    ctx = dict(ctx or {})
    worker = partial(_run_one, filament=filament, donors=list(donors or []),
                     what=list(what), strict=strict, reduce_fn=reduce_fn, ctx=ctx)
    tasks = [(u, sim_dirs[u], items.get(u)) for u in sorted(sim_dirs)]

    rows, n_fail = [], 0
    with ProcessPoolExecutor(max_workers=int(n_threads)) as ex:
        for uid, rec, err in tqdm(ex.map(worker, tasks, chunksize=_chunksize(len(tasks))),
                                  total=len(tasks), desc=desc.ljust(16), unit="sim", ncols=110):
            if rec is None:
                n_fail += 1
                continue
            if flatten and isinstance(rec, list):
                rows.extend(rec)
            elif isinstance(rec, dict):
                rows.append(rec if "uid" in rec else {"uid": uid, **rec})
            else:
                rows.append({"uid": uid, "value": rec})

    if n_fail:
        print(f"{desc.strip()}: {n_fail}/{len(tasks)} sims failed", flush=True)
    return pd.DataFrame(rows)
