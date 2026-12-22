"""Spread independent tasks over the cores (imap), and go through the simulations of a batch that way:
load each one, reduce it to a few numbers (stream_map_reduce)."""

from __future__ import annotations

import os
from functools import partial
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import pandas as pd
from tqdm import tqdm

import sherpa.analysis.io.loader as loader
from sherpa.run.executor import make_pool

tqdm.monitor_interval = 0       # no thread of its own: the pools fork this process


def _chunksize(n: int) -> int:
    return max(1, min(16, n // 256))


def imap(worker, tasks, *, n_workers: int, desc: str = "[stream]", unit: str = "sim"):
    """Map `worker` over `tasks`, yielding results in order with a progress bar. With one
    worker everything runs in this process, so breakpoints work; with more, `worker` must be a
    module-level function."""
    n = len(tasks)
    n_workers = min(int(n_workers), n)
    if n_workers <= 1:
        yield from tqdm((worker(t) for t in tasks), total=n,
                        desc=desc.ljust(16), unit=unit, ncols=110)
        return
    with make_pool(n_workers) as ex:
        yield from tqdm(ex.map(worker, tasks, chunksize=_chunksize(n)),
                        total=n, desc=desc.ljust(16), unit=unit, ncols=110)


def _run_one(task, *, filament, donors, what, reduce_fn, ctx):
    uid, sim_path, item = task
    try:
        sim = loader.load_simulation(uid=uid, batch_dir=os.path.dirname(sim_path),
                                     filament=filament, donors=donors, what=what)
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
    n_workers: int = 8,
    desc: str = "[stream]",
) -> pd.DataFrame:
    """Load each sim's `what`, reduce it in-worker, collect the small rows.

    reduce_fn(sim, item, ctx) -> dict | list[dict] | None. `items[uid]` is the
    per-sim payload (e.g. its param row), `ctx` is the small shared constant.
    """
    items = items or {}
    ctx = dict(ctx or {})
    worker = partial(_run_one, filament=filament, donors=list(donors or []),
                     what=list(what), reduce_fn=reduce_fn, ctx=ctx)
    tasks = [(u, sim_dirs[u], items.get(u)) for u in sorted(sim_dirs)]

    rows, failed = [], []
    for uid, rec, err in imap(worker, tasks, n_workers=n_workers, desc=desc):
        if rec is None:
            failed.append(f"{uid}: {err or 'nothing to read'}")
            continue
        if isinstance(rec, list):
            rows.extend(rec)
        elif isinstance(rec, dict):
            rows.append(rec if "uid" in rec else {"uid": uid, **rec})
        else:
            rows.append({"uid": uid, "value": rec})

    if failed:
        print(f"{desc.strip()}: {len(failed)}/{len(tasks)} sims left out. The first: {failed[0]}", flush=True)
    if not rows and tasks:
        raise ValueError(f"no simulation of this batch could be read. The first: {failed[0]}")
    out = pd.DataFrame(rows)
    out.attrs["n_attempted"] = len(tasks)   # stages copy these into run_manifest.json
    out.attrs["n_failed"] = len(failed)
    return out
