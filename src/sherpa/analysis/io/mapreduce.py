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


def imap(worker, tasks, *, n_threads: int, desc: str = "[stream]"):
    """Map `worker` over `tasks`, yielding results in order with a progress bar.

    This is the ONE place the serial-vs-parallel choice lives, so every streaming
    analysis behaves the same:
      - n_threads <= 1 runs IN-PROCESS (a plain generator), so a Python/IDE
        debugger can step into `worker` and any breakpoint inside the reduce fn
        fires. This is the canonical single-step mode for the whole subsystem
        (`-t 1`); a process pool can never be stepped into.
      - n_threads > 1 uses a ProcessPoolExecutor (forkserver on Py3.14): `worker`
        must be an importable module-level callable and its payload picklable.
    """
    n = len(tasks)
    if int(n_threads) <= 1:
        yield from tqdm((worker(t) for t in tasks), total=n,
                        desc=desc.ljust(16), unit="sim", ncols=110)
        return
    with ProcessPoolExecutor(max_workers=int(n_threads)) as ex:
        yield from tqdm(ex.map(worker, tasks, chunksize=_chunksize(n)),
                        total=n, desc=desc.ljust(16), unit="sim", ncols=110)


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
    for uid, rec, err in imap(worker, tasks, n_threads=n_threads, desc=desc):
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
    out = pd.DataFrame(rows)
    out.attrs["n_attempted"] = len(tasks)   # stages copy these into run_manifest.json
    out.attrs["n_failed"] = int(n_fail)
    return out
