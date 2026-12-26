"""Spread independent tasks over the cores (imap), and go through the simulations of a batch that way:
load each one, reduce it to a few numbers (reduce_simulations)."""

from functools import partial
from typing import Callable, Mapping, Sequence

import pandas as pd

from sherpa.analysis.io.batch import Batch
from sherpa.analysis.io.loader import load_simulation
from sherpa.analysis.observables import log
from sherpa.progress import track
from sherpa.run.executor import make_pool


def imap(worker: Callable, tasks: Sequence, *, n_workers: int, step: str, unit: str = "sim"):
    """Yield worker(task) for each task, in order. `step` names the progress bar. With one worker
    everything runs in this process, so breakpoints work; with more, `worker` must be a module-level
    function."""
    n, n_workers = len(tasks), min(n_workers, len(tasks))
    if n_workers <= 1:
        yield from track((worker(t) for t in tasks), step, n, unit)
        return
    with make_pool(n_workers) as pool:
        chunk = max(1, min(16, n // 256))
        yield from track(pool.map(worker, tasks, chunksize=chunk), step, n, unit)


def reduce_simulations(reduce: Callable, batch: Batch, *, donors: Sequence[str], what: Sequence[str],
                       context: Mapping, n_workers: int, step: str) -> tuple[pd.DataFrame, int]:
    """(the rows of every simulation, how many could not be read).
    reduce(simulation, its parameters, context) returns a row (dict) or several (list of dict)."""
    params = batch.params.set_index("uid", drop=False)
    uids = sorted(set(params.index) & set(batch.folders))
    worker = partial(_load_and_reduce, reduce=reduce, filament=batch.filament, donors=list(donors),
                     what=list(what), context=context)
    tasks = [(batch.folders[u], params.loc[u].to_dict()) for u in uids]
    rows, failed = [], []
    for uid, (made, error) in zip(uids, imap(worker, tasks, n_workers=n_workers, step=step)):
        if error:
            failed.append(f"{uid}: {error}")
        else:
            rows += [{"uid": uid, **row} for row in made]
    if failed:
        log("WARN", step, f"{len(failed)}/{len(uids)} simulations left out. The first: {failed[0]}")
    if not rows:
        raise ValueError("no simulation of this batch could be read"
                         + (f". The first: {failed[0]}" if failed else ""))
    return pd.DataFrame(rows), len(failed)


def _load_and_reduce(task, *, reduce, filament, donors, what, context):
    """(rows, None) or (None, error): one broken simulation does not stop the others."""
    folder, params = task
    try:
        made = reduce(load_simulation(folder, filament, donors, what), params, context)
        return made if isinstance(made, list) else [made], None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"
