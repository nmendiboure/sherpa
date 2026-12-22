"""The progress of every command: one look, one colour per step.

In a terminal, a bar. Elsewhere (a file, the log of a cluster), a line every LINE_EVERY seconds: a bar
would leave there each of its redraws. The bar belongs to the main process: the workers only compute.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import sys
import time
from collections.abc import Iterable, Iterator

from tqdm import tqdm

tqdm.monitor_interval = 0       # no thread of its own: the pools fork this process
logging.getLogger("fontTools").setLevel(logging.ERROR)      # it warns about the date of a font, in the bar

COLOURS = {
    "run": "green",
    "figures": "magenta",
    "extract": "yellow",
    # importance
    "importance": "cyan",
    "forests": "green",
    "shap": "blue",
    "explain": "magenta",
    # calibrate
    "fit": "cyan",
    "fit 4c": "blue",
    "noisefloor": "yellow",
}
BOLD, PLAIN = "\033[1m", "\033[0m"
LOOK = "{desc} {percentage:3.0f}% {bar} {n_fmt}/{total_fmt} {unit}s · {elapsed} < {remaining} · {rate_fmt}"
LINE_EVERY = 30
LONGEST_LABEL = 24


def in_terminal() -> bool:
    return sys.stdout.isatty() and sys.stderr.isatty()


def say(message: str) -> None:
    """Print a line, above the bar if there is one. A worker only prints: tqdm.write takes a lock that
    a killed worker would never give back."""
    if mp.parent_process() is None:
        tqdm.write(message)
        sys.stdout.flush()
    else:
        print(message, flush=True)


def bar(step: str, total: int, unit: str, label: str | None = None) -> tqdm:
    """The bar of a step. The caller moves it (update) and closes it."""
    name = (label or step)[:LONGEST_LABEL]
    return tqdm(total=total, desc=f"{BOLD}{name:<14}{PLAIN}", unit=unit, colour=COLOURS[step],
                bar_format=LOOK, dynamic_ncols=True)


def track(items: Iterable, step: str, total: int, unit: str, label: str | None = None) -> Iterator:
    """Go through the items, showing how far it is."""
    if not total:
        yield from items
    elif in_terminal():
        with bar(step, total, unit, label) as shown:
            for item in items:
                yield item
                shown.update()
    else:
        yield from _lines(items, label or step, total, unit)


def _lines(items: Iterable, label: str, total: int, unit: str) -> Iterator:
    start = last = time.time()
    for done, item in enumerate(items, 1):
        yield item
        now = time.time()
        if now - last >= LINE_EVERY:
            say(f"[{label}] : {done}/{total} {unit}s ({100 * done / total:.0f} %) in {now - start:.0f} s")
            last = now
