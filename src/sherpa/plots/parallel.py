"""Draw several figures at once, one process each: matplotlib draws one figure on one core.

The processes are forked, so they see the data of the figures without a copy. Where fork is
unsafe (macOS), the figures are drawn one after the other.
"""

import sys
from collections.abc import Callable
from functools import partial
from typing import Any

from sherpa.progress import track
from sherpa.run.executor import make_pool

_FIGURES: list[Callable[[], Any]] = []      # the figures to draw, in each process


def _receive(figures: list[Callable[[], Any]]) -> None:
    global _FIGURES
    _FIGURES = figures


def _draw(i: int) -> Any:
    return _FIGURES[i]()


class Figures:
    """The figures to draw: add(function, its arguments) each of them, then draw()."""

    def __init__(self):
        self.figures: list[Callable[[], Any]] = []

    def add(self, plot: Callable, **arguments) -> None:
        self.figures.append(partial(plot, **arguments))

    def draw(self, n_workers: int, show: bool = True) -> list:
        """What each function returns, in the order they were added. An error in a figure is raised
        here, as if it was drawn in this process. show: with a progress bar."""
        n = len(self.figures)

        def shown(made):
            return list(track(made, "figures", n, "figure") if show else made)

        n_workers = min(n_workers, n)
        if n_workers < 2 or not sys.platform.startswith("linux"):
            return shown(figure() for figure in self.figures)
        with make_pool(n_workers, _receive, (self.figures,)) as pool:
            return shown(pool.map(_draw, range(n)))
