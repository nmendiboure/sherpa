"""Draw several figures at once, one process each: matplotlib draws one figure on one core.

The processes are forked, so they see the data of the figures without a copy. Where fork is
unsafe (macOS), the figures are drawn one after the other.
"""

import sys
from collections.abc import Callable
from functools import partial

from sherpa.run.executor import make_pool

_FIGURES: list[Callable[[], None]] = []      # the figures to draw, in each process


def _receive(figures: list[Callable[[], None]]) -> None:
    global _FIGURES
    _FIGURES = figures


def _draw(i: int) -> None:
    _FIGURES[i]()


class Figures:
    """The figures to draw: add(function, its arguments) each of them, then draw()."""

    def __init__(self):
        self.figures: list[Callable[[], None]] = []

    def add(self, plot: Callable, **arguments) -> None:
        self.figures.append(partial(plot, **arguments))

    def draw(self, n_workers: int) -> None:
        """An error in a figure is raised here, as if it was drawn in this process."""
        n_workers = min(n_workers, len(self.figures))
        if n_workers < 2 or not sys.platform.startswith("linux"):
            for figure in self.figures:
                figure()
            return
        with make_pool(n_workers, _receive, (self.figures,)) as pool:
            list(pool.map(_draw, range(len(self.figures))))
