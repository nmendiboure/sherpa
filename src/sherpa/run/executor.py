"""Where the cells of a run are computed: how many worker processes, and the pool they form.

One worker per physical core by default; -w sets another number. Two workers per core (two
hyperthreads) can be faster: with the numba engine, on 8 cores with 2 threads each, 16 workers took
5.6 s where 8 took 7.0 s. The Python engine lost by it: on 14 cores of which 6 with 2 threads, 20
workers were 25 % slower than 14. Pinning a worker to a core gained nothing (the kernel already
spreads them), so workers are not pinned.

The cores counted are those this process may use (its affinity), not the machine's: under
Slurm they are the job's allocation (--cpus-per-task), on a laptop the whole machine.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
from concurrent.futures import Future, ProcessPoolExecutor
from typing import Any, Callable

SIBLINGS = "/sys/devices/system/cpu/cpu{}/topology/thread_siblings_list"


def usable_cpus() -> list[int]:
    """The logical CPUs this process may run on."""
    if hasattr(os, "sched_getaffinity"):                 # Linux: honours taskset and Slurm cgroups
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def physical_cores(cpus: list[int]) -> int:
    """Number of physical cores among the logical CPUs `cpus`: the hyperthreads of one core
    share one thread_siblings_list. Without that file (macOS), each CPU counts as a core."""
    cores = set()
    for cpu in cpus:
        try:
            with open(SIBLINGS.format(cpu)) as fh:
                cores.add(fh.read().strip())
        except OSError:
            return len(cpus)
    return len(cores)


def default_workers() -> int:
    """One worker per physical core this process may use."""
    return physical_cores(usable_cpus())


def make_pool(n_workers: int, initializer: Callable | None = None,
              initargs: tuple = ()) -> ProcessPoolExecutor:
    """A pool of n_workers processes, each set up by initializer(*initargs).

    Linux forks: the workers share the parent's genome, kmerus and filament copy-on-write, and
    initargs are inherited, not pickled. Python 3.14 no longer forks by default, so it is asked
    for. Elsewhere (macOS, where fork is unsafe) the platform's default: each worker unpickles
    its own copy of initargs, so it needs that much more memory.
    """
    method = "fork" if sys.platform.startswith("linux") else None
    return ProcessPoolExecutor(n_workers, mp_context=mp.get_context(method),
                               initializer=initializer, initargs=initargs)


class InlineExecutor:
    """The Executor interface run in this process, each task at submit: the one-worker case,
    so that `profile`, a debugger and the tests see every cell in the main process."""

    def __init__(self, initializer: Callable, initargs: tuple):
        initializer(*initargs)

    def submit(self, fn: Callable, *args: Any) -> Future:
        future: Future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as exc:                         # raised again by future.result()
            future.set_exception(exc)
        return future

    def shutdown(self, wait: bool = True) -> None:
        pass


def worker_id() -> int:
    """1, 2, ... in a pool worker, 0 in the main process: the tag of a worker in the logs."""
    identity = mp.current_process()._identity
    return identity[0] if identity else 0
