"""How the engine is compiled.

    @inline      every small function: its body is copied into its caller, so a call costs nothing.
                 It works on the arrays it is given and returns numbers, never an array
    @allocates   the few that create arrays (new_pool, new_sites, ...), once per cell
    @compiled    the functions called from Python: machine code, kept on disk between two runs

Numba only checks the file of the @compiled function before it reads the disk again: after a
change in fragment.py it would silently run the old code. So the cache folder carries a signature
of every file of the engine: other code, other folder, new compilation.

To debug:
    NUMBA_DISABLE_JIT=1     plain Python, slow: breakpoints work
    NUMBA_BOUNDSCHECK=1     an index out of an array raises an error
"""

import hashlib
import tempfile
from pathlib import Path

import numba
import numpy as np
from numba.core import config

ENGINE = Path(__file__).parent


def signature(folder: Path = ENGINE) -> str:
    """Changes with any file of the engine, and with what else changes the machine code."""
    h = hashlib.sha256()
    h.update(f"{numba.__version__} {np.__version__} {config.BOUNDSCHECK}".encode())
    for path in sorted(folder.glob("*.py")):
        h.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def _cache_dir() -> str | None:
    """Where the machine code is kept: NUMBA_CACHE_DIR if set, else __pycache__. None if it
    cannot be written: numba would then pick a folder of its own, without the signature."""
    folder = Path(config.CACHE_DIR or ENGINE / "__pycache__") / f"sherpa-{signature()}"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tempfile.TemporaryFile(dir=folder).close()
    except OSError:
        return None
    return str(folder)


CACHE_DIR = _cache_dir()

# error_model="numpy": x / 0 gives inf, as in numpy, instead of a test at every division.
allocates = numba.njit(forceinline=True, error_model="numpy")

# _nrt=False: numba normally counts who uses each array, to free it after the last one, at every
# `cell.rows` it reads. These functions only borrow arrays that their caller keeps alive: without
# the count, the loop over a cell takes 12 ms instead of 24. Creating an array here ("NRT required
# but not enabled") does not compile; returning one inside a NamedTuple would, and must not be done.
inline = numba.njit(forceinline=True, error_model="numpy", _nrt=False)


def compiled(function):
    """Compile a function called from Python, or read it back from the disk."""
    if CACHE_DIR is None:
        return numba.njit(error_model="numpy")(function)
    # numba reads its setting here, once: put it back for the other users of numba.
    before, config.CACHE_DIR = config.CACHE_DIR, CACHE_DIR
    try:
        return numba.njit(cache=True, error_model="numpy")(function)
    finally:
        config.CACHE_DIR = before


def struct(*fields) -> np.dtype:
    """The dtype of one row of a table. np.record: `row.end` also works in plain Python."""
    return np.dtype((np.record, np.dtype(list(fields), align=True)))
