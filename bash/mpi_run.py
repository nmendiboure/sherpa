#!/usr/bin/env python
"""Run a sherpa command under MPI, with the mpiexec of the current environment.

    python bash/mpi_run.py [-n N] run -f G.fa -k KMERUS.npz -y CONF.yaml -o OUT -A -P cells

mpiexec is taken next to the Python running this script, so an IDE configuration that
only knows the interpreter (PyCharm) runs MPI without an activated shell. -n defaults to
the number of physical cores. Everything after -n is passed to `sherpa` unchanged.
"""
import os
import shutil
import subprocess
import sys


def physical_cores() -> int:
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return n
    except ImportError:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


def find_mpiexec() -> str:
    here = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    if os.access(here, os.X_OK):
        return here
    found = shutil.which("mpiexec")
    if found:
        return found
    sys.exit("mpiexec not found next to the interpreter nor on PATH (is sherpa_env the interpreter?)")


if __name__ == "__main__":
    args = sys.argv[1:]
    n = physical_cores()
    if len(args) >= 2 and args[0] in ("-n", "--np"):
        n = int(args[1])
        args = args[2:]
    if not args:
        sys.exit(__doc__)
    cmd = [find_mpiexec(), "-n", str(n), sys.executable, "-m", "sherpa.main", *args]
    print("[MPI] ::", " ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))
