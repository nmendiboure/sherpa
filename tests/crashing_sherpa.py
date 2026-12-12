"""`sherpa` with one simulation made to crash, for the MPI failure tests (run under mpiexec).

SHERPA_TEST_CRASH picks the victim:
    cell=N          the cell N of every simulation raises
    k_on=X          every cell of the parameter set with k_on == X raises
The error is a KeyError on purpose: before the fix, only RuntimeError, ValueError and
TypeError were reported to the master.
"""

import os
import sys

import sherpa.classes.simulation as sm
import sherpa.main as main

key, value = os.environ["SHERPA_TEST_CRASH"].split("=")
_init = sm.Simu.__init__


def _crashing_init(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    if key == "cell" and kwargs["cell_id"] == int(value):
        raise KeyError(f"test crash on cell {value}")
    if key == "k_on" and float(kwargs["dataset"]["parameters"]["k_on"]) == float(value):
        raise KeyError(f"test crash on k_on {value}")


sm.Simu.__init__ = _crashing_init

if __name__ == "__main__":
    main.main(sys.argv[1:])
