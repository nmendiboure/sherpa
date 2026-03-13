from __future__ import annotations

import numpy as np
from numpy import uint8, uint32
from numpy.typing import NDArray


class Occupancy(object):
    """Occupancy class of the filament"""

    def __init__(self, n_tp: int, capture: int, flt_size: int, flt_name: str):
        self._n_timepoints: int  = n_tp
        self._capture_every: int = capture
        self._filament_size: int = flt_size
        self._filament_name: str = flt_name

        self.mat: NDArray[uint8] = np.zeros((n_tp // capture, flt_size), dtype=uint8)

    @property
    def n_timepoints(self) -> int:
        return self._n_timepoints

    @property
    def capture_every(self) -> int:
        return self._capture_every

    def save(
        self, c_id: int, path: str, rad54mat: NDArray[uint32], rdh54mat: NDArray[uint32]
    ) -> None:
        """ " Save the occupancy matrix"""

        # save the occupancy matrix
        matrix = {
            "occupancy": self.mat,
            "rad54": rad54mat,
            "rdh54": rdh54mat,
            "filament_size": np.array([self._filament_size]),
            "filament_name": np.array([self._filament_name]),
            "cell_id": np.array([c_id]),
            "timepoints": np.array([self._n_timepoints]),
            "capture_every": np.array([self._capture_every]),
        }
        np.savez_compressed(path, **matrix)
