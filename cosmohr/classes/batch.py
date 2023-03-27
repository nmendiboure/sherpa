import pandas as pd
from typing import List
from .simulation import Simu


class Protocol(object):
    def __init__(self):
        self.seed: int = 0
        self.timepoints: int = 0
        self.nb_cells: int = 0
        self.crosslink_density: int = 0
        self.microhomology_size: int = 0
        self.singlecell_saver: int = 0
        self.profiler: bool = False
        self.progressbar: bool = False

    def get_params(self):
        return (
            self.seed,
            self.timepoints,
            self.nb_cells,
            self.crosslink_density,
            self.microhomology_size,
            self.singlecell_saver,
            self.profiler,
            self.progressbar
        )


class Batch(object):
    """
    A batch contains multiple simulation protocols
    """

    #   simulations : list of Simu, to run multiple simulations
    def __init__(self):
        self.simulations: List[Simu] = []
        self.protocol: Protocol = Protocol()

    def set_from_file(self, path: str):
        df = pd.read_csv(path, sep=',', index_col=0)
        for index, row in df.iterrows():
            self.simulations.append(
                Simu(
                    kon=row['kon'],
                    koff1=row['koff1'],
                    koff2=row['koff2'],
                    ke1=row['ke1'],
                    ke2=row['ke1'],
                    nb_rad54=int(row['nb_rad54']),
                    nb_rdh54=int(row['nb_rdh54']),
                    rad54_size=row['rad54_size'],
                    rad54_fp=row['rad54_footprint'],
                    threshold_mismatches=int(row['cutoff_mm']),
                    consecutive_mismatches=int(row['consec_mm']))
            )

