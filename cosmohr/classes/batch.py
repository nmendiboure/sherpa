from typing import List

import classes.protocol as protocol
import classes.simulation as simulation


class Batch(object):
    """
    A batch contains multiple simulation protocols
    """

    #   simulations : list of Simu, to run multiple simulations
    def __init__(self):
        self.simulations: List[simulation.Simu] = []
        self.protocol: protocol.GlobalProtocol = protocol.GlobalProtocol()


    #   TODO : need a remake, maybe in the Simu classe directly
    # def set_from_file(self, path: str):
    #     df = pd.read_csv(path, sep=',', index_col=0)
    #     for index, row in df.iterrows():
    #         self.simulations.append(
    #             Simu(
    #                 kon=row['kon'],
    #                 koff1=row['koff1'],
    #                 koff2=row['koff2'],
    #                 ke1=row['ke1'],
    #                 ke2=row['ke1'],
    #                 nb_rad54=int(row['nb_rad54']),
    #                 nb_rdh54=int(row['nb_rdh54']),
    #                 rad54_size=row['rad54_size'],
    #                 rad54_fp=row['rad54_footprint'],
    #                 threshold_mismatches=int(row['cutoff_mm']),
    #                 consecutive_mismatches=int(row['consec_mm']))
    #         )
    #
