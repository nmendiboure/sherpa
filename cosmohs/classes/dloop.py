import numpy as np


class Dloop(object):
    def __init__(self, uid):
        """
        A class representing a D-loop structure formed during homologous recombination.

        Attributes:
        -----------
        uid: int
            unique identifier of the Dloop object, generally is the position of the translocating rad54
        fragment_uid : int
            unique identifier of the fragment that is involved in that Dloop
        creation_time: int
            time point recorded at which the dloop has been created
        span : numpy.ndarray
            first and last position of the dloop, generally also first and last position of the fragment
        size : int
            length of the dloop, i.e., number of zipped positions
        type : str
            Says if the dloop is complete, i.e., rad54 to rad54 or rad54 to rdh54, called 'potential' donor
            of if the dloop is not finished, like rad54 to a mismatch, called 'partial' donor
        comp : str
            compositions of the dloop, such as 'rad54rad54', or '0rad54' or 'mmrad54' or 'rdh54rad54' etc.
        donor_positions : numpy.ndarray
            contains all the positions of the donor associated in that dloop
        donor_bin : str
            bin in which donor_positions belongs to

        Methods:
        ________
        deepcopy():
            Returns a copy of the current Dloop object.
        """

        self.fragment_uid: int = 0
        self.creation_time: int = 0
        self.uid: int = uid
        self.span: np.ndarray = np.array([0, 0], dtype=int)
        self.size: int = 0
        self.type: str = 'null'
        self.comp: str = 'null'
        self.donor_positions: np.ndarray = np.array([], dtype='<U24')
        self.donor_bin: str = 'null'

    def deepcopy(self):
        """
        Returns a copy of the current Dloop object.
        """
        copy_object = Dloop(uid=self.uid)
        copy_object.fragment_uid = self.fragment_uid
        copy_object.creation_time = self.creation_time
        copy_object.span = np.array(self.span, copy=True)
        copy_object.size = self.size
        copy_object.type = self.type
        copy_object.comp = self.comp
        copy_object.donor_positions = np.array(self.donor_positions, copy=True)
        copy_object.donor_bin = self.donor_bin
        return copy_object
