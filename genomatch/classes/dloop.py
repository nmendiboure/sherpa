from classes.fragment import Fragment
from typing import List


class Dloop(Fragment):
    def __init__(self, time: int = 0):
        super().__init__()
        self._creation_time: int = time

    @classmethod
    def from_fragment(cls, fragment: Fragment, time: int) -> 'Dloop':
        new_dloop = cls()
        for attr, value in fragment.__dict__.items():
            setattr(new_dloop, attr, value)

        new_dloop._creation_time = time
        return new_dloop

    @property
    def creation_time(self) -> int:
        return self._creation_time
