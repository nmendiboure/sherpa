import src.genomatch.classes.fragment as f


class Dloop(f.Fragment):
    def __init__(self, time: int = 0):
        super().__init__()
        self.creation_time: int = time

    @classmethod
    def from_fragment(cls, fragment: f.Fragment, time: int) -> 'Dloop':
        new_dloop = cls()
        for attr, value in fragment.__dict__.items():
            setattr(new_dloop, attr, value)

        new_dloop.creation_time = time
        return new_dloop
