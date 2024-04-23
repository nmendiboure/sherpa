import threading


class Singleton:
    __instance = None
    __thread_local = threading.local()

    def __new__(cls):
        if cls.__instance is None:
            cls.__instance = super(Singleton, cls).__new__(cls)
            cls.__thread_local.timepoint = 0
            cls.__thread_local.cell = 0
        return cls.__instance

    @classmethod
    def get_timepoint(cls) -> int:
        return cls.__thread_local.timepoint

    @classmethod
    def set_timepoint(cls, new_timepoint: int) -> None:
        cls.__thread_local.timepoint = new_timepoint

    @classmethod
    def get_cell(cls) -> int:
        return cls.__thread_local.cell

    @classmethod
    def set_cell(cls, new_cell: int) -> None:
        cls.__thread_local.cell = new_cell
