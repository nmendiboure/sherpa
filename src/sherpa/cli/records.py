"""Commands on the records of simulations: aggregate, compress, extract, merge."""

import os
import sys

import sherpa.records.aggregate as ag
import sherpa.records.archive as arc
from sherpa.cli.base import AbstractCommand, require, workers
from sherpa.records.merge import merge
from sherpa.run.executor import default_workers
from sherpa.run.prepare import PLOT_FORMATS


def _add_simulation(p) -> None:
    """The simulation, shared by aggregate and compress."""
    p.add_argument("-s", "--simu", required=True, metavar="SIMU_DIR",
                   help="folder of the simulation, <batch>/<uid>")


def _simulation(args) -> str:
    """The folder of -s. Its name is the uid: drop the last "/" that the shell adds."""
    require(args.simu)
    return os.path.normpath(args.simu)


def _add_batches(p) -> None:
    """The batches, shared by extract and merge."""
    p.add_argument("-b", "--batch", required=True, nargs="+", action="extend",
                   metavar="BATCH_DIR",
                   help="batches, or folders that hold some: the shards of a study are found "
                        "(-b A B or -b A -b B)")


class Aggregate(AbstractCommand):
    """
    Pool the cells of one simulation into records/aggregated/ and draw its figures. `-A` does it
    at the end of a run: this command is for a simulation run without it, or, if its records were
    kept (`-K`), to draw the figures again.
    """

    summary = "pool the cells of one simulation and draw its figures"

    @staticmethod
    def add_arguments(p):
        _add_simulation(p)
        p.add_argument("-k", "--kmerus", metavar="KMERUS",
                       help="kmerus of the simulation, only needed by the `position_*` figures")
        p.add_argument("--format", choices=PLOT_FORMATS,
                       help="format of the figures (default: the one of the yaml)")

    def execute(self):
        ag.main(simu_dir=_simulation(self.args), plot_format=self.args.format,
                kmerus_path=self.args.kmerus, n_workers=default_workers())


class Compress(AbstractCommand):
    """
    Archive one simulation into <SIMU_DIR>.tar, to share or store it. The archive is not gzipped:
    its files are already compressed. `sherpa extract` unpacks it.
    """

    summary = "archive one simulation into <uid>.tar"

    @staticmethod
    def add_arguments(p):
        _add_simulation(p)
        p.add_argument("-r", "--remove", action="store_true",
                       help="remove the folder once archived")

    def execute(self):
        arc.compress(_simulation(self.args), remove=self.args.remove)


class Extract(AbstractCommand):
    """
    Unpack the <uid>.tar of a batch, each into a folder <uid>/ next to it. Those already unpacked
    are skipped.

    WARNING: each archive is REMOVED once it is unpacked, unless --keep-tar.
    """

    summary = "unpack the <uid>.tar of a batch, in place"

    @staticmethod
    def add_arguments(p):
        _add_batches(p)
        p.add_argument("--keep-tar", action="store_true", help="keep the archives")
        p.add_argument("-w", "--workers", type=workers, metavar="N",
                       help="number of worker processes (default: one per physical core)")

    def execute(self):
        n_failed = arc.extract(self.args.batch, keep_tar=self.args.keep_tar,
                               n_workers=self.args.workers or default_workers())
        if n_failed:
            sys.exit(f"{n_failed} archive(s) could not be extracted: they are kept")


class Merge(AbstractCommand):
    """
    Put batches together, or the shards of one study, for the analyses. The simulations stay where
    they are: OUTPUT holds the tables of all of them, and manifest.tsv tells where each one is.

    Run `sherpa extract` first.
    """

    summary = "put batches or shards together for the analyses"

    @staticmethod
    def add_arguments(p):
        p.add_argument("-o", "--output", required=True, help="folder of the merged batch")
        _add_batches(p)

    def execute(self):
        merge(self.args.batch, self.args.output)
