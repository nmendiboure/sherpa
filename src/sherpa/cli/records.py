"""Commands on the records of simulations: aggregate, compress, extract, merge.
"""

import os
from os.path import exists

from mpi4py import MPI

import sherpa.records.aggregate as ag
import sherpa.records.archive as arc
import sherpa.records.merge as merging
from sherpa.cli.base import AbstractCommand

# MPI
COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()


class Aggregate(AbstractCommand):
    """
    Pool the cells of one simulation into records/aggregated/ and draw its figures.
    """

    summary = "pool the cells of one simulation: DLC, DLE, 4C, D-loop sizes, plots"

    @staticmethod
    def add_arguments(p):
        p.add_argument("-s", "--simu", required=True, metavar="SIMU_DIR",
                       help="simulation directory (<batch>/<uid>)")
        p.add_argument("-f", "--format", default="pdf", help="format of the plots")
        p.add_argument("-k", "--kmerus", metavar="KMERUS",
                       help="kmerus the simulation ran on, read for its Hi-C by the 'position' plot only")
        p.add_argument("--savez", action="store_true",
                       help="no effect, kept so older command lines still parse: "
                            "the aggregated .npz files are always written")

    def execute(self):
        if RANK == 0:
            if not exists(self.args.simu):
                raise FileNotFoundError(f"Directory not found: {self.args.simu}")
            simu = self.args.simu

            format_ = self.args.format
            kmerus = self.args.kmerus
        else:
            simu, format_, kmerus = [None] * 3

        simu = COMM.bcast(simu, root=0)
        format_ = COMM.bcast(format_, root=0)
        kmerus = COMM.bcast(kmerus, root=0)

        ag.main(
            simu_dir=simu,
            plot_format=format_,
            kmerus_path=kmerus,
        )

        if RANK == 0:
            print(f"[CMD] :: [DONE ] : Aggregation completed.")


class Compress(AbstractCommand):
    """
    Archive the outputs of one simulation into <SIMU_DIR>.tar, to share or store it. The archive
    is not gzipped: its .npz are already compressed. `sherpa extract` unpacks it.
    """

    summary = "archive the outputs of one simulation into <uid>.tar"

    @staticmethod
    def add_arguments(p):
        p.add_argument("-s", "--simu", required=True, metavar="SIMU_DIR",
                       help="simulation directory (<batch>/<uid>)")
        p.add_argument("-r", "--remove", action="store_true",
                       help="remove the simulation folder once archived")

    def execute(self):
        simu_dir = self.args.simu
        rm = self.args.remove
        if not exists(simu_dir):
            raise FileNotFoundError(f"Directory not found: {simu_dir}")
        arc.compress(folder=simu_dir, rm=rm)
        print(f"[CMD] :: [DONE ] : Compression completed.")


class Merge(AbstractCommand):
    """
    Merge multiple batches of simulations into a single analysis-ready directory.

    Simulations are NOT relocated. A manifest.tsv records, per uid, the absolute
    sim_path of its extracted <uid>/ directory plus provenance (shard / hpc layout,
    chunk, shard). The final completed_datasets.tsv is the concatenation of every
    leaf's completed_datasets.tsv.

    Run `sherpa extract` first: the loader reads each sim from its <uid>/ directory.
    Leaf batches are auto-detected under each -b directory whatever the nesting depth
    (flat HPC run, or shard_*/ sub-directories of a sliding-cursor QMC study), so the
    same command works for both layouts.
    """

    summary = "merge batches or shards into one analysis-ready directory (manifest.tsv)"

    @staticmethod
    def add_arguments(p):
        p.add_argument("-o", "--output", required=True,
                       help="directory of the merged batch: completed_datasets.tsv, "
                            "parameters_space.tsv, manifest.tsv, config.yaml")
        p.add_argument("-b", "--batch", required=True, nargs="+", action="extend",
                       metavar="BATCH_DIR",
                       help="batch directories to merge (-b A B or -b A -b B), each scanned "
                            "recursively for its leaf batches")

    def execute(self):
        outdir     = self.args.output
        batch_dirs = self.args.batch

        if not outdir:
            raise ValueError("You must provide an output directory with -o / --output.")
        if not batch_dirs:
            raise ValueError("You must provide at least one batch directory with -b / --batch.")

        merging.merge_simulations(
            batch_roots=[os.path.abspath(b) for b in batch_dirs],
            output_dir=outdir,
        )


class Extract(AbstractCommand):
    """
    Extract <uid>.tar simulation archives (or older <uid>.tar.gz) in place, each into a sibling <uid>/
    directory (<leaf>/<uid>/records/...), so the loader can read them straight from
    disk without going through the archive.

    Leaf batches are auto-detected under each -b directory whatever the nesting depth
    (flat HPC run, or shard_*/ sub-directories), exactly like `merge`. Extraction is
    idempotent (already-extracted sims are skipped) and parallel.

    WARNING: by default each archive is REMOVED once it has extracted successfully
    (per-archive, only on success). Pass --keep-tar to keep the archives.
    """

    summary = "extract <uid>.tar archives in place, into <uid>/ directories"

    @staticmethod
    def add_arguments(p):
        p.add_argument("-b", "--batch", required=True, nargs="+", action="extend",
                       metavar="BATCH_DIR",
                       help="batch directories to scan for archives (-b A B or -b A -b B)")
        p.add_argument("--keep-tar", action="store_true",
                       help="keep each archive; by default it is deleted once extracted")
        p.add_argument("--workers", type=int,
                       help="process-pool size for the extraction (default: one per CPU)")

    def execute(self):
        batch_dirs = self.args.batch
        keep_tar   = self.args.keep_tar

        workers    = self.args.workers

        if not batch_dirs:
            raise ValueError("You must provide at least one batch directory with -b / --batch.")

        arc.extract_simulations(
            batch_roots=[os.path.abspath(b) for b in batch_dirs],
            keep_tar=keep_tar,
            workers=workers,
        )
