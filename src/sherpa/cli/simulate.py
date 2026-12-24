"""Commands that build inputs and run simulations: kmerize, run, grid, scan, profile.

grid, scan and profile are variants of run: Run.execute gives the steps, each variant replaces
those that differ (check, parameter_sets).
"""

import argparse
import cProfile
import json
import os
from datetime import datetime
from os.path import join
from pathlib import Path

import numpy as np
import yaml

import sherpa.design as design
import sherpa.kmerization as km
from sherpa.cli.base import AbstractCommand, exit_if_failed, require, workers
from sherpa.run.executor import default_workers
from sherpa.run.orchestrator import SimulationsOrchestrator
from sherpa.run.plan import Plan, write_plan
from sherpa.run.prepare import Inputs, create_batch, prepare_inputs


# ----------------------------------------------------------------------
# Options shared by several commands
# ----------------------------------------------------------------------
def _job(text: str) -> tuple[int, int]:
    """The value of --job: "3/8" -> (3, 8), job 3 of 8, counted from 1."""
    try:
        job, n_jobs = (int(x) for x in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected K/N, e.g. 3/8 (got {text!r})") from None
    if not 1 <= job <= n_jobs:
        raise argparse.ArgumentTypeError(f"jobs go from 1/{n_jobs} to {n_jobs}/{n_jobs} "
                                         f"(got {text})" if n_jobs > 0 else f"no job in {text}")
    return job, n_jobs


def _add_inputs(p) -> None:
    """Inputs shared by run, grid, scan and profile, and --cells."""
    p.add_argument("-f", "--fasta", required=True, help="genome FASTA file")
    p.add_argument("-k", "--kmerus", required=True, help="kmerus directory (`sherpa kmerize`)")
    p.add_argument("-o", "--output", required=True, help="output directory")
    p.add_argument("-y", "--yaml", required=True, help="YAML configuration")
    p.add_argument("-n", "--cells", type=int, metavar="N",
                   help="N cells per simulation instead of the yaml's n_cells: a quick try, "
                        "or one cell in a debugger (-n 1 -w 1). Same uid as the full run")
    p.add_argument("-A", "--aggregate", action="store_true",
                   help="aggregate the cells of each simulation once they are done")


def _add_job(p) -> None:
    """--job, shared by grid and scan."""
    p.add_argument("-j", "--job", type=_job, metavar="K/N",
                   help="cut the study into N parts (shards) and run only the K-th, e.g. 3/8, one "
                        "cluster node each (bash/submit.sh does it). Written in "
                        "OUTPUT/NAME/job_K (needs -N); join them with `sherpa merge`")


def _add_execution(p) -> None:
    """Workers and outputs, shared by run, grid and scan."""
    out = p.add_argument_group("execution and outputs")
    out.add_argument("-N", "--name",
                     help="name of the batch folder in OUTPUT (default: the name of the yaml and "
                          "the date)")
    out.add_argument("-w", "--workers", type=workers, metavar="N",
                     help="number of worker processes (default: one per physical core "
                          "this process may use; 1 runs everything in this process, "
                          "in order: breakpoints work)")
    out.add_argument("-C", "--compress", action="store_true",
                     help="archive each simulation folder into <uid>.tar "
                          "(unpack with `sherpa extract`)")
    out.add_argument("-K", "--keep-traj", action="store_true",
                     help="also write the files of each cell (trajectories, statistics) and "
                          "keep every record. Without -K, only one file per batch of cells, "
                          "removed once aggregated (-A)")
    out.add_argument("-T", "--tmpdir",
                     help="scratch directory (a node's local SSD) where each simulation is "
                          "written, then archived (implies -C) and moved to OUTPUT")


# ----------------------------------------------------------------------
# Steps of the commands
# ----------------------------------------------------------------------
def _read_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _scan_block(args) -> tuple[int, int, int]:
    """(points, block, first point) of a scan, from the `scan:` block of the yaml (points: or -p).
    Checked before anything is written: a wrong number of points or of jobs stops here."""
    conf = _read_yaml(args.yaml).get("scan") or {}
    points = args.points if args.points is not None else conf.get("points")
    block = conf.get("block", 0)
    if points is None:
        raise ValueError(f"{args.yaml} has no `scan: points:` (and no -p). Add, at its top:\n"
                         f"scan:\n  points: 4096   # a power of 2\n  block: 0\n  values: 16")
    first, _ = design.sobol_job(points, block, *(args.job or (1, 1)))
    return points, block, first


def _check_one_node(command: str, n_jobs: int) -> None:
    """sherpa runs on the cores of one node. A Slurm job that holds several nodes must start one
    --job per node, with srun: refuse a job that would leave all but one node idle."""
    nodes = int(os.environ.get("SLURM_JOB_NUM_NODES") or os.environ.get("SLURM_NNODES") or 1)
    if nodes <= 1 or n_jobs == nodes:
        return
    if command in ("run", "profile"):
        raise ValueError(f"this Slurm job holds {nodes} nodes, but `sherpa {command}` uses one: "
                         f"ask for --nodes=1")
    raise ValueError(f"this Slurm job holds {nodes} nodes but the study has {n_jobs} job(s): "
                     f"start one per node with srun, --job K/{nodes} "
                     f"(bash/submit.sh does it), or ask for --nodes=1")


def _log(message: str) -> None:
    print(f"[CMD] :: [INFO ] : {message}", flush=True)


def _cells_to_draw(yaml_data: dict) -> np.ndarray:
    """The cells drawn one by one (`plots: traj: n:`), always the same ones."""
    n_cells = yaml_data["parameters"]["n_cells"]
    n = min(yaml_data["plots"]["traj"]["n"], n_cells)
    return np.random.RandomState(42).choice(n_cells, n, replace=False)


# ----------------------------------------------------------------------
# The commands
# ----------------------------------------------------------------------
class Kmerize(AbstractCommand):
    """
    Create an index for each possible k-mer from a genome and a multi-resolution
    Hi-C contact map stored in a .mcool file.

    Example with 8-mers: 4**8 = 65536 possible sequences.
    Writes a kmerus directory <genome>_kmerus_k<k>_<bin>bp_<raw|balanced>/ of .npy files:
    - the genomic occurrences of every k-mer on both strands, grouped by k-mer (CSR),
      each with the Hi-C bin it falls in
    - the Hi-C matrix at the requested resolution and its bins
    See sherpa/kmerization.py for the layout.
    """

    summary = "index every k-mer of a genome on the bins of a Hi-C map: the kmerus the simulations read"

    @staticmethod
    def add_arguments(p):
        p.add_argument("-f", "--fasta", required=True, help="genome FASTA file")
        p.add_argument("-m", "--mcool", required=True, help="multi-resolution Hi-C map (.mcool)")
        p.add_argument("-o", "--output", required=True, help="directory the kmerus is written into")
        p.add_argument("--binning", default="5kb",
                       help="bin size, one resolution of the .mcool: 1kb, 5kb, 20kb ...")
        p.add_argument("--ksize", type=int, default=8, help="k-mer size")
        p.add_argument("-F", "--force", action="store_true",
                       help="overwrite an existing kmerus directory")
        p.add_argument("--plot-hic", action="store_true",
                       help="plot the Hi-C matrix used for the index")
        p.add_argument("--balanced", action="store_true",
                       help="use ICE-balanced values (the cooler's 'weight' column); "
                            "falls back to raw counts with a warning if it is missing")

    def execute(self):
        args = self.args
        km.kmerize(genome_path=args.fasta, mcool_path=args.mcool, output_dir=args.output,
                   binning=args.binning, ksize=args.ksize, use_balanced=args.balanced,
                   plot=args.plot_hic, force=args.force)


class Run(AbstractCommand):
    """
    Run the parameter sets written in one YAML, n_cells cells each. Single values make one set;
    lists of the same length are matched one to one, so lists of 3 values make 3 sets.
    All the cells form one queue that --workers processes take from: by default one process per
    physical core, and -w 1 runs everything in this process, for a debugger.
    For every combination of the lists: `sherpa grid`. To spread many sets over ranges:
    `sherpa scan`.
    """

    summary = "run the parameter sets of one YAML, on every core"

    @staticmethod
    def add_arguments(p):
        _add_inputs(p)
        _add_execution(p)

    def execute(self):
        self.check()
        inputs = self.prepare()
        plan = self.plan(inputs, self.parameter_sets(inputs))
        if not plan.uids:
            _log("nothing left to run")
            return
        args = self.args
        orchestrator = SimulationsOrchestrator(
            inputs, plan, cells_to_draw=_cells_to_draw(inputs.yaml_data),
            n_workers=args.workers or default_workers(), aggregate=args.aggregate,
            compress=args.compress, keep_traj=args.keep_traj, tmp_dir=args.tmpdir,
            show_bar=args.command == "run")
        exit_if_failed(orchestrator.run())

    @property
    def job(self) -> tuple[int, int]:
        """(K, N) of --job K/N, (1, 1) without it."""
        return getattr(self.args, "job", None) or (1, 1)

    def check(self) -> None:
        """Refuse a wrong command line before anything is written."""
        args = self.args
        for path in (args.yaml, args.fasta, args.kmerus):
            require(path)
        if getattr(args, "job", None) and not args.name:
            raise ValueError("--job needs -N: the jobs of a study share its folder")
        if args.command != "scan" and "scan" in _read_yaml(args.yaml):
            raise ValueError(f"{args.yaml} is the yaml of a scan: use `sherpa scan`")
        _check_one_node(args.command, self.job[1])

    def prepare(self) -> Inputs:
        """Load the inputs of the batch OUTPUT/NAME, or OUTPUT/NAME/job_K."""
        args = self.args
        name = getattr(args, "name", None) or \
            f"{Path(args.yaml).stem}_{datetime.now():%Y-%m-%d-%H-%M-%S}"
        if getattr(args, "job", None):
            name = join(name, f"job_{self.job[0]}")
        return prepare_inputs(args.yaml, args.fasta, args.kmerus, join(args.output, name),
                              args.cells)

    def parameter_sets(self, inputs: Inputs) -> list[dict]:
        """The sets this command makes from the yaml."""
        return design.run_sets(inputs.yaml_data)

    def plan(self, inputs: Inputs, datasets: list[dict]) -> Plan:
        """Create the batch folder: nothing is written before."""
        create_batch(inputs)
        n_cells = inputs.yaml_data["parameters"]["n_cells"]
        _log(f"{len(datasets)} parameter sets x {n_cells} cells = {len(datasets) * n_cells:,} cells")
        return write_plan(inputs.batch_dir, datasets, inputs.filament.ksize, inputs.genome.binsize)


class Grid(Run):
    """
    Run every combination of the lists of one YAML, n_cells cells each. The number of
    combinations is printed first; nothing caps it.
    On a cluster, --job 3/8 runs the third of 8 jobs.
    For many parameters at once: `sherpa scan`.
    """

    summary = "run every combination of the lists of one YAML"

    @staticmethod
    def add_arguments(p):
        _add_inputs(p)
        _add_job(p)
        _add_execution(p)

    def parameter_sets(self, inputs):
        return design.grid_sets(inputs.yaml_data, *self.job)


class Scan(Run):
    """
    Explore many parameters at once: spread N parameter sets evenly over the ranges of one YAML,
    [min, max, log] (Sobol points), n_cells cells each. N is `scan: points:` in the yaml, a power of 2;
    `scan: block: 1` runs the next N sets, to extend a finished scan.
    On a cluster, --job 3/8 runs the third of 8 equal jobs (a power of 2).
    For every combination of chosen values: `sherpa grid`.
    """

    summary = "explore many parameters: N sets spread over the ranges of one YAML (Sobol points)"

    @staticmethod
    def add_arguments(p):
        _add_inputs(p)
        p.add_argument("-p", "--points", type=int, metavar="N",
                       help="N parameter sets instead of the yaml's `scan: points:`, a power "
                            "of 2 (a quick try: -p 16)")
        _add_job(p)
        _add_execution(p)

    def check(self):
        super().check()
        self.points, self.block, self.first = _scan_block(self.args)

    def parameter_sets(self, inputs):
        """The Sobol points of this job."""
        job, n_jobs = self.job
        datasets, self.drawn = design.scan_sets(inputs.yaml_data, self.points // n_jobs, self.first)
        if self.drawn is None:
            return datasets
        params = inputs.yaml_data["parameters"]
        lists = [k for k, v in params.items() if isinstance(v, list)]
        self.drawn.update({
            "seed_zero": int(params["seed_zero"]),
            "dim": len(lists),
            "param_keys": lists,
            "scramble": True,
            "points": self.points,
            "block": self.block,
            "job": job,
            "n_jobs": n_jobs,
            "next_block": self.block + 1,      # to extend the study: the same points, this block
        })
        return datasets

    def plan(self, inputs, datasets):
        """sobol_design.json tells which points were drawn."""
        plan = super().plan(inputs, datasets)
        if self.drawn is not None:
            with open(join(inputs.batch_dir, "sobol_design.json"), "w", encoding="utf-8") as fh:
                json.dump(self.drawn, fh, indent=2)
        return plan


class Profile(Run):
    """
    Measure where the time goes in one simulation: the first parameter set of the YAML, its cells
    one after the other in this process. Writes OUTPUT/<yaml>_<date>/profiler.stats,
    to open with snakeviz or tuna. The compiled engine counts as one function.
    """

    summary = "measure where the time goes in one simulation (cProfile)"

    @staticmethod
    def add_arguments(p):
        _add_inputs(p)

    def execute(self):
        self.check()
        inputs = self.prepare()
        plan = self.plan(inputs, self.parameter_sets(inputs)[:1])
        orchestrator = SimulationsOrchestrator(inputs, plan, aggregate=self.args.aggregate)

        profiler = cProfile.Profile()
        failed = profiler.runcall(orchestrator.run)
        stats = join(inputs.batch_dir, "profiler.stats")
        profiler.dump_stats(stats)
        _log(f"open the profile with: snakeviz {stats}")
        exit_if_failed(failed)
