"""Commands that build inputs and run simulations: kmerize, run, grid, scan, profile.
"""

import argparse
import cProfile
import json
import os
from os.path import exists, join
from typing import Any

import numpy as np
import pandas as pd
import yaml

import sherpa.design as dsg
import sherpa.kmerization as km
import sherpa.run.executor as ex
import sherpa.run.orchestrator as orc
from sherpa.cli.base import AbstractCommand, _exit_if_failed
from sherpa.design import _UID_IGNORE_KEYS, create_dataset
from sherpa.run.prepare import prepare_simulation_data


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


def _scan_block(args) -> tuple[int, int, int]:
    """(points, block, first point) of a scan, from the `scan:` block of the yaml (points: or -p).
    Checked before anything is written: a wrong number of points or of jobs stops here."""
    with open(args.yaml, encoding="utf-8") as fh:
        conf = (yaml.safe_load(fh) or {}).get("scan") or {}
    points = args.points if args.points is not None else conf.get("points")
    block = int(conf.get("block", 0))
    if points is None:
        raise ValueError(f"{args.yaml} has no `scan: points:` (and no -p): add a block "
                         f"`scan: {{points: 4096, block: 0}}`, points a power of 2")
    first, _ = dsg.sobol_job(int(points), block, *(args.job or (1, 1)))
    return int(points), block, first


def _check_one_node(command: str, n_jobs: int) -> None:
    """sherpa runs on the cores of one node. A Slurm job that holds several nodes must start one
    --job per node, with srun: refuse a job that would leave all but one node idle."""
    nodes = int(os.environ.get("SLURM_JOB_NUM_NODES") or os.environ.get("SLURM_NNODES") or 1)
    if nodes <= 1 or n_jobs == nodes:
        return
    if command == "run":
        raise ValueError(f"this Slurm job holds {nodes} nodes, but `sherpa run` uses one: "
                         f"ask for --nodes=1")
    raise ValueError(f"this Slurm job holds {nodes} nodes but the study has {n_jobs} job(s): "
                     f"start one per node with srun, --job K/{nodes} "
                     f"(bash/submit.sh does it), or ask for --nodes=1")


def _add_inputs(p) -> None:
    """Inputs shared by run, grid, scan and profile, and --cells."""
    p.add_argument("-f", "--fasta", required=True, help="genome FASTA file")
    p.add_argument("-k", "--kmerus", required=True, help="kmerus directory (`sherpa kmerize`)")
    p.add_argument("-o", "--outdir", required=True, help="output directory")
    p.add_argument("-y", "--yaml", required=True, help="YAML configuration")
    p.add_argument("-n", "--cells", type=int, metavar="N",
                   help="N cells per simulation instead of the yaml's n_cells: a quick try, "
                        "or one cell in a debugger (-n 1 -w 1). Same uid as the full run")
    p.add_argument("-A", "--aggregate", action="store_true",
                   help="aggregate the cells of each simulation once they are done")


def _add_job(p) -> None:
    """--job, shared by grid and scan."""
    p.add_argument("-j", "--job", type=_job, metavar="K/N",
                   help="cut the study into N jobs and run only the K-th, e.g. 3/8, one cluster "
                        "job each. Written in OUTDIR/NAME/job_K (needs -N); join the jobs with "
                        "`sherpa merge`")


def _add_execution(p) -> None:
    """Workers and outputs, shared by run, grid and scan."""
    out = p.add_argument_group("execution and outputs")
    out.add_argument("-N", "--name",
                     help="name of the batch folder in OUTDIR (default: a timestamp)")
    out.add_argument("-w", "--workers", type=int, metavar="N",
                     help="number of worker processes (default: one per physical core "
                          "this process may use; 1 runs everything in this process, "
                          "in order: breakpoints work)")
    out.add_argument("-C", "--compress", action="store_true",
                     help="archive each simulation folder into <uid>.tar "
                          "(unpack with `sherpa extract`)")
    out.add_argument("-K", "--keep-traj", action="store_true",
                     help="keep the records of each cell (trajectories, statistics, "
                          "occupancy). Without -K they are removed once aggregated (-A); "
                          "without -A they are kept")
    out.add_argument("-T", "--tmpdir",
                     help="scratch directory (a node's local SSD) where each simulation is "
                          "written, then archived (implies -C) and moved to OUTDIR")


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
        p.add_argument("-b", "--binning", required=True,
                       help="bin size, one resolution of the .mcool: 1000bp, 1kb, 5kb, 20kb ...")
        p.add_argument("-g", "--genome", required=True, help="genome FASTA file")
        p.add_argument("-m", "--mcool", required=True, help="multi-resolution Hi-C map (.mcool)")
        p.add_argument("-o", "--output", required=True, help="directory the kmerus is written into")
        p.add_argument("-k", "--ksize", type=int, default=8, help="k-mer size")
        p.add_argument("-F", "--force", action="store_true",
                       help="overwrite an existing kmerus directory")
        p.add_argument("--plot-hic", action="store_true",
                       help="plot the Hi-C matrix used for the index")
        p.add_argument("--balanced", action="store_true",
                       help="use ICE-balanced values (the cooler's 'weight' column); "
                            "falls back to raw counts with a warning if it is missing")

    def execute(self):
        km.kmerize(
            genome_path=self.args.genome,
            mcool_path=self.args.mcool,
            ksize=self.args.ksize,
            force=self.args.force,
            binning=self.args.binning,
            plot=self.args.plot_hic,
            output_dir=self.args.output,
            use_balanced=self.args.balanced,
        )


class Run(AbstractCommand):
    """
    Run the parameter sets written in one YAML, n_cells cells each. Single values make one set;
    lists of the same length are matched one to one, so lists of 3 values make 3 sets.
    All the cells form one queue that --workers processes take from: by default one process per
    physical core, and -w 1 runs everything in this process, for a debugger.
    To draw many parameter sets from the lists of a YAML: `sherpa scan` (Sobol points) or
    `sherpa grid` (every combination).
    """

    summary = "run the parameter sets of one YAML, on every core"
    mode = "sequential"

    @staticmethod
    def add_arguments(p):
        _add_inputs(p)
        _add_execution(p)

    def execute(self):

        # run: the sets of the yaml; grid: every combination; scan: Sobol points.
        args = self.args
        mode = self.mode
        job, n_jobs = getattr(args, "job", None) or (1, 1)

        if args.workers is not None and args.workers < 1:
            raise ValueError(f"--workers must be >= 1 (got {args.workers})")
        n_workers = args.workers or ex.default_workers()

        _check_one_node(args.command, n_jobs)
        if getattr(args, "job", None):
            if not args.name:
                raise ValueError("--job needs -N: the jobs of a study share its folder")
            args.name = join(args.name, f"job_{job}")

        # Job K of N reads the K-th of N equal blocks of the study's Sobol points.
        n_points, cursor_start = None, 0
        if mode == "qmc":
            points, block, cursor_start = _scan_block(args)
            n_points = points // n_jobs

        # -----------------------------
        # prepare design & data
        # -----------------------------
        (yaml_data,
         genome,
         filament,
         donors,
         ksize,
         binning,
         path_to_batch,
         path_to_tmp) = prepare_simulation_data(self.args)

        list_datasets, qmc_meta = create_dataset(
            data=yaml_data,
            mode=mode,
            n_points=n_points,
            cursor_start=cursor_start,
            job=job if mode == "factorial" else 1,
            n_jobs=n_jobs if mode == "factorial" else 1,
        )

        if mode == "qmc" and qmc_meta is not None:
            qmc_meta.update({
                "seed_zero" : int(yaml_data["parameters"]["seed_zero"]),
                "dim"       : len([k for k, v in yaml_data["parameters"].items() if isinstance(v, list)]),
                "param_keys": [k for k, v in yaml_data["parameters"].items() if isinstance(v, list)],
                "scramble"  : True,
                "points"    : points,
                "block"     : block,
                "job"       : job,
                "n_jobs"    : n_jobs,
                # to extend the study: the same points, the next block
                "next_block": block + 1,
            })
            sidecar = join(path_to_batch, "sobol_design.json")
            with open(sidecar, "w", encoding="utf-8") as fh:
                json.dump(qmc_meta, fh, indent=2)
            print(f"[CMD] :: [INFO ] : Sobol design metadata written to {sidecar}", flush=True)

        n_datasets = len(list_datasets)
        n_cells = yaml_data["parameters"]["n_cells"]
        n_cells_to_plot = yaml_data["plots"]["traj"]["n"]

        if n_cells_to_plot > n_cells:
            n_cells_to_plot = n_cells

        np.random.seed(42)
        cells_to_plots = np.random.choice(n_cells, n_cells_to_plot, replace=False)

        print(f"[CMD] :: [INFO ] : {n_datasets} parameter sets x {n_cells} cells = "
              f"{n_datasets * n_cells:,} cells", flush=True)
        print(f"[CMD] :: [INFO ] : {n_cells_to_plot} individual trajectories to plot : {cells_to_plots}", flush=True)
        print(f"[CMD] :: [INFO ] : {n_workers} worker process(es)", flush=True)

        list_hash: list[str] = []
        rows: list[dict[str, Any]] = []
        used_uids: set[int] = set()
        for i in range(n_datasets):
            params = list_datasets[i]["parameters"]
            sub_params = {k: v for k, v in params.items() if k not in _UID_IGNORE_KEYS}
            uid = dsg.get_unique_hashuid(data=sub_params, used=used_uids)
            list_hash.append(uid)
            row = {"uid": uid, **params}
            rows.append(row)

        df_datasets: pd.DataFrame = pd.DataFrame(rows)
        df_datasets["ksize"]   = ksize
        df_datasets["binning"] = binning

        df_datasets = df_datasets.sort_values(
            by="uid", ascending=True
        ).reset_index(drop=True)

        # Save full parameter space
        df_space_path = join(path_to_batch, "parameters_space.tsv")
        df_datasets.to_csv(
            df_space_path,
            sep="\t",
            index=False,
        )
        print(f"[CMD] :: [INFO ] : Full simulation plan written to {df_space_path}", flush=True)

        # The same command again on the same batch resumes it: the sets already in
        # completed_datasets.tsv are kept and skipped, the others run (again).
        df_complete_path = join(path_to_batch, "completed_datasets.tsv")
        done: set[str] = set()
        if exists(df_complete_path):
            done = set(pd.read_csv(df_complete_path, sep="\t", dtype={"uid": str})["uid"])
            done &= set(list_hash)
        if done:
            keep = [i for i, uid in enumerate(list_hash) if uid not in done]
            list_datasets = [list_datasets[i] for i in keep]
            list_hash = [list_hash[i] for i in keep]
            print(f"[CMD] :: [INFO ] : resuming {path_to_batch}: {len(done)} parameter sets "
                  f"already completed, {len(list_hash)} to run", flush=True)
            if not list_hash:
                print("[CMD] :: [INFO ] : nothing left to run", flush=True)
                return
        else:
            df_datasets.head(0).to_csv(df_complete_path, sep="\t", index=False)

        orchestrator = orc.SimulationsOrchestrator(
            args=self.args,
            list_datasets=list_datasets,
            list_hash=list_hash,
            n_cells=n_cells,
            cells_to_plots=cells_to_plots,
            genome=genome,
            filament=filament,
            donors=donors,
            path_to_batch=path_to_batch,
            path_to_tmp=path_to_tmp,
            df_datasets=df_datasets,
            df_complete_path=df_complete_path,
            n_workers=n_workers,
        )

        _exit_if_failed(orchestrator.run())


class Grid(Run):
    """
    Run every combination of the lists of one YAML, n_cells cells each. The number of
    combinations is printed first; nothing caps it.
    On a cluster, --job 3/8 runs the third of 8 jobs.
    For many parameters at once: `sherpa scan`.
    """

    summary = "run every combination of the lists of one YAML"
    mode = "factorial"

    @staticmethod
    def add_arguments(p):
        _add_inputs(p)
        _add_job(p)
        _add_execution(p)


class Scan(Run):
    """
    Explore many parameters at once: spread N parameter sets evenly over the lists of one YAML
    (Sobol points), n_cells cells each. N is `scan: points:` in the yaml, a power of 2;
    `scan: block: 1` runs the next N sets, to extend a finished scan.
    On a cluster, --job 3/8 runs the third of 8 equal jobs (a power of 2).
    For every combination of the lists: `sherpa grid`.
    """

    summary = "explore many parameters: N sets spread over the lists of one YAML (Sobol points)"
    mode = "qmc"

    @staticmethod
    def add_arguments(p):
        _add_inputs(p)
        p.add_argument("-p", "--points", type=int, metavar="N",
                       help="N parameter sets instead of the yaml's `scan: points:`, a power "
                            "of 2 (a quick try: -p 16)")
        _add_job(p)
        _add_execution(p)


class Profile(AbstractCommand):
    """
    Profile one simulation.
    """

    summary = "profile one simulation (cProfile, for snakeviz or tuna)"

    @staticmethod
    def add_arguments(p):
        _add_inputs(p)

    def execute(self):
        (yaml_data,
         genome,
         filament,
         donors,
         ksize,
         binning,
         path_to_batch,
         path_to_tmp) = prepare_simulation_data(self.args)

        list_datasets, _ = create_dataset(data=yaml_data, mode="sequential")
        n_cells = yaml_data["parameters"]["n_cells"]

        np.random.seed(42)
        cells_to_plots = np.array([])

        params = list_datasets[0]["parameters"]
        sub_params = {k: v for k, v in params.items() if k not in _UID_IGNORE_KEYS}
        list_hash = [dsg.get_unique_hashuid(data=sub_params)]
        rows = [{"uid": list_hash[0], **params}]

        df_datasets: pd.DataFrame = pd.DataFrame(rows)
        df_datasets["ksize"] = ksize
        df_datasets["binning"] = binning

        df_datasets = df_datasets.sort_values(
            by="uid", ascending=True
        ).reset_index(drop=True)

        ## Save the full parameter space
        df_space_path = join(path_to_batch, "parameters_space.tsv")
        df_datasets.to_csv(
            df_space_path,
            sep="\t",
            index=False,
        )
        print(f"[CMD] :: [INFO ] : Full simulation plan written to {df_space_path}", flush=True)

        ## Save the completed parameter space (empty at this point)
        df_complete_path = join(path_to_batch, "completed_datasets.tsv")
        df_datasets.head(0).to_csv(
            df_complete_path,
            sep="\t",
            index=False
        )

        print("#############################")
        print("#####  START PROFILING ######")
        print("#############################")
        profiler = cProfile.Profile()
        profiler.enable()

        orchestrator = orc.SimulationsOrchestrator(
            args=self.args,
            list_datasets=list_datasets,
            list_hash=list_hash,
            n_cells=n_cells,
            cells_to_plots=cells_to_plots,
            genome=genome,
            filament=filament,
            donors=donors,
            path_to_batch=path_to_batch,
            path_to_tmp=path_to_tmp,
            df_datasets=df_datasets,
            df_complete_path=df_complete_path,
        )

        failed = orchestrator.run()
        profiler.disable()
        profiler.dump_stats(join(path_to_batch, "profiler.stats"))
        print("#############################")
        print("######  END PROFILING ######")
        print("#############################")
        print(f"[CMD] :: [DONE ] : Profiling completed. Stats saved to {join(path_to_batch, 'profiler.stats')}")
        print(f"[CMD] :: [TIPS ] : Use 'snakeviz or tuna {join(path_to_batch, 'profiler.stats')}' to visualize the profiling results.")
        _exit_if_failed(failed)
