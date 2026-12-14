"""Commands that build inputs and run simulations: kmerize, run, scan, grid, profile.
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


class _Removed(argparse.Action):
    """An option that no longer exists: refused with what replaces it."""

    def __init__(self, option_strings, dest, **kwargs):
        self.why = kwargs.pop("why")
        super().__init__(option_strings, dest, nargs="?", default=argparse.SUPPRESS,
                         help=argparse.SUPPRESS)

    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(f"{option_string} is gone: {self.why}")


def _scan_block(args) -> tuple[int, int, int]:
    """(points, block, first point) of a scan, from the `scan:` block of the yaml or -p/--block.
    Checked before anything is written: a wrong number of points or of shards stops here."""
    with open(args.yaml, encoding="utf-8") as fh:
        conf = (yaml.safe_load(fh) or {}).get("scan") or {}
    points = args.points if args.points is not None else conf.get("points")
    block = args.block if args.block is not None else conf.get("block", 0)
    if points is None:
        raise ValueError(f"{args.yaml} has no `scan: points:` (and no -p): add a block "
                         f"`scan: {{points: 4096, block: 0}}`, points a power of 2")
    first, _ = dsg.sobol_shard(int(points), int(block), args.shard_id, args.n_shards)
    return int(points), int(block), first


def _check_one_node(n_splits: int, what: str) -> None:
    """sherpa runs on the cores of one node. A Slurm job that holds several nodes must start one
    shard (or part) per node, with srun: refuse a job that would leave all but one node idle."""
    nodes = int(os.environ.get("SLURM_JOB_NUM_NODES") or os.environ.get("SLURM_NNODES") or 1)
    if nodes <= 1 or n_splits == nodes:
        return
    if what == "run":
        raise ValueError(f"this Slurm job holds {nodes} nodes, but `sherpa run` uses one: "
                         f"ask for --nodes=1")
    raise ValueError(f"this Slurm job holds {nodes} nodes but the study has {n_splits} {what}s: "
                     f"start one {what} per node with srun, --n-{what}s {nodes} "
                     f"(bash/submit.sh does it), or ask for --nodes=1")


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


def _add_inputs(p) -> None:
    """Inputs shared by run, scan and profile, and --cells."""
    p.add_argument("-f", "--fasta", required=True, help="genome FASTA file")
    p.add_argument("-k", "--kmerus", required=True, help="kmerus directory (`sherpa kmerize`)")
    p.add_argument("-o", "--outdir", required=True, help="output directory")
    p.add_argument("-y", "--yaml", required=True, help="YAML configuration")
    p.add_argument("-n", "--cells", type=int, metavar="N",
                   help="N cells per simulation instead of the yaml's n_cells: a quick try, "
                        "or one cell in a debugger (-n 1 -w 1). Same uid as the full run")
    p.add_argument("-A", "--aggregate", action="store_true",
                   help="aggregate the cells of each simulation once they are done")


def _add_execution(p) -> None:
    """Workers and outputs, shared by run and scan."""
    out = p.add_argument_group("execution and outputs")
    out.add_argument("-N", "--name",
                     help="name of the batch folder in OUTDIR (default: a timestamp)")
    cores = out.add_mutually_exclusive_group()
    cores.add_argument("-w", "--workers", type=int, metavar="N",
                       help="number of worker processes (default: one per physical core "
                            "this process may use; 1 runs everything in this process, "
                            "in order: breakpoints work)")
    cores.add_argument("--hyperthreads", action="store_true",
                       help="one worker per logical CPU instead of per physical core. "
                            "Measured 25 %% slower on a laptop with hyperthreading: try "
                            "it before relying on it")
    out.add_argument("-P", "--parallelize-on", action=_Removed,
                     why="the cells of every simulation now form one queue shared by "
                         "--workers processes, without mpiexec. Drop -P and mpiexec")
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
        p.add_argument("-m", "--mode", action=_Removed,
                       why="designs have their own commands: `sherpa scan` (Sobol points, was "
                           "-m qmc) and `sherpa grid` (every combination, was -m factorial)")
        _add_execution(p)

    def execute(self):

        # run: the sets of the yaml; scan: a Sobol block per shard; grid: every combination.
        args = self.args
        mode = self.mode

        shard_id         = getattr(args, "shard_id", 0)
        n_shards         = getattr(args, "n_shards", 1)
        part_id          = getattr(args, "part_id", 0)
        n_parts          = getattr(args, "n_parts", 1)

        if n_shards < 1 or shard_id < 0 or shard_id >= n_shards:
            raise ValueError(f"Invalid shard config: --shard-id={shard_id}, --n-shards={n_shards}")

        if n_parts < 1 or part_id < 0 or part_id >= n_parts:
            raise ValueError(f"Invalid part config: --part-id={part_id}, --n-parts={n_parts}")

        if self.args.workers is not None and self.args.workers < 1:
            raise ValueError(f"--workers must be >= 1 (got {self.args.workers})")
        n_workers = self.args.workers or ex.default_workers(self.args.hyperthreads)

        _check_one_node(n_shards if mode == "qmc" else n_parts if mode == "factorial" else 1,
                        {"qmc": "shard", "factorial": "part"}.get(mode, "run"))

        # Shard K of S reads the K-th of S equal blocks of the study's Sobol points.
        n_points, cursor_start = None, 0
        if mode == "qmc":
            points, block, cursor_start = _scan_block(args)
            n_points = points // n_shards

        # Parse existing parameter spaces (for additivity)
        existing_df_paths = getattr(args, "existing", [])
        existing_df_list: list[pd.DataFrame] = []
        for p in existing_df_paths:
            if not exists(p):
                raise FileNotFoundError(f"--existing file not found: {p}")
            existing_df_list.append(pd.read_csv(p, sep="\t", dtype={"uid": str}))

        existing_df = pd.concat(existing_df_list, ignore_index=True) if existing_df_list else None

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
            df_existing_params=existing_df,
            cursor_start=cursor_start,
            part_id=part_id,
            n_parts=n_parts,
        )

        if mode == "qmc" and qmc_meta is not None:
            qmc_meta.update({
                "seed_zero" : int(yaml_data["parameters"]["seed_zero"]),
                "dim"       : len([k for k, v in yaml_data["parameters"].items() if isinstance(v, list)]),
                "param_keys": [k for k, v in yaml_data["parameters"].items() if isinstance(v, list)],
                "scramble"  : True,
                "points"    : points,
                "block"     : block,
                "shard_id"  : shard_id,
                "n_shards"  : n_shards,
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


class Scan(Run):
    """
    Sample the lists of one YAML with Sobol points, then run each parameter set, n_cells cells
    each. The yaml says how many points (`scan: points:`, a power of 2: Sobol points are balanced
    only in blocks of 2^m) and which block of them (`scan: block:`, 0 then 1 to extend a study).
    Each point is snapped onto the grids of the YAML, so N points give up to N parameter sets
    (exactly N on the config/scan/ grids). Not a Saltelli design: no variance-based Sobol indices.
    Same engine and same --workers as `sherpa run`. On a cluster, S shards (a power of 2) cut
    the points into S blocks, one Slurm job each (--shard-id, --n-shards); join them with
    `sherpa merge`.
    """

    summary = "sample the lists of one YAML with Sobol points (QMC)"
    mode = "qmc"

    @staticmethod
    def add_arguments(p):
        _add_inputs(p)

        design = p.add_argument_group("sampling")
        design.add_argument("-p", "--points", type=int, metavar="N",
                            help="Sobol points of the study, a power of 2, instead of the "
                                 "yaml's `scan: points:` (a quick try: -p 16)")
        design.add_argument("--block", type=int, metavar="B",
                            help="block of points instead of the yaml's `scan: block:`: block B "
                                 "holds the points [B x N, (B+1) x N); 1 extends a study of block 0")
        design.add_argument("-E", "--existing", nargs="+", action="extend", default=[],
                            metavar="TSV",
                            help="parameter spaces already run (parameters_space.tsv or "
                                 "completed_datasets.tsv): their uids are skipped. Same "
                                 "seed_zero as the YAML. Join the batches afterwards with "
                                 "`sherpa merge`")
        design.add_argument("-m", "--mode", action=_Removed,
                            why="`sherpa scan` always samples Sobol points; for every "
                                "combination of the lists use `sherpa grid`")
        design.add_argument("-B", "--budget", action=_Removed,
                            why="use --points N, the number of Sobol points, a power of 2")
        design.add_argument("--stride", action=_Removed,
                            why="shard K reads the K-th of --n-shards equal blocks of the points")
        design.add_argument("-c", "--cursor-start", action=_Removed,
                            why="set `scan: block:` in the yaml (or --block): block B holds the "
                                "points [B x points, (B+1) x points)")

        shards = p.add_argument_group("shards (one cluster job each)")
        shards.add_argument("--shard-id", type=int, default=0, metavar="K",
                            help="index of this shard (0-based): it reads the K-th of S equal "
                                 "blocks of the points")
        shards.add_argument("--n-shards", type=int, default=1, metavar="S",
                            help="number of shards, a power of 2 (1, 2, 4, 8...): N/S points each")

        _add_execution(p)


class Grid(Run):
    """
    Run every combination of the lists of one YAML, n_cells cells each. The grid has no cap:
    its size and its number of cells are printed first. Same engine and same --workers as
    `sherpa run`. On a cluster, cut the grid into interleaved parts (--part-id, --n-parts), one
    Slurm job each; join them with `sherpa merge`.
    """

    summary = "run every combination of the lists of one YAML (factorial grid)"
    mode = "factorial"

    @staticmethod
    def add_arguments(p):
        _add_inputs(p)

        design = p.add_argument_group("grid")
        design.add_argument("-E", "--existing", nargs="+", action="extend", default=[],
                            metavar="TSV",
                            help="parameter spaces already run (parameters_space.tsv or "
                                 "completed_datasets.tsv): their uids are skipped")
        design.add_argument("-m", "--mode", action=_Removed,
                            why="`sherpa grid` always runs every combination; to sample Sobol "
                                "points use `sherpa scan`")
        design.add_argument("-B", "--budget", action=_Removed,
                            why="the grid has no cap any more: its size is printed first")

        parts = p.add_argument_group("parts (one cluster job each)")
        parts.add_argument("--part-id", type=int, default=0, metavar="P",
                           help="index of this part (0-based): the grid is cut into --n-parts "
                                "interleaved slices and this job runs slice P")
        parts.add_argument("--n-parts", type=int, default=1, metavar="M",
                           help="number of parts; their union is exactly the full grid")

        _add_execution(p)
