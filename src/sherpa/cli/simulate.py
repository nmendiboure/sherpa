"""Commands that build inputs and run simulations: kmerize, run, scan, profile.
"""

import argparse
import cProfile
import json
from os.path import exists, join
from typing import Any

import numpy as np
import pandas as pd

import sherpa.design as dsg
import sherpa.kmerization as km
import sherpa.run.executor as ex
import sherpa.run.orchestrator as orc
from sherpa.cli.base import AbstractCommand, _exit_if_failed
from sherpa.design import _UID_IGNORE_KEYS, _next_pow2, create_dataset
from sherpa.run.prepare import prepare_simulation_data


class _Removed(argparse.Action):
    """An option that no longer exists: refused with what replaces it."""

    def __init__(self, option_strings, dest, **kwargs):
        self.why = kwargs.pop("why")
        super().__init__(option_strings, dest, nargs="?", default=argparse.SUPPRESS,
                         help=argparse.SUPPRESS)

    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(f"{option_string} is gone: {self.why}")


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

    summary = "index every k-mer of a genome on the bins of a Hi-C map: the kmerus `run` and `scan` read"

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
    To draw many parameter sets from the ranges of a YAML (QMC, factorial grid), use `sherpa scan`.
    """

    summary = "run the parameter sets of one YAML, on every core"
    mode = "sequential"

    @staticmethod
    def add_arguments(p):
        _add_inputs(p)
        p.add_argument("-m", "--mode", action=_Removed,
                       why="designs moved to `sherpa scan -m qmc|factorial`; "
                           "`sherpa run` runs the sets written in the yaml")
        _add_execution(p)

    def execute(self):

        # run: the sets of the yaml (sequential); scan: -m qmc|factorial and its options.
        args   = self.args
        mode   = getattr(args, "mode", None) or self.mode
        budget = getattr(args, "budget", 4000)
        if budget <= 0:
            raise ValueError(f"--budget must be > 0 (got {budget})")

        cursor_start_cli = getattr(args, "cursor_start", 0)
        shard_id         = getattr(args, "shard_id", 0)
        n_shards         = getattr(args, "n_shards", 1)
        stride_cli       = getattr(args, "stride", None)
        part_id          = getattr(args, "part_id", 0)
        n_parts          = getattr(args, "n_parts", 1)

        if n_shards < 1 or shard_id < 0 or shard_id >= n_shards:
            raise ValueError(f"Invalid shard config: --shard-id={shard_id}, --n-shards={n_shards}")

        if n_parts < 1 or part_id < 0 or part_id >= n_parts:
            raise ValueError(f"Invalid part config: --part-id={part_id}, --n-parts={n_parts}")

        if self.args.workers is not None and self.args.workers < 1:
            raise ValueError(f"--workers must be >= 1 (got {self.args.workers})")
        n_workers = self.args.workers or ex.default_workers(self.args.hyperthreads)

        if cursor_start_cli < 0:
            raise ValueError(f"--cursor-start must be >= 0 (got {cursor_start_cli})")

        if mode != "qmc" and (cursor_start_cli != 0 or n_shards > 1 or stride_cli is not None):
            raise ValueError("--cursor-start / --shard-id / --n-shards / --stride are only valid with -m qmc.")

        if mode != "factorial" and (part_id != 0 or n_parts > 1):
            raise ValueError("--part-id / --n-parts are only valid with -m factorial.")

        # Effective stride and cursor_start. cursor_start_cli acts as a chunk
        # offset (e.g. across successive 8-shard submissions); shard_id * stride
        # is the within-chunk offset. Both compose linearly.
        if mode == "qmc":
            stride_effective = stride_cli if stride_cli is not None else _next_pow2(int(budget * 3.0))
            cursor_start     = cursor_start_cli + shard_id * stride_effective
        else:
            stride_effective = None
            cursor_start     = 0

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

        # Decide max_n_comb per mode
        if mode == "sequential":
            max_n_comb = None  # ignored in sequential mode
        else:
            max_n_comb = budget

        list_datasets, qmc_meta = create_dataset(
            data=yaml_data,
            mode=mode,
            max_n_comb=max_n_comb,
            df_existing_params=existing_df,
            cursor_start=cursor_start,
            stride=stride_effective,
            part_id=part_id,
            n_parts=n_parts,
        )

        if mode == "qmc" and qmc_meta is not None:
            qmc_meta.update({
                "seed_zero" : int(yaml_data["parameters"]["seed_zero"]),
                "dim"       : len([k for k, v in yaml_data["parameters"].items() if isinstance(v, list)]),
                "param_keys": [k for k, v in yaml_data["parameters"].items() if isinstance(v, list)],
                "scramble"  : True,
                "shard_id"  : shard_id,
                "n_shards"  : n_shards,
                "budget"    : budget,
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

        print(f"[CMD] :: [INFO ] : {n_datasets} datasets", flush=True)
        print(f"[CMD] :: [INFO ] : {n_cells} replicates per dataset", flush=True)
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

        # Save the completed parameter space (empty at this point)
        df_complete_path = join(path_to_batch, "completed_datasets.tsv")
        df_datasets.head(0).to_csv(
            df_complete_path,
            sep="\t",
            index=False
        )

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
    Draw many parameter sets from the ranges of one YAML and run each, n_cells cells each.
      qmc: -B sets drawn on a scrambled Sobol sequence, snapped on the grids of the YAML
      factorial: every combination of the lists, refused above -B
    Same engine and same --workers as `sherpa run`. On a cluster, spread a study over several
    nodes: QMC shards (--shard-id, --n-shards) or factorial parts (--part-id, --n-parts), one
    Slurm job each, then join them with `sherpa merge`.
    """

    summary = "run a design of many parameter sets (QMC or factorial grid)"
    mode = None

    @staticmethod
    def add_arguments(p):
        _add_inputs(p)

        design = p.add_argument_group("design")
        design.add_argument("-m", "--mode", choices=["qmc", "factorial"], required=True,
                            help="how the parameter lists of the YAML are combined:\n"
                                 "  qmc: scrambled Sobol design snapped on the grids, -B points;"
                                 " not a Saltelli design (no variance-based Sobol indices)\n"
                                 "  factorial: every combination, refused above -B")
        design.add_argument("-B", "--budget", type=int, default=4000, metavar="INT",
                            help="number of parameter sets drawn in qmc mode, largest grid "
                                 "accepted in factorial mode")
        design.add_argument("-E", "--existing", nargs="+", action="extend", default=[],
                            metavar="TSV",
                            help="parameter spaces already run (parameters_space.tsv or "
                                 "completed_datasets.tsv): their uids are skipped, so the batch "
                                 "holds only new points. Same seed_zero as the YAML. Join the "
                                 "batches afterwards with `sherpa merge`")

        qmc = p.add_argument_group("qmc shards")
        qmc.add_argument("-c", "--cursor-start", type=int, default=0, metavar="CURSOR",
                         help="advance the Sobol stream by CURSOR points before drawing; to "
                              "extend a batch, pass its cursor_end (sobol_design.json)")
        qmc.add_argument("--shard-id", type=int, default=0, metavar="ID",
                         help="index of this shard (0-based): the draw starts at "
                              "CURSOR + ID * stride")
        qmc.add_argument("--n-shards", type=int, default=1, metavar="K",
                         help="number of shards in the study")
        qmc.add_argument("--stride", type=int, metavar="S",
                         help="Sobol points consumed by this draw (default: next power of 2 "
                              "of 3 x budget). Every shard of a study must share it")

        fac = p.add_argument_group("factorial parts")
        fac.add_argument("--part-id", type=int, default=0, metavar="P",
                         help="index of this part (0-based): the grid is cut into --n-parts "
                              "interleaved slices and this job runs slice P")
        fac.add_argument("--n-parts", type=int, default=1, metavar="M",
                         help="number of parts; their union is exactly the full grid")

        _add_execution(p)
