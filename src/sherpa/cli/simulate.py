"""Commands that build inputs and run simulations: kmerize, run, profile.
"""

import cProfile
import json
from os.path import exists, join
from typing import Any

import numpy as np
import pandas as pd
from mpi4py import MPI

import sherpa.design as dsg
import sherpa.kmerization as km
import sherpa.run.orchestrator as orc
from sherpa.cli.base import AbstractCommand, _exit_if_failed
from sherpa.design import _UID_IGNORE_KEYS, _next_pow2, create_dataset
from sherpa.run.prepare import prepare_simulation_data

# MPI
COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()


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

    summary = "index every k-mer of a genome on the bins of a Hi-C map: the kmerus `run` reads"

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
        p.add_argument("-f", "--fasta", required=True, help="genome FASTA file")
        p.add_argument("-k", "--kmerus", required=True, help="kmerus directory (`sherpa kmerize`)")
        p.add_argument("-o", "--outdir", required=True, help="output directory")
        p.add_argument("-y", "--yaml", required=True, help="YAML configuration")
        p.add_argument("-A", "--aggregate", action="store_true",
                       help="aggregate the cells of each simulation once they are done")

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


class Run(AbstractCommand):
    """
    Run the simulations of one YAML: every parameter set of its design, n_cells cells each.
    On one process they run in turn; under mpiexec, -P spreads them over the ranks.
    """

    summary = "run the simulations of one YAML"

    @staticmethod
    def add_arguments(p):
        p.add_argument("-f", "--fasta", required=True, help="genome FASTA file")
        p.add_argument("-k", "--kmerus", required=True, help="kmerus directory (`sherpa kmerize`)")
        p.add_argument("-o", "--outdir", required=True, help="output directory")
        p.add_argument("-y", "--yaml", required=True, help="YAML configuration")
        p.add_argument("-A", "--aggregate", action="store_true",
                       help="aggregate the cells of each simulation once they are done")

        design = p.add_argument_group("design")
        design.add_argument("-m", "--mode", choices=["sequential", "qmc", "factorial"],
                            default="sequential",
                            help="how the parameter lists of the YAML are combined:\n"
                                 "  sequential: 1-to-1 match, lists of the same length\n"
                                 "  qmc: scrambled Sobol design snapped on the grids, -B points;"
                                 " not a Saltelli design (no variance-based Sobol indices)\n"
                                 "  factorial: every combination, refused above -B")
        design.add_argument("-B", "--budget", type=int, default=4000, metavar="INT",
                            help="number of parameter sets drawn in qmc mode, largest grid "
                                 "accepted in factorial mode; ignored in sequential mode")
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

        out = p.add_argument_group("execution and outputs")
        out.add_argument("-N", "--name",
                         help="name of the batch folder in OUTDIR (default: a timestamp)")
        out.add_argument("-P", "--parallelize-on", choices=["cells", "datasets"], metavar="ON",
                         help="cells | datasets: spread the cells of each parameter set over "
                              "the MPI ranks, or the parameter sets themselves. Required under "
                              "mpiexec -n > 1; on a single process everything runs in turn")
        out.add_argument("-C", "--compress", action="store_true",
                         help="archive each simulation folder into <uid>.tar "
                              "(unpack with `sherpa extract`)")
        out.add_argument("-K", "--keep-traj", action="store_true",
                         help="keep the records of each cell (trajectories, statistics, "
                              "occupancy). Without -K they are removed once aggregated (-A); "
                              "without -A they are kept")
        out.add_argument("-T", "--tmpdir",
                         help="scratch directory (a node's local SSD) where each simulation is "
                              "written, then archived (implies -C) and moved to OUTDIR. "
                              "With -P cells, single node only")

    def execute(self):

        # -m and -P are checked by argparse (choices), the integers typed by it.
        if self.args.parallelize_on is None and SIZE > 1:
            raise ValueError(
                "Script executed with MPI, you must choose to parallelize either on cells or datasets. "
                "Use --parallelize-on cells|datasets or run without MPI."
            )

        mode   = self.args.mode
        budget = self.args.budget
        if budget <= 0:
            raise ValueError(f"--budget must be > 0 (got {budget})")

        cursor_start_cli = self.args.cursor_start
        shard_id         = self.args.shard_id
        n_shards         = self.args.n_shards
        stride_cli       = self.args.stride
        part_id          = self.args.part_id
        n_parts          = self.args.n_parts

        if n_shards < 1 or shard_id < 0 or shard_id >= n_shards:
            raise ValueError(f"Invalid shard config: --shard-id={shard_id}, --n-shards={n_shards}")

        if n_parts < 1 or part_id < 0 or part_id >= n_parts:
            raise ValueError(f"Invalid part config: --part-id={part_id}, --n-parts={n_parts}")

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
        existing_df_paths = self.args.existing
        existing_df_list: list[pd.DataFrame] = []
        for p in existing_df_paths:
            if not exists(p):
                raise FileNotFoundError(f"--existing file not found: {p}")
            existing_df_list.append(pd.read_csv(p, sep="\t", dtype={"uid": str}))

        existing_df = pd.concat(existing_df_list, ignore_index=True) if existing_df_list else None

        # -----------------------------
        # RANK 0: prepare design & data
        # -----------------------------
        if RANK == 0:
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
            print(f"[CMD] :: [INFO ] : {SIZE} available cores", flush=True)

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

        else:
            list_datasets    = None
            list_hash        = None
            n_cells          = None
            cells_to_plots   = None
            genome           = None
            filament         = None
            donors           = None
            path_to_batch    = None
            path_to_tmp      = None
            df_datasets      = pd.DataFrame()
            df_complete_path = None

        # Broadcast as before
        list_datasets    = COMM.bcast(list_datasets, root=0)
        list_hash        = COMM.bcast(list_hash, root=0)
        n_cells          = COMM.bcast(n_cells, root=0)
        cells_to_plots   = COMM.bcast(cells_to_plots, root=0)
        genome           = COMM.bcast(genome, root=0)
        filament         = COMM.bcast(filament, root=0)
        donors           = COMM.bcast(donors, root=0)
        path_to_batch    = COMM.bcast(path_to_batch, root=0)
        path_to_tmp      = COMM.bcast(path_to_tmp, root=0)
        df_datasets      = COMM.bcast(df_datasets, root=0)
        df_complete_path = COMM.bcast(df_complete_path, root=0)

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

        _exit_if_failed(orchestrator.run())
