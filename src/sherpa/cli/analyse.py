"""Commands that analyse a batch: importance, calibrate, compare, combine.
"""

import os
import re

import sherpa.cli.base as base_mod
from sherpa.cli.base import AbstractCommand


class Compare(AbstractCommand):
    """
    Compare N ALREADY-CALIBRATED batches as a calibration chain.

    A calibration campaign is a sequence of batches, each drawn inside what the previous one
    taught us (yaml/X/Lys2-LY-X1 -> X2 -> X3): X2's ranges come from X1's posterior, X3's from
    X2's. Every batch's own calib-<name>/ folder says how good THAT batch is; none of them says the
    campaign is converging. This does, and nothing else here does.

    What is compared is a CALIBRATION of each batch, not the batch: pass each batch's
    calib-<name>/ folder. They must be calibrations on the same experiments (checked against each
    folder's calibration.yaml, file content included), so their chi^2 are distances to one data set.

    Independent of the pipeline: it re-streams nothing and re-scores nothing, only reading what
    `sherpa calibrate` already wrote (fit/*_scores*.tsv, posterior/accepted_*.tsv,
    run_manifest.json, calibration.yaml) plus each batch's completed_datasets.tsv. Three
    10 000-sim batches compare in seconds. Run `sherpa calibrate` on every batch first.

    It writes thirteen standalone figures into -o, flat, each at its own size and none of them
    carrying a methods note (the caption is written by hand):

        chi2_top_p_swarm              the top-p% chi^2 per observable and batch, in units of each
                                      observable's own chi^2_{95%} so the four share one axis --
                                      centre AND dispersion, shown rather than summarised
        acceptance_yield              the share of each design that is acceptable, per observable
                                      and for all of them at once
        constraint_chain              per parameter, what is left of the ORIGINAL uncertainty
                                      (X0 = the first batch's prior) at each link, splitting what
                                      the YAML narrowed from what the data pinned
        constraint_chain_top_p        the same, the second stage read at a FIXED selectivity
        joint_chi2_top_p              the same top-p%, on the summed chi^2 over all four
        chi2_distribution_full_design the whole design, not its best p%
        prior_narrowing               the ranges the YAML chain actually drew from
        constraint_by_acceptance_set  which observable carries each parameter's constraint
        pca_spectrum_chain            the same constraint read JOINTLY: what is left of the
                                      reference design's spread along each principal direction of
                                      each link. A posterior can be a thin tilted sheet -- every
                                      parameter still free, one combination pinned -- and every
                                      figure above reads it as unconstrained
        pca_spectrum_chain_prior      how much of that joint collapse the YAML had already made
        pca_free_directions           the spectrum as one number: how many directions' worth of
                                      the original freedom each link still has
        pca_loadings_chain            which parameter COMBINATION each link pinned
        pca_stiff_plane_chain         each link's best fits in one fixed plane, so the narrowing
                                      and the re-centring are separable

    plus the tables they are drawn from -- chi2_top_p.tsv, acceptance.tsv, entropy_chain.tsv,
    entropy_by_set.tsv, pca_spectrum.tsv, pca_loadings.tsv, batches.tsv -- and
    compare_manifest.json, which carries the headline numbers and the provenance of every batch
    compared.

    The PCA figures are measured on the parameters that vary in EVERY batch, the only space a
    cross-batch covariance is defined on; the ones a later batch froze are named in the log.

    Batches are compared IN THE ORDER GIVEN, which must be the chain order: the first one is X0,
    the design nothing had been learned from yet, and every entropy is read against it.
    """

    summary = "compare the calibrations of several batches (a calibration chain)"

    @staticmethod
    def add_arguments(p):
        p.add_argument("-o", "--output", required=True,
                       help="directory of the tables and figures")
        p.add_argument("-c", "--calib", required=True, nargs="+", action="extend",
                       metavar="CALIB_DIR",
                       help="two or more calibration folders (<batch>/calib-<name>) in chain "
                            "order: the first is the reference design X0")
        p.add_argument("--p_point", "--p-point", dest="p_point", type=float, default=5.0,
                       metavar="PCT",
                       help="percentage of each batch's OWN ranking kept as the best fits, per "
                            "observable (a percentage: the batches differ in size)")
        p.add_argument("--set", default="all",
                       help="acceptance set the entropy chain reads "
                            "(posterior/accepted_<SET>_<donor>.tsv); 'all' is the conjunction "
                            "of every observable")
        p.add_argument("--donor",
                       help="donor to compare (default: the first donor of each batch)")
        p.add_argument("--labels",
                       help="comma-separated display names, one per -c (default: from the "
                            "directory names, in2p3_batch_qmc_X2100_merged -> X2100)")

    def execute(self):
        from sherpa.analysis.compare import report
        from sherpa.analysis.compare.config import CompareConfig

        calibs = self.args.calib
        if len(calibs) < 2:
            raise ValueError("Comparing needs at least two calibrations: "
                             "-c <batch>/calib-<name> -c <batch>/calib-<name> ...")
        for c in calibs:
            base_mod.check_if_exists(c)

        donor = self.args.donor
        labels = self.args.labels
        labels = None if labels is None else [s.strip() for s in labels.split(",")]

        p_point = self.args.p_point
        if not 0.0 < p_point <= 100.0:
            raise ValueError(f"--p_point must lie in (0, 100] (got {p_point})")

        cfg = CompareConfig(calib_dirs=[os.path.abspath(c) for c in calibs],
                            output=self.args.output, labels=labels, donor=donor,
                            p_point=p_point, posterior_set=self.args.set)
        report.run(cfg)


class Combine(AbstractCommand):
    """
    Which theta reproduce SEVERAL constructs at once -- e.g. DLC L, DLC LY and DLC L500.

    Each construct is first calibrated on its own data, in its own batch
    (`sherpa calibrate -b Lys2_L-M -n DLC_JS --dlc ...`). This reads those calibration folders
    back, keeps the theta simulated in EVERY batch, and tells which of them every construct
    accepts: per observable, per construct, everything but one construct (which construct is the
    odd one out), and everything at once -- strict conjunction and summed chi^2. Then one ABC
    posterior per set, and per construct its own top-K theta drawn on every construct.

    Theta are matched by uid, the hash of the model parameters (n_cells and seed_zero excluded;
    the filament is not a parameter). Batches run from ONE `parameters` block -- e.g. the
    yaml/X/*_X0100.yaml family -- simulate the same theta under the same uid. A theta missing from
    one batch drops out; under --min-common common theta the combination is refused, since the
    batches were then drawn from different designs.

    Nothing is re-scored: it reads fit/, jointfit/ and calibration.yaml of each calibration, so it
    runs in seconds. Written to OUTPUT/combine-NAME/: combination.yaml (what is combined, the
    experiments by content), combined_scores.tsv (every common theta, ranked on the summed chi^2),
    acceptance.tsv, posterior/, acceptance_cascade.pdf, top_by_construct/ and
    combine_manifest.json. Re-running a NAME on other calibrations or data is refused.

    top_by_construct/ holds, per construct L, top<K>_on_<L>.tsv -- the K theta best on L alone
    (rank_on_<L>), with their chi^2, ratio to threshold and acceptance on every observable of
    every construct -- and top<K>_on_<L>_curves.pdf: those theta on L in red, the same theta
    on the other constructs in blue. With --same-y, every panel of one observable shares its y
    scale (all DLC panels on one axis, all DLE on another).
    """

    summary = "theta that reproduce several constructs at once (L, LY, L500 ...)"

    @staticmethod
    def add_arguments(p):
        p.add_argument("-o", "--output", required=True,
                       help="root of the combinations; writes OUTPUT/combine-NAME/")
        p.add_argument("-n", "--name", required=True,
                       help="name of this combination (e.g. L_LY_L500_JS)")
        p.add_argument("-c", "--calib", required=True, nargs="+", action="extend",
                       metavar="CALIB_DIR",
                       help="two or more calibration folders (<batch>/calib-<name>), "
                            "one per construct")
        p.add_argument("--labels",
                       help="comma-separated construct labels, one per -c (default: each "
                            "batch's filament name)")
        p.add_argument("--min-common", type=int, default=30, metavar="N",
                       help="fewest theta that must be simulated in every batch")
        p.add_argument("--top", type=int, default=10, metavar="K",
                       help="per construct, how many of its best theta are drawn on every "
                            "construct")
        p.add_argument("--same-y", action="store_true",
                       help="in top_by_construct/, one y scale per observable across "
                            "constructs (default: each panel its own)")

    def execute(self):
        from sherpa.analysis.combine import CombineConfig, run

        calibs = self.args.calib
        if len(calibs) < 2:
            raise ValueError("Combining needs at least two calibrations: "
                             "-c <batch>/calib-<name> -c <batch>/calib-<name> ...")
        for c in calibs:
            base_mod.check_if_exists(c)
        name = self.args.name.strip()
        if name.startswith("combine-"):
            name = name[len("combine-"):]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", name):
            raise ValueError(f"-n '{name}': use letters, digits and _ . + - only")
        labels = self.args.labels
        labels = [x.strip() for x in labels.split(",")] if labels else None
        min_common, top = self.args.min_common, self.args.top
        run(CombineConfig(calib_dirs=[os.path.abspath(c) for c in calibs], name=name,
                          output_root=os.path.abspath(self.args.output), labels=labels,
                          min_common=min_common, top_n=top,
                          same_y=self.args.same_y))


def _run_analysis(cfg, registry, sel, recompute):
    """Pick the stages named in -s (or all of them, in order) and run them on one analysis."""
    from sherpa.analysis.pipeline.orchestrator import AnalysisOrchestrator

    classes = {c.name: c for c in registry}
    sel = (sel or "all").strip().lower()
    if sel in ("all", ""):
        chosen = list(registry)
    else:
        names = [x.strip() for x in sel.split(",") if x.strip()]
        unknown = [n for n in names if n not in classes]
        if unknown:
            raise ValueError(f"Unknown stage(s) {unknown}. Choose from {list(classes)} or 'all'.")
        chosen = [classes[n] for n in names]
    AnalysisOrchestrator(cfg, [c() for c in chosen], recompute=recompute).run()


class Importance(AbstractCommand):
    """
    What the parameters do to the MODEL: per-parameter sensitivity of the simulated observables
    (validation: trivial sanity + interactions). Uses no experimental data, so a batch has ONE
    importance analysis, whatever it is calibrated on, written to <batch>/importance/.

      importance   streams every sim once into metrics_table.tsv (cached; --recompute re-streams),
                   then fits one random forest per observable -> importance_table.tsv. --explain
                   adds SHAP beeswarm + 2-way PDP deep-dives (explain.pdf)
      figures      every importance figure, next to the tables

    Both stages always run, in that order; a stage whose outputs already exist is skipped
    unless --recompute.

    A sequential orchestrator drives the stages (no MPI); the only parallelism is the per-sim
    process pool inside the streaming stage, so `-t 1` gives a fully in-process,
    PyCharm/pydev-debuggable run. Every knob lives in analysis/pipeline/config.py.
    """

    summary = "what the parameters do to the model: per-parameter sensitivity, no experiment"

    @staticmethod
    def add_arguments(p):
        p.add_argument("-b", "--batch", required=True,
                       help="merged dir (manifest.tsv) or an extracted batch dir")
        p.add_argument("-o", "--output",
                       help="root holding the analyses; writes OUTPUT/importance/ "
                            "(default: the batch dir)")
        p.add_argument("-t", "--threads", type=int, default=8,
                       help="worker processes; 1 = serial and debuggable")
        p.add_argument("--explain", action="store_true",
                       help="also write SHAP beeswarm + 2-way PDP deep-dives (explain.pdf)")
        p.add_argument("--recompute", action="store_true",
                       help="re-run stages even if their outputs already exist")

    def execute(self):
        from sherpa.analysis.pipeline import stages as st
        from sherpa.analysis.pipeline.config import AnalysisConfig

        batch = self.args.batch
        base_mod.check_if_exists(batch)
        cfg = AnalysisConfig(batch_dir=batch, output_root=self.args.output,
                             n_threads=self.args.threads,
                             explain=self.args.explain)
        _run_analysis(cfg, st.IMPORTANCE_STAGES, "all", self.args.recompute)


class Calibrate(AbstractCommand):
    """
    Calibrate a batch against ONE set of experiments, into its own folder <batch>/calib-<NAME>/.
    A batch can carry as many calibrations as there are data sets to fit (calib-DLC_JS,
    calib-DLC_DLE_AP-4C_AD404, ...); each is independent of the others and of importance/.

      fit          distance of each sim to every experiment given (DLC, DLE, 4C-2h, 4C-4h), each
                   scored SEPARATELY; DLC alone or DLE alone is a complete calibration
      noisefloor   how finely the best fits can be ranked (diagnostic: gates nothing)
      jointfit     which theta are acceptable, per observable and per combination
      posterior    ABC posteriors over the design parameters, one per acceptance set: per
                   parameter the most-likely value + spread + how constrained the data leaves it,
                   with its covariance PCA (sloppy spectrum)
      figures      every calibration figure, each into its stage's folder. Presentation only, so
                   `-s figures --recompute` redraws them from the cached tables in seconds

    The folder records what it was calibrated on (calibration.yaml: each experiment's path and
    sha256, and the scoring settings). Running the same NAME on other files or settings is
    refused -- pick another NAME, or pass --recompute to overwrite it. Leaving every experiment
    (and --dlc-smoothing-k) out reuses the recorded ones, so `calibrate -b B -n NAME -s figures`
    redraws a calibration without retyping its files.
    """

    summary = "calibrate a batch against one set of experiments, into <batch>/calib-NAME/"

    @staticmethod
    def add_arguments(p):
        p.add_argument("-b", "--batch", required=True,
                       help="merged dir (manifest.tsv) or an extracted batch dir")
        p.add_argument("-n", "--name", required=True,
                       help="name of this calibration -> folder calib-NAME (e.g. DLC_JS)")
        p.add_argument("-s", "--stages", default="all",
                       help="'all', or a comma list of {fit,noisefloor,jointfit,posterior,figures}")
        exp = p.add_argument_group("experiments (each scored on its own)")
        exp.add_argument("--dlc", metavar="TSV", help="experimental WT DLC")
        exp.add_argument("--dle", metavar="TSV", help="experimental WT DLE")
        exp.add_argument("--4c2h", dest="exp_4c_2h", metavar="TSV",
                         help="donorless 4C profile at 2 h")
        exp.add_argument("--4c4h", dest="exp_4c_4h", metavar="TSV",
                         help="donorless 4C profile at 4 h")
        exp.add_argument("--sem", action="store_true",
                         help="score the WT curves with sd/sqrt(n) where n > 1, instead of the sd")
        exp.add_argument("--dlc-smoothing-k", type=int, metavar="K",
                         help="half-width of the moving average applied to each SIMULATED DLC "
                              "curve; 0 = raw (default: the value calib-NAME recorded, else 20)")
        p.add_argument("-o", "--output",
                       help="root holding the analyses; writes OUTPUT/calib-NAME/ "
                            "(default: the batch dir)")
        p.add_argument("-t", "--threads", type=int, default=8,
                       help="worker processes; 1 = serial and debuggable")
        p.add_argument("--recompute", action="store_true",
                       help="re-run stages even if their outputs already exist; if the "
                            "experiments or settings differ from calib-NAME's record, the "
                            "folder is wiped and redone from fit")

    def execute(self):
        from sherpa.analysis.pipeline import stages as st
        from sherpa.analysis.pipeline.config import CALIB_PREFIX, AnalysisConfig

        batch = self.args.batch
        base_mod.check_if_exists(batch)
        name = self.args.name.strip()
        if name.startswith(CALIB_PREFIX):          # -n calib-DLC_JS and -n DLC_JS are the same
            name = name[len(CALIB_PREFIX):]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", name):
            raise ValueError(f"-n '{name}': use letters, digits and _ . + - only "
                             f"(it becomes the folder name {CALIB_PREFIX}{name})")
        exps = {"--dlc": self.args.dlc, "--dle": self.args.dle,
                "--4c2h": self.args.exp_4c_2h, "--4c4h": self.args.exp_4c_4h}
        for f in exps.values():
            if f:
                base_mod.check_if_exists(f)
        k = self.args.dlc_smoothing_k
        cfg = AnalysisConfig(batch_dir=batch, calib_name=name,
                             exp_dlc=exps["--dlc"], exp_dle=exps["--dle"],
                             exp_4c_2h=exps["--4c2h"], exp_4c_4h=exps["--4c4h"],
                             use_sem=self.args.sem, k_smoothing=k,
                             output_root=self.args.output,
                             n_threads=self.args.threads)
        _run_analysis(cfg, st.CALIBRATION_STAGES, self.args.stages,
                      self.args.recompute)
