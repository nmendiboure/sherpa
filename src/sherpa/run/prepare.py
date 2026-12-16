"""Everything a run needs before its first cell: parameters, genome, kmerus, filament, donors.
"""

import os
import re
import shutil
from datetime import datetime
from os.path import join

import numpy as np
import yaml

import sherpa.design as dsg
import sherpa.kmerization as km
import sherpa.model.filament as fl
import sherpa.model.genome as gn
import sherpa.model.kinetics as kn
from sherpa.design import _coherent


def _require(path: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")


def _override_n_cells(yaml_data: dict, cells: int, batch_yaml: str) -> None:
    """--cells: run `cells` cells per simulation instead of the yaml's n_cells. The copy of the
    yaml in the batch says so too, comments kept. n_cells is not part of the uid."""
    if cells < 1:
        raise ValueError(f"--cells must be >= 1 (got {cells})")
    yaml_data["parameters"]["n_cells"] = cells
    with open(batch_yaml, encoding="utf-8") as fh:
        text = fh.read()
    text, n = re.subn(r"^(\s*n_cells:\s*)[^#\n]*?(\s*(#.*)?)$", rf"\g<1>{cells}\g<2>", text,
                      count=1, flags=re.M)
    if n == 0:
        raise ValueError(f"no n_cells line in {batch_yaml}")
    with open(batch_yaml, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"[CMD] :: [INFO ] : --cells: {cells} cells per simulation instead of the yaml's",
          flush=True)


def prepare_simulation_data(args):
    """Common setup for the run, scan and profile commands."""
    now = datetime.now()
    current_time = now.strftime("%Y-%m-%d-%H-%M-%S")

    path_to_yaml   = str(args.yaml)
    path_to_fasta  = str(args.fasta)
    path_to_kmerus = str(args.kmerus)
    path_to_outdir = str(args.outdir)
    path_to_tmpdir = getattr(args, "tmpdir", None)
    batch_name      = getattr(args, "name", None)
    if batch_name:
        path_to_batch = join(path_to_outdir, batch_name)
    else:
        path_to_batch = join(path_to_outdir, current_time)

    _require(path_to_yaml)
    _require(path_to_fasta)
    _require(path_to_kmerus)
    os.makedirs(path_to_batch, exist_ok=True)
    shutil.copy(path_to_yaml, path_to_batch)

    with open(path_to_yaml, encoding="utf-8") as yaml_file:
        yaml_data = yaml.safe_load(yaml_file)

    cells = getattr(args, "cells", None)
    if cells is not None:
        _override_n_cells(yaml_data, cells, join(path_to_batch, os.path.basename(path_to_yaml)))

    kmerus: km.Kmerus = km.Kmerus(path_to_kmerus)
    ksize = kmerus.ksize
    binning = kmerus.bin_size
    print("[CMD] :: [INFO ] : K-mer size:", ksize, flush=True)
    print("[CMD] :: [INFO ] : Binning size:", binning, flush=True)
    if km.sha1_file(path_to_fasta) != kmerus.meta["fasta"]["sha1"]:
        print(f"[CMD] :: [WARN ] : {path_to_fasta} differs from the fasta the kmerus was built on "
              f"({kmerus.meta['fasta']['file']})", flush=True)

    hicmap: np.ndarray = kmerus.hic
    chr_bins: list[str] = kmerus.chr_bins
    zero_contacts_bins: list[int] = list(np.where(np.all(hicmap == 0., axis=0))[0])

    # Creating genome — use cooler bins directly so indices match the kmer/hic matrices
    genome: gn.Genome = gn.Genome(
        fasta_path=path_to_fasta,
        binsize=binning,
        blacklist_idx=zero_contacts_bins,
        chr_bins=chr_bins,
    )

    # Creating filament
    flt_conf                = yaml_data["filament"]
    flt_name, flt_sequence  = flt_conf["name"], flt_conf["sequence"]
    dsb_chr, dsb_pos        = flt_conf["dsb_pos"].split(":")
    dsb_bin                 = dsb_chr + ":" + str(int(dsb_pos) // binning * binning)
    dsb_bin_idx             = genome.bins_to_idx[dsb_bin]

    params                  = yaml_data["parameters"]

    # Yamls written up to 1.2.1 have no k_off2, and say l_mid for l_ref and reject_stringency_S
    # for s_mm: refuse them here, not in every cell.
    missing = [k for k in ("k_off2", "l_ref", "s_mm") if k not in params]
    if missing:
        raise ValueError(
            f"{' and '.join(missing)} missing from the yaml: D-loop reversal has its own rate, "
            "k_off2, at the matched length l_ref (formerly l_mid), and no longer follows k_dext; "
            "s_mm (formerly reject_stringency_S) is its factor per mismatch. "
            "k_off2 = k_dext with l_ref = the old l_mid gives the rates of 1.2.1."
        )

    # ------------------------------------------------------------------
    # Time grid. build_time_grid resolves capture_every from either
    # capture_every_min (preferred) or capture_every (legacy steps),
    # raises if both are present and inconsistent, and snaps n_timepoints
    # to a multiple of capture_every. We echo all derived values back into
    # params so parameters_space.tsv / aggregate / plots see concrete ints.
    # ------------------------------------------------------------------
    time_grid               = kn.build_time_grid(params)
    n_timepoints            = time_grid.n_timepoints
    capture_every           = time_grid.capture_every
    params["n_timepoints"]      = n_timepoints
    params["capture_every"]     = capture_every
    params["capture_every_min"] = capture_every * time_grid.dt_minutes

    kmer_spacing            = params["kmer_spacing"]
    hic_epsilon             = params["hic_epsilon"]

    print(
        f"[CMD] :: [INFO ] : Time grid -> n_hours={time_grid.n_hours}"
        f" (eff={time_grid.effective_n_hours:.4f}), "
        f"dt={time_grid.dt_seconds}s ({time_grid.dt_minutes:.4f} min), "
        f"n_timepoints={n_timepoints}, "
        f"capture_every={capture_every} steps "
        f"(= {params['capture_every_min']:.2f} min)",
        flush=True,
    )

    # Calibration diagnostics: emitted once here, not per Simu,
    # to keep the logs readable. Elongation has no rate (a fragment jumps
    # to its wall), so there is no per-step Bernoulli to check. For Sobol sweeps where a rate is a
    # list, we diagnose the worst-case value to catch grid boundaries.
    def _worst_case(v):
        if isinstance(v, list):
            return max(float(x) for x in v) if v else 0.0
        return float(v)

    for key, levels in dsg.CATEGORICAL_LEVELS.items():
        vals = params.get(key)
        vals = vals if isinstance(vals, list) else [vals]
        bad = [v for v in vals if str(v).strip().lower() not in levels]
        if bad:
            raise ValueError(f"{key} must be one of {list(levels)}, got {bad}.")
    fixed_move = {k: str(params[k]).strip().lower() for k in ("frags_on_move", "dloops_on_move")
                  if k in params and not isinstance(params[k], list)}
    if len(fixed_move) == 2 and not _coherent(fixed_move):
        raise ValueError(
            "dloops_on_move: drop with frags_on_move: keep would let the fragments "
            "survive a jump that the D-loops, more stable, do not. Keep the D-loops "
            "too, or drop the fragments. (In a sweep, such points are skipped.)"
        )

    bernoulli_rates: dict[str, float] = {
        k: _worst_case(params[k])
        for k in ("k_on", "k_off1",
                  "k_dloop", "k_jump1_max", "k_jump2", "k_dext", "k_clip", "k_stop")
        if k in params
    }
    # koff2 is fastest on the shortest clean joint (l_commit matched nt).
    if all(k in params for k in ("k_off2", "l_commit", "l_ref", "l_half")):
        def _lowest(v):
            return min(float(x) for x in v) if isinstance(v, list) else float(v)
        bernoulli_rates["koff2(l_commit)"] = (
            _worst_case(params["k_off2"])
            * 2.0 ** ((_worst_case(params["l_ref"]) - _lowest(params["l_commit"]))
                      / _lowest(params["l_half"]))
        )
    # strict_rates (YAML, default False): when True a "severe" tau-leaping
    # bias (mu >= 0.5) raises here and aborts the run at setup instead of
    # silently producing >20%-biased trajectories. Recommended for sweeps.
    strict_rates = bool(params.get("strict_rates", False))
    time_grid.diagnose_rates(bernoulli_rates, strict=strict_rates)

    # Filament onset (t_cut ~ Exp(tau_cut), then a resection front that
    # exposes the tract from its 3' end at v_resec) and the opening of the
    # cis confinement. A non-positive tau makes the exponential degenerate;
    # a tract still unresected at the horizon silently yields a run where
    # most of it never searches rather than an error.
    def _extremes(v):
        vals = [float(x) for x in v] if isinstance(v, list) else [float(v)]
        return min(vals), max(vals)

    cut_tau_lo, cut_tau_hi = _extremes(params["tau_cut"])
    resec_lo, _            = _extremes(params["v_resec"])
    tau_open_lo, _         = _extremes(params["tau_open"])
    if cut_tau_lo <= 0.0 or resec_lo <= 0.0:
        raise ValueError(
            f"tau_cut ({params['tau_cut']} min) and v_resec "
            f"({params['v_resec']} nt/min) must be > 0."
        )
    if tau_open_lo <= 0.0:
        raise ValueError(
            f"tau_open ({params['tau_open']}) must be > 0 min. It is the "
            f"Hill midpoint of the cis-confinement gate; 0 would divide by "
            f"zero at t = t_cut. To disable the gate, set it very small."
        )
    horizon_min = float(params["n_hours"]) * 60.0
    # Mean time to a fully resected tract = mean(t_cut) + size/v_resec; tau
    # IS the mean of an exponential. flt_sequence is in scope here (read
    # from the YAML above).
    resected_avg_hi = cut_tau_hi + len(flt_sequence) / resec_lo
    if resected_avg_hi >= horizon_min:
        print(
            f"[PRP] :: [WARN ] : mean full resection ({resected_avg_hi:.0f} min = "
            f"tau_cut {cut_tau_hi:.0f} + {len(flt_sequence)}nt / v_resec "
            f"{resec_lo:.0f}) >= the {horizon_min:.0f} min horizon: most cells "
            f"never expose the whole filament.",
            flush=True,
        )

    filament: fl.Filament = fl.Filament(
        name=flt_name,
        sequence=flt_sequence,
        ksize=ksize,
        kmer_spacing=kmer_spacing,
        n_timepoints=n_timepoints,
        capture_every=capture_every,
    )

    filament.setup_shared_data(
        kmerus=kmerus,
        hicmap=hicmap,
        dsb_bin_id=dsb_bin_idx,
        hic_epsilon=hic_epsilon
    )
    filament.freeze_shared_arrays()

    # Creating donor(s)
    donors: list[gn.Donor] = []
    donors_conf: list[dict] = yaml_data["donors"]
    for donor_idx, d in enumerate(donors_conf):
        new_donor           = gn.Donor.default()
        new_donor.id        = donor_idx
        new_donor.name      = d["name"]
        new_donor.chr       = d["chr"]
        new_donor.strand    = d["strand"]
        new_donor.start     = d["start"]
        new_donor.end       = d["end"]
        new_donor.set_positions(bin_size=binning, genome=genome, k_size=ksize)
        donors.append(new_donor)
    # Which donor each (site, locus) pair lands in, read once for the whole run
    filament.bind_donors(donors, genome.bins_names)

    print(f"[CMD] :: [INFO ] : ssDNA Rad51 filament {filament.name} of size {filament.size} created", flush=True)
    return yaml_data, genome, filament, donors, ksize, binning, path_to_batch, path_to_tmpdir
