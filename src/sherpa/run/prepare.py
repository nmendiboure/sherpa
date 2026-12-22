"""Everything a run needs before its first cell: parameters, genome, kmerus, filament, donors.

prepare_inputs, at the end, does it all. The checks before it refuse a wrong yaml here, once,
instead of in every cell.
"""

import os
import re
from os.path import basename, exists, join
from typing import NamedTuple

import numpy as np
import yaml

import sherpa
import sherpa.design as design
import sherpa.kmerization as km
import sherpa.model.donor as dn
import sherpa.model.filament as fl
import sherpa.model.genome as gn
import sherpa.model.kinetics as kn
from sherpa.model.engine.bridge import to_inputs
from sherpa.model.engine.compiler import signature
from sherpa.records.aggregate import plot_windows
from sherpa.records.config import check_resumable, write_config

PLOT_FORMATS = ("pdf", "png", "svg", "jpeg", "tiff", "eps")
# The keys of `plots: traj:` and `plots: aggr:`, then those that may be left out
PLOT_KEYS = {
    "traj": (("n", "list"), ()),
    "aggr": (("crosslinkers", "smoothing_dlc", "hours_4c", "smoothing_4c", "convolution_4c",
              "bin_size_4c", "list"), ("smoothing_ratio", "donor_ratios", "position_reference")),
}


class Inputs(NamedTuple):
    """What every cell of a batch shares."""

    yaml_data: dict
    kmerus_path: str
    genome: gn.Genome
    filament: fl.Filament
    donors: list[dn.Donor]
    batch_dir: str


def _log(tag: str, message: str) -> None:
    print(f"[CMD] :: [{tag:<5}] : {message}", flush=True)


# ----------------------------------------------------------------------
# The yaml
# ----------------------------------------------------------------------
def _set_n_cells(text: str, cells: int) -> str:
    """--cells: `cells` cells per simulation instead of the yaml's n_cells, comments kept."""
    if cells < 1:
        raise ValueError(f"--cells must be >= 1 (got {cells})")
    text, n = re.subn(r"^(\s*n_cells:\s*)[^#\n]*?(\s*(#.*)?)$", rf"\g<1>{cells}\g<2>", text,
                      count=1, flags=re.M)
    if n == 0:
        raise ValueError("no n_cells line in the yaml")
    _log("INFO", f"--cells: {cells} cells per simulation instead of the yaml's")
    return text


def _compare_keys(section: str, given, required, optional=()) -> None:
    """Every key is given, none is unknown: a misspelt one would be ignored."""
    problems = [f"{what}: {', '.join(sorted(keys))}" for what, keys in
                (("missing", set(required) - set(given)),
                 ("unknown", set(given) - set(required) - set(optional))) if keys]
    if problems:
        raise ValueError(f"{section} of the yaml, {'; '.join(problems)}. "
                         f"They are all described in docs/parameters.md.")


def _check_keys(yaml_data: dict) -> None:
    _compare_keys("parameters", yaml_data["parameters"], design.PARAM_TYPES)
    for section, (required, optional) in PLOT_KEYS.items():
        _compare_keys(f"plots: {section}", yaml_data["plots"][section], required, optional)
    if yaml_data["plots"]["format"] not in PLOT_FORMATS:
        raise ValueError(f"plots: format: must be one of {', '.join(PLOT_FORMATS)}, "
                         f"got {yaml_data['plots']['format']!r}")


def _check_single(params: dict) -> None:
    """The cells of a batch share their clock, their number, their seed and their filament."""
    lists = [k for k in ("n_hours", "dt", "hic_epsilon", "kmer_spacing", *design.NOT_IN_UID)
             if isinstance(params[k], list)]
    if lists:
        raise ValueError(f"{', '.join(lists)}: one value, not a list. For several, run several "
                         f"batches (-N).")


def _scan_ranges(yaml_data: dict) -> dict:
    """The yaml with the values of each range, if it is the yaml of a scan."""
    params = yaml_data["parameters"]
    if "scan" not in yaml_data:
        ranges = [k for k, v in params.items() if design.is_range(v)]
        if ranges:
            raise ValueError(f"{', '.join(ranges)}: [min, max, scale] is for `sherpa scan`, with a "
                             f"`scan:` block. Elsewhere, write the values.")
        return yaml_data
    _compare_keys("scan", yaml_data["scan"], ("values",), ("points", "block"))
    return {**yaml_data, "parameters": design.scan_values(params, yaml_data["scan"]["values"])}


def _check_moves(params: dict) -> None:
    """Refuse an unknown value of a categorical parameter, and a pair the model refuses."""
    for key, levels in design.CATEGORICAL_LEVELS.items():
        values = params[key] if isinstance(params[key], list) else [params[key]]
        bad = [v for v in values if v not in levels]
        if bad:
            raise ValueError(f"{key} must be one of {list(levels)}, got {bad}.")
    if not design.coherent(params):
        raise ValueError(
            "dloops_on_move: drop with frags_on_move: keep would let the fragments "
            "survive a jump that the D-loops, more stable, do not. Keep the D-loops "
            "too, or drop the fragments. (In a grid or a scan, such sets are skipped.)"
        )


def _extremes(value) -> tuple[float, float]:
    """(lowest, highest) of a parameter, given as one value or a list."""
    values = [float(v) for v in value] if isinstance(value, list) else [float(value)]
    return min(values), max(values)


def _check_rates(params: dict, grid: kn.TimeGrid) -> None:
    """Warn when a rate, at its highest, is too fast for the time step. Elongation has no rate:
    a fragment jumps to its wall."""
    rates = {k: _extremes(params[k])[1] for k in ("k_on", "k_off1", "k_dloop", "k_jump1_max",
                                                  "k_jump2", "k_dext", "k_clip", "k_stop")}
    # koff2 is fastest on the shortest joint, l_commit matched nt
    lengths = _extremes(params["l_ref"])[1] - _extremes(params["l_commit"])[0]
    rates["koff2(l_commit)"] = (_extremes(params["k_off2"])[1]
                                * 2.0 ** (lengths / _extremes(params["l_half"])[0]))
    grid.warn_fast_rates(rates)


def _check_onset(params: dict, filament_size: int) -> None:
    """The cut (tau_cut), the resection (v_resec) and the opening of the search (tau_open).
    Warn when most cells would never expose the whole filament."""
    slowest_cut = _extremes(params["tau_cut"])[1]
    slowest_resection = _extremes(params["v_resec"])[0]
    if _extremes(params["tau_cut"])[0] <= 0.0 or slowest_resection <= 0.0:
        raise ValueError(f"tau_cut ({params['tau_cut']} min) and v_resec "
                         f"({params['v_resec']} nt/min) must be > 0.")
    if _extremes(params["tau_open"])[0] <= 0.0:
        raise ValueError(f"tau_open ({params['tau_open']}) must be > 0 min. To open the search "
                         f"from the start, set it very small.")
    horizon = float(params["n_hours"]) * 60.0
    resected = slowest_cut + filament_size / slowest_resection
    if resected >= horizon:
        _log("WARN", f"mean full resection ({resected:.0f} min = tau_cut {slowest_cut:.0f} + "
                     f"{filament_size}nt / v_resec {slowest_resection:.0f}) >= the {horizon:.0f} min "
                     f"horizon: most cells never expose the whole filament.")


# ----------------------------------------------------------------------
# The genome and the filament
# ----------------------------------------------------------------------
def _made_with(fasta: str, kmerus: km.Kmerus) -> dict:
    """What the command line gives and the yaml does not say."""
    return {
        "sherpa": sherpa.__version__,
        "engine": signature(),
        "genome": basename(fasta),
        "genome_sha1": km.sha1_file(fasta),
        "hic_map": kmerus.meta["mcool"]["file"],
        "balanced": kmerus.meta["balanced"],
        "bin_size": kmerus.bin_size,
        "ksize": kmerus.ksize,
    }


def _load_genome(fasta: str, sha1: str, kmerus: km.Kmerus) -> gn.Genome:
    """The genome, on the bins of the kmerus. The bins without any contact are blacklisted."""
    if sha1 != kmerus.meta["fasta"]["sha1"]:
        _log("WARN", f"{fasta} differs from the fasta the kmerus was built on "
                     f"({kmerus.meta['fasta']['file']})")
    no_contact = list(np.where(np.all(kmerus.hic == 0., axis=0))[0])
    return gn.Genome(fasta_path=fasta, binsize=kmerus.bin_size, blacklist_idx=no_contact,
                     chr_bins=kmerus.chr_bins)


def _make_filament(yaml_data: dict, kmerus: km.Kmerus, genome: gn.Genome) -> fl.Filament:
    conf, params = yaml_data["filament"], yaml_data["parameters"]
    chrom, pos = conf["dsb_pos"].split(":")
    dsb_bin = f"{chrom}:{int(pos) // kmerus.bin_size * kmerus.bin_size}"
    filament = fl.Filament(name=conf["name"], sequence=conf["sequence"], ksize=kmerus.ksize,
                           kmer_spacing=params["kmer_spacing"])
    filament.setup_shared_data(kmerus=kmerus, hicmap=kmerus.hic,
                               dsb_bin_id=genome.bins_to_idx[dsb_bin],
                               hic_epsilon=params["hic_epsilon"])
    _log("INFO", f"ssDNA Rad51 filament {filament.name} of size {filament.size} created")
    return filament


# ----------------------------------------------------------------------
# All of it
# ----------------------------------------------------------------------
def prepare_inputs(yaml_path: str, fasta: str, kmerus_path: str, batch_dir: str,
                   cells: int | None = None) -> Inputs:
    """Check the yaml, build what the cells share, then create the batch folder with its
    config.yaml. `cells` replaces the yaml's n_cells."""
    with open(yaml_path, encoding="utf-8") as fh:
        text = fh.read()
    if cells is not None:
        text = _set_n_cells(text, cells)
    yaml_data = yaml.safe_load(text)
    copied_from = yaml_data.pop("made_with", None)          # the yaml is the config.yaml of a batch

    _check_keys(yaml_data)
    _check_single(yaml_data["parameters"])
    as_written = yaml_data
    yaml_data = _scan_ranges({**yaml_data, "parameters": design.typed(yaml_data["parameters"])})
    params = yaml_data["parameters"]
    _check_moves(params)
    grid = kn.build_time_grid(params)
    _log("INFO", f"{grid.n_hours} h: {grid.n_steps} steps of {grid.dt} s, "
                 f"{grid.n_dumps} dumps every {grid.dump_every} s")
    _check_rates(params, grid)
    _check_onset(params, len(yaml_data["filament"]["sequence"]))

    kmerus = km.Kmerus(kmerus_path)
    _log("INFO", f"K-mers of {kmerus.ksize} nt, bins of {kmerus.bin_size} bp")
    plot_windows(yaml_data["plots"]["aggr"], grid, kmerus.bin_size)
    made_with = _made_with(fasta, kmerus)
    if copied_from:
        for key in (k for k in made_with if made_with[k] != copied_from.get(k)):
            _log("WARN", f"{yaml_path} was made with {key} {copied_from.get(key)}, now "
                         f"{made_with[key]}: the results may differ")
    if exists(join(batch_dir, "parameters_space.tsv")):
        check_resumable(batch_dir, {**as_written, "made_with": made_with})

    genome = _load_genome(fasta, made_with["genome_sha1"], kmerus)
    filament = _make_filament(yaml_data, kmerus, genome)
    genome.set_intra_bins(filament.dsb_bin_id)
    donors = [dn.make_donor(i, conf, genome, kmerus.ksize)
              for i, conf in enumerate(yaml_data["donors"])]
    # which donor each (site, locus) pair lands in, read once for the whole run
    filament.bind_donors(donors, genome.bins_names)
    filament.engine_inputs = to_inputs(filament, genome)

    os.makedirs(batch_dir, exist_ok=True)
    write_config(batch_dir, text, made_with)
    return Inputs(yaml_data, kmerus_path, genome, filament, donors, batch_dir)
