"""The numbers a run gives.

After a deliberate change of the model, store the new ones and commit them (docs/development.md):

    SHERPA_UPDATE_GOLDEN=1 python -m pytest tests/test_results.py -k stored
    SHERPA_UPDATE_AVERAGES=1 python -m pytest tests/test_results.py -k averages
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import AGGR, PARAMETERS
from helpers import fingerprint, read_table, simulations

from sherpa.model.kinetics import build_time_grid
from sherpa.records.aggregate import plot_windows

GOLDEN = Path(__file__).parent / "golden" / "tiny_run.json"
AVERAGES = Path(__file__).parent / "golden" / "python_averages.json"


def write_json(path, content):
    path.write_text(json.dumps(content, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    pytest.skip(f"{path.name} rewritten")


# --- Against stored results ----------------------------------------------------------------------

def test_a_seeded_run_gives_the_stored_result(run, make_config):
    """Fails on ANY change of the numbers: nothing should move with a refactoring or a new numpy."""
    sim, = simulations(run(make_config(), "-K", "-A"))
    got = {"uid": sim.name, "records": fingerprint(sim)}
    if os.environ.get("SHERPA_UPDATE_GOLDEN"):
        write_json(GOLDEN, got)
    assert got == json.loads(GOLDEN.read_text())


def test_another_seed_gives_another_result(run, make_config):
    a, b = (simulations(run(make_config(seed_zero=seed), "-K", out=str(seed)))[0]
            for seed in (1999, 2000))
    assert a.name == b.name and fingerprint(a) != fingerprint(b)


def summaries(sim) -> pd.DataFrame:
    """One row per cell: its counts and times, and its curves at half and at the end of the run."""
    rows = []
    for path in sim.glob("records/statistics/*_stats_cell_*.json"):
        row = json.loads(path.read_text())["summary"]
        curves = path.name.replace("_stats_", "_track_traj_").replace(".json", ".npz")
        with np.load(sim / "records" / "trajectories" / curves) as z:
            for name in ("n_fragments", "n_bp_total", "n_bp_ontarget", "DONOR_DLC"):
                curve = z[name]
                row |= {f"{name} half": curve[len(curve) // 2], f"{name} end": curve[-1]}
        rows.append(row)
    # "" and inf: the event never happened, count it as later than any other (2 h is 7,200 s)
    cells = pd.DataFrame(rows).drop(columns="donor_1st_dext").replace({"": 2e4, np.inf: 2e4})
    return cells.astype(float)


@pytest.mark.parametrize("on_move", ["drop anchor", "keep keep", "drop drop"])
def test_averages_match_the_python_engine(run, make_config, on_move):
    """The law of the model, whatever the order of the random draws. AVERAGES holds those of the
    Python engine, the one of sherpa 1. The seeds are fixed: always the same answer."""
    update = bool(os.environ.get("SHERPA_UPDATE_AVERAGES"))
    n_ref, n_cells = 4000, 1000
    frags, dloops = on_move.split()
    config = make_config(n_cells=n_ref if update else n_cells, frags_on_move=frags, dloops_on_move=dloops)
    sim, = simulations(run(config, "-K", "-w", 4))
    got = {name: [x.mean(), x.var()] for name, x in summaries(sim).items()}
    reference = json.loads(AVERAGES.read_text())
    if update:
        write_json(AVERAGES, reference | {on_move: got})

    assert got.keys() == reference[on_move].keys() and len(got) > 25
    z = {}
    for name, (mean, var) in got.items():
        ref_mean, ref_var = reference[on_move][name]
        error = np.sqrt(var / n_cells + ref_var / n_ref)
        z[name] = abs(mean - ref_mean) / error if mean != ref_mean else 0.0
    assert max(z.values()) < 4, sorted(z.items(), key=lambda kv: -kv[1])[:5]


# --- The clock: tables exact to a step, curves at the dumps ---------------------------------------

def test_dump_every_only_changes_the_curves(run, make_config):
    """A curve recorded less often is the same curve, with fewer points."""
    fine, coarse = (simulations(run(make_config(dump_every=s), "-A", out=str(s)))[0] for s in (2, 120))
    assert fine.name == coarse.name

    def tables(name):
        return [read_table(sim / "records" / "aggregated" / f"TINY_{name}.tsv.gz")
                for sim in (fine, coarse)]
    pd.testing.assert_frame_equal(*tables("dloops"))
    a, b = tables("summary_stats")
    exact = ~a.iloc[:, 0].str.startswith("nt_in_contact")            # an average of the dumps
    pd.testing.assert_frame_equal(a[exact], b[exact])

    for name in ("ecdf_aggr", "frac_bp_aggr", "DONOR_dlc_crosslinked_aggr", "bins_aggr", "mi_aggr"):
        a, b = (np.load(sim / "records" / "aggregated" / f"TINY_{name}.npz") for sim in (fine, coarse))
        for key in a.files:
            np.testing.assert_array_equal(a[key][::60] if a[key].ndim else a[key], b[key], key)


def test_the_curves_agree_with_the_table_of_dloops(run, make_config):
    """At each dump, the nt in D-loops of a cell are those of its D-loops present at this time."""
    sim, = simulations(run(make_config(n_cells=20), "-K"))
    dumps, seen = np.arange(61) * 120, 0
    for path in sim.glob("records/statistics/*_dloops_cell_*.npz"):
        curves = sim / "records" / "trajectories" / path.name.replace("_dloops_", "_track_traj_")
        with np.load(path) as d, np.load(curves) as t:
            if (np.maximum(d["t_disruption"], d["t_dext"]) == -1).any():
                continue                                             # still there at the end
            on_donor = d["type"] == "DONOR"
            here = (d["t_creation"][:, None] <= dumps) & (dumps < (d["t_creation"] + d["period"])[:, None])
            nt = (here * (d["size"] * on_donor)[:, None]).sum(axis=0)
            np.testing.assert_array_equal(t["DONOR_DLC"], nt)
            seen += nt.any()
    assert seen > 3


def test_the_4c_is_smoothed_over_whole_bins():
    """convolution_4c is 10 kb here: the same yaml serves for several sizes of bins."""
    grid = build_time_grid(PARAMETERS)
    bins = [plot_windows(AGGR, grid, size)["convolution_4c"] for size in (5_000, 10_000, 20_000)]
    assert bins == [2, 1, 0]
