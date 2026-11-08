"""
The output folder of a run: same files as a classic run, read back by the classic loader, and the
reduced model imports nothing from the classic outside validation/.
"""

import glob
from os.path import dirname, join
from types import SimpleNamespace as NS

import numpy as np
import pytest

import sherpa.reduced
from sherpa.classic.analysis.io import loader
from sherpa.common import aggr
from sherpa.reduced.outputs import metrics, records
from test_nuclear import P, run_toy


def construct(C, n_bins=5):
    z = np.ones(n_bins)
    C.q = np.full((n_bins, len(C.donors)), 0.01)
    C.contacts = np.ones((n_bins, n_bins)) / n_bins
    C.qmap = type("Q", (), {"bin_pairs": np.ones(n_bins), "z": z, "__len__": lambda s: n_bins,
                            "meta": {"stats": {"donors": [{"name": d, "bins": [1]} for d in C.donors]}}})()
    C.hicmap = NS(bin_chr=np.array([1, 1, 2, 2, 2]), resolution=5000, names=lambda: [f"1:{i * 5000}" for i in range(n_bins)])
    return C


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("uid") / "abcd")
    res, C = run_toy(dict(P, r_dext=0.5, r_jump1_max=2.5, tau_open=1.0, n_hours=8.0), n=300, record=True)
    C = construct(C)
    T = NS(bp_background=500.0)
    meta = records.save(res, C, T, {"r_on": 1.0}, out, "F", plots=True)
    return out, res, C, meta


def test_same_files_as_a_classic_run(run):
    out, *_ = run
    got = {f.split("/")[-1] for f in glob.glob(join(out, "records/aggregated/*"))}
    assert got == {"F_summary_stats.tsv.gz", "F_dloops.tsv.gz", "F_mi_aggr.npz", "F_D_dlc_raw.npz", "F_D_dlc_crosslinked_aggr.npz",
                   "F_frac_bp_aggr.npz", "F_bins_aggr.npz", "F_4c_profiles_aggr.npz", "F_ecdf_aggr.npz"}
    assert glob.glob(join(out, "abcd.yaml")) and glob.glob(join(out, "bins_meta.yaml"))
    assert len(glob.glob(join(out, "plots/*"))) > 10


def test_the_classic_loader_reads_it(run):
    out, res, *_ = run
    sim = loader.load_simulation("abcd", dirname(out), "F", donors=["D"], what=["dlc", "dlc_raw", "ecdf", "4c", "mi", "dloops", "bins"])
    assert sim.error in (None, "")
    assert set(sim.dlc["D"]) >= {1, 500}
    assert sim.dlc_raw["D"].shape[0] == 300


def test_curves_match_the_run(run):
    out, res, *_ = run
    z = np.load(join(out, "records/aggregated/F_D_dlc_crosslinked_aggr.npz"))
    assert z["arr1"][::60] == pytest.approx(metrics.dlc(res), rel=1e-5)
    e = np.load(join(out, "records/aggregated/F_ecdf_aggr.npz"))["D_t_recombination"]
    assert e[-1] == pytest.approx(np.isfinite(res.t_ext[0]).mean())


def test_dloop_contacts_are_the_dlc():
    # the D-loop contact curve and the DLC curve count the same bp
    res, C = run_toy(dict(P, r_stop=0.0, r_dext=0.02, r_jump1_max=2.5, tau_open=1.0, n_hours=2.0), record=True)
    C = construct(C)
    df = records.dloop_table(res, C, res.n_steps)
    held = records.dloop_contacts(res, C, df["period"].to_numpy(), res.n_steps // 60, 5)
    assert held.sum(axis=1)[1:] == pytest.approx(res.dlc[0][:, :-1].sum(axis=0)[1:], rel=0.05, abs=200)


def test_two_donors_with_ratios(tmp_path):
    res, C = run_toy(dict(P, r_dext=0.5, r_jump1_max=2.5, tau_open=1.0, n_hours=8.0), n=300, donors=("A", "B"), record=True)
    C = construct(C)
    out = str(tmp_path / "uid")
    records.save(res, C, NS(bp_background=500.0), {}, out, "F", {"donor_ratios": ["A/B"]})
    assert glob.glob(join(out, "records/aggregated/F_B_dlc_raw.npz"))
    assert glob.glob(join(out, "plots/*A*B*"))


def test_crosslink_capture_is_the_classic():
    assert aggr.crosslink_capture(500, 500) == pytest.approx(1 - np.exp(-1))
    assert aggr.crosslink_capture(500, 1) == 500


def test_no_classic_outside_validation():
    root = dirname(sherpa.reduced.__file__)
    bad = [f for f in glob.glob(join(root, "**", "*.py"), recursive=True)
           if "/validation/" not in f and "sherpa.classic" in open(f).read()]
    assert not bad


def test_dle_times_follow_the_step():
    res, _ = run_toy(dict(P, dt=1.0))
    _, t = metrics.dle(res)
    assert t[1] - t[0] == pytest.approx(1.0)


def test_set_of_the_command_line(tmp_path):
    from sherpa.reduced import run
    path = tmp_path / "c.yaml"
    path.write_text("parameters: {}\nfilament: {name: LY}\n")
    p = run.read(path, ["shed_frags=false", "l_min=14", "r_on=2"])[0]
    assert p["shed_frags"] is False and p["l_min"] == 14 and p["r_on"] == 2.0
    for bad in ("shed_frags=maybe", "l_min=abc", "nope=1", "r_on"):
        with pytest.raises(SystemExit):
            run.read(path, [bad])


def test_a_full_folder_is_not_written_over(tmp_path):
    from sherpa.reduced import run
    (tmp_path / "old").write_text("x")
    with pytest.raises(SystemExit, match="not empty"):
        run.main(["-y", "y", "-W", "w", "-Q", "q", "-H", "h", "-o", str(tmp_path)])
