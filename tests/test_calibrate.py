"""`sherpa calibrate` on a small grid, then compare and combine on what it wrote."""

import json
import shutil

import pandas as pd
import pytest
from helpers import read_table, sherpa, simulations

FIT = ("--stages", "fit,jointfit")          # what compare and combine read


@pytest.fixture
def batch(run, make_config):
    """Six parameter sets of 2 h."""
    return run(make_config(k_on=[0.6, 1.2, 2.4], k_dloop=[0.2, 0.4], n_cells=6), "-A", command="grid")


@pytest.fixture
def curve(tmp_path):
    """curve(lasts=2) -> the file of a curve measured at half and at the end of `lasts` hours."""
    def _write(lasts=2.0, mean=(0.1, 0.2)):
        path = tmp_path / f"curve_{lasts:g}_{mean[0]:g}.tsv"
        pd.DataFrame({"time_hour": [lasts / 2, lasts], "time_frac": [0.5, 1.0], "mean": mean,
                      "sd": [0.05, 0.1], "n": [4, 4]}).to_csv(path, sep="\t", index=False)
        return path
    return _write


def calibrate(batch, name, *options):
    sherpa("calibrate", "-b", batch, "-N", name, "-w", 1, *options)
    return batch / f"calib-{name}"


def test_every_stage(batch, curve):
    folder = calibrate(batch, "both", "--dlc", curve(), "--dle", curve(mean=(0.2, 0.5)))
    table = read_table(folder / "jointfit" / "pareto_DONOR.tsv")
    assert len(table) == 6 and {"d_dlc", "d_dle", "in_each_dlc+dle", "k_on", "k_dloop"} <= set(table)
    stages = json.loads((folder / "run_manifest.json").read_text())["stages"]
    assert [s["name"] for s in stages] == ["fit", "noisefloor", "jointfit", "posterior", "figures"]
    assert {s["status"] for s in stages} == {"ok"} and {s["n_sims"] for s in stages} == {6}
    assert list((folder / "fit").glob("*.pdf"))


def test_results_of_a_smaller_study_are_told(batch, curve, capsys, tmp_path):
    """A study can grow after its calibration: what is already done does not read the new points."""
    late = simulations(batch)[-1]
    shutil.move(late, tmp_path / late.name)
    calibrate(batch, "dlc", "--dlc", curve(), "--stages", "fit")
    shutil.move(tmp_path / late.name, late)
    told = "come from 5 sims, the batch now has 6"
    for options, expected in ((), True), (("--recompute",), False), ((), False):
        capsys.readouterr()
        calibrate(batch, "dlc", "--stages", "fit", *options)
        assert (told in capsys.readouterr().out) is expected


def test_a_curve_of_another_duration_is_refused(batch, curve):
    with pytest.raises(ValueError, match="fractions of 8 h, and the simulations last 2 h"):
        calibrate(batch, "dlc", "--dlc", curve(lasts=8.0))


def test_compare_wants_the_same_scoring(batch, curve, tmp_path):
    first = calibrate(batch, "sd", "--dlc", curve(), *FIT)
    same = calibrate(batch, "sd2", "--dlc", curve(), *FIT)
    sem = calibrate(batch, "sem", "--dlc", curve(), "--sem", *FIT)
    sherpa("compare", "-o", tmp_path / "compare", "-c", first, "-c", same)
    assert (tmp_path / "compare" / "acceptance.tsv").exists()
    with pytest.raises(ValueError, match="not scored in the same way.*use_sem"):
        sherpa("compare", "-o", tmp_path / "other", "-c", first, "-c", sem)


def test_combine_joins_the_same_parameter_sets(batch, curve, tmp_path):
    folders = [calibrate(batch, name, "--dlc", curve(mean=mean), *FIT)
               for name, mean in (("a", (0.1, 0.2)), ("b", (0.05, 0.3)))]
    sherpa("combine", "-o", tmp_path, "-N", "ab", "-c", folders[0], "-c", folders[1], "--min-common", 6)
    table = read_table(tmp_path / "combine-ab" / "combined_scores.tsv")
    assert len(table) == 6 and {"d_TINY_a.dlc", "d_TINY_b.dlc", "in_each_all"} <= set(table)
