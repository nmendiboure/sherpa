"""The yamls of config/: sherpa accepts them, and they follow one naming rule:
<donors>_<filament>[__<param>...].yaml.

The folder is the command (run, scan, grid), the donors name the genome (S288c-<donors>.fa), the
filament is the yaml's filament.name, and a grid names its swept parameters by their yaml keys.
"""

import re
import subprocess
from pathlib import Path

import pytest
import yaml

import sherpa.design as design
import sherpa.run.prepare as prepare
from sherpa.model.kinetics import build_time_grid
from sherpa.records.aggregate import plot_windows

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
GENOMES = ROOT / "resources" / "genomes"

NAME_RE = re.compile(
    r"^(?P<donors>[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)"
    r"_(?P<filament>[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)"
    r"(?P<params>(?:__[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*)*)\.yaml$"
)

YAMLS = sorted(CONFIG.glob("*/*.yaml"))


def _id(path):
    return f"{path.parent.name}/{path.name}"


def load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def swept(path):
    """{parameter: its values, or its range in a scan} for the lists of the yaml."""
    return {k: v for k, v in load(path)["parameters"].items() if isinstance(v, list)}


every_yaml = pytest.mark.parametrize("path", YAMLS, ids=_id)
every_scan = pytest.mark.parametrize("path", sorted((CONFIG / "scan").glob("*.yaml")), ids=_id)


def test_config_has_only_the_three_command_folders():
    assert {p.name for p in CONFIG.iterdir()} == {"run", "scan", "grid"}
    assert not list(CONFIG.glob("*.yaml")) and not list(CONFIG.glob("*/*/"))
    assert YAMLS


@every_yaml
def test_sherpa_accepts_it(path):
    """What `sherpa run` checks before its first cell, with every size of bins in use."""
    data = load(path)
    prepare._check_keys(data)
    data = prepare._scan_ranges(data)
    prepare._check_moves(data["parameters"])
    for bin_size in (1_000, 5_000, 20_000):
        plot_windows(data["plots"]["aggr"], build_time_grid(data["parameters"]), bin_size)


@every_yaml
def test_name_follows_the_rule(path):
    m = NAME_RE.match(path.name)
    assert m, "not <donors>_<filament>[__<param>...].yaml"
    assert m["filament"] == load(path)["filament"]["name"], "the filament of the name is filament.name"
    named, lists = {p for p in m["params"].split("__") if p}, set(swept(path))
    command = path.parent.name
    if command == "grid":
        assert named and named == lists, f"a grid names its lists: {sorted(lists)}"
    else:
        assert not named, "only a grid names parameters"
    if command == "run":
        assert not lists, "a run yaml has no list: use config/scan or config/grid"
    if command == "scan":
        assert len(lists) > 2, "a scan samples many lists"


@every_yaml
def test_donors_name_the_genome(path):
    """S288c-<donors>.fa exists, in resources/genomes/ or one of its folders (lee2016/)."""
    if not GENOMES.is_dir() or not any(GENOMES.rglob("*.fa")):
        pytest.skip("genomes not unpacked (bash/unpack_resources.sh)")
    donors = NAME_RE.match(path.name)["donors"]
    assert list(GENOMES.rglob(f"S288c-{donors}.fa")), f"no S288c-{donors}.fa for {_id(path)}"


@every_yaml
def test_only_a_scan_has_a_scan_block(path):
    """config/scan/ says its Sobol points (a power of 2) and block; the others have no `scan:`."""
    data = load(path)
    if path.parent.name != "scan":
        assert "scan" not in data
        return
    points, block = data["scan"]["points"], data["scan"].get("block", 0)
    assert points >= 1 and points & (points - 1) == 0 and block >= 0


def test_scans_share_the_same_ranges():
    """combine finds the same parameter sets in several scans by their uid."""
    first, *others = [(load(path)["scan"], swept(path)) for path in YAMLS if path.parent.name == "scan"]
    assert all(other == first for other in others)


@every_scan
def test_the_analyses_read_a_parameter_on_the_scale_of_its_range(path):
    """Else the PCA sees most sets on one side of its axis, where the scan spread them evenly."""
    in_log = {k for k, given in swept(path).items() if design.is_range(given) and given[2] == "log"}
    in_linear = {k for k, given in swept(path).items() if design.is_range(given)} - in_log
    assert in_log <= design.LOG_PARAMS and not in_linear & design.LOG_PARAMS


@every_scan
def test_the_bash_scripts_read_the_same_scan_block(path):
    """bash/submit.sh checks the points before submitting: it must read what sherpa reads."""
    data = load(path)["scan"]
    out = subprocess.run(
        ["bash", "-c", f'source "{ROOT}/bash/common.sh"; YAML="{path}"; '
                       f'echo "$(scan_value points) $(scan_value block)"'],
        capture_output=True, text=True, check=True).stdout.split()
    assert [int(v) for v in out] == [data["points"], data.get("block", 0)]


def test_every_parameter_is_documented():
    """docs/parameters.md is the only place that explains the yaml keys."""
    doc = (ROOT / "docs" / "parameters.md").read_text(encoding="utf-8")
    keys = {k for p in YAMLS for k in load(p)["parameters"]}
    assert not {k for k in keys if f"`{k}`" not in doc}
