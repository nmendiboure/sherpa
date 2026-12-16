"""Every yaml of config/ follows one naming rule: <donors>_<filament>[__<param>...].yaml.

The folder is the command (run, scan, grid), the donors name the genome (S288c-<donors>.fa), the
filament is the yaml's filament.name, and a grid names its swept parameters by their yaml keys.
"""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
GENOMES = ROOT / "resources" / "genomes"

NAME_RE = re.compile(
    r"^(?P<donors>[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)"
    r"_(?P<filament>[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)"
    r"(?P<params>(?:__[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*)*)\.yaml$"
)

YAMLS = sorted(CONFIG.glob("*/*.yaml"))


def _id(p):
    return f"{p.parent.name}/{p.name}"


def _swept(params):
    return {k for k, v in params.items() if isinstance(v, list)}


def test_config_has_only_the_three_command_folders():
    assert {p.name for p in CONFIG.iterdir()} == {"run", "scan", "grid"}
    assert not list(CONFIG.glob("*.yaml")) and not list(CONFIG.glob("*/*/"))
    assert YAMLS


@pytest.mark.parametrize("path", YAMLS, ids=_id)
def test_name_follows_the_rule(path):
    m = NAME_RE.match(path.name)
    assert m, f"{_id(path)}: not <donors>_<filament>[__<param>...].yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert m["filament"] == data["filament"]["name"], "the filament of the name is filament.name"

    named = [p for p in m["params"].split("__") if p]
    swept = _swept(data["parameters"])
    command = path.parent.name
    if command == "grid":
        assert named and set(named) == swept, f"a grid names its lists: {sorted(swept)}"
    else:
        assert not named, "only a grid names parameters"
    if command == "run":
        assert not swept, "a run yaml has no list: use config/scan or config/grid"
    if command == "scan":
        assert len(swept) > 2, "a scan samples many lists"


@pytest.mark.parametrize("path", YAMLS, ids=_id)
def test_donors_name_the_genome(path):
    """S288c-<donors>.fa exists, in resources/genomes/ or one of its folders (lee2016/)."""
    if not GENOMES.is_dir() or not any(GENOMES.rglob("*.fa")):
        pytest.skip("genomes not unpacked (bash/unpack_resources.sh)")
    donors = NAME_RE.match(path.name)["donors"]
    assert list(GENOMES.rglob(f"S288c-{donors}.fa")), f"no S288c-{donors}.fa for {_id(path)}"


@pytest.mark.parametrize("path", YAMLS, ids=_id)
def test_only_a_scan_has_a_scan_block(path):
    """config/scan/ says its Sobol points (a power of 2) and block; the others have no `scan:`."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if path.parent.name != "scan":
        assert "scan" not in data
        return
    points, block = data["scan"]["points"], data["scan"].get("block", 0)
    assert points >= 1 and points & (points - 1) == 0 and block >= 0


def test_scans_share_one_parameters_block():
    """combine matches θ by uid across constructs: every scan must draw from the same lists."""
    blocks = {p.name: yaml.safe_load(p.read_text(encoding="utf-8"))["parameters"]
              for p in sorted((CONFIG / "scan").glob("*.yaml"))}
    lists = {name: {k: v for k, v in b.items() if isinstance(v, list)} for name, b in blocks.items()}
    first = next(iter(lists.values()))
    assert all(v == first for v in lists.values())


@pytest.mark.parametrize("path", sorted((CONFIG / "scan").glob("*.yaml")), ids=_id)
def test_the_bash_scripts_read_the_same_scan_block(path):
    """bash/submit.sh checks the points before submitting: it must read what sherpa reads."""
    import subprocess
    data = yaml.safe_load(path.read_text(encoding="utf-8"))["scan"]
    out = subprocess.run(
        ["bash", "-c", f'source "{ROOT}/bash/common.sh"; YAML="{path}"; '
                       f'echo "$(scan_value points) $(scan_value block)"'],
        capture_output=True, text=True, check=True).stdout.split()
    assert [int(v) for v in out] == [data["points"], data.get("block", 0)]


def test_every_parameter_is_documented():
    """docs/parameters.md is the only place that explains the yaml keys."""
    doc = (ROOT / "docs" / "parameters.md").read_text(encoding="utf-8")
    keys = {k for p in YAMLS for k in yaml.safe_load(p.read_text(encoding="utf-8"))["parameters"]}
    assert not {k for k in keys if f"`{k}`" not in doc}
