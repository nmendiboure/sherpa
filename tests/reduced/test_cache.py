"""
cache.save must replace a cache in place, leave nothing behind, and survive another
task writing the same key at the same time (cluster nodes on a shared disk).
"""

import json
import os
import shutil

import numpy as np
import pytest

from sherpa.reduced import cache


def _meta(value):
    return cache.stamp({"block": "test", "version": 1, "inputs": {}, "params": {"value": value}})


def _leftovers(root):
    return [p.name for p in root.iterdir() if ".tmp." in p.name or ".old." in p.name]


def test_save_replaces_and_cleans(tmp_path):
    out = str(tmp_path / "key")
    cache.save(out, {"x": np.arange(3)}, _meta(1))
    cache.save(out, {"x": np.arange(5)}, _meta(2))
    assert np.array_equal(np.load(os.path.join(out, "x.npy")), np.arange(5))
    assert cache.is_built(out, _meta(2))
    assert _leftovers(tmp_path) == []
    with open(os.path.join(out, "meta.json")) as fh:
        assert json.load(fh)["sherpa"]


def test_stale_tmp_of_another_task_is_left_alone(tmp_path):
    out = str(tmp_path / "key")
    stale = tmp_path / "key.tmp.othernode.1"
    stale.mkdir()
    cache.save(out, {"x": np.arange(3)}, _meta(1))
    assert stale.exists() and cache.is_built(out, _meta(1))


def _race(monkeypatch, other_meta):
    # Another task finishes the same key between our two renames
    rename = os.rename

    def racing(src, dst):
        if ".tmp." in str(src):
            shutil.copytree(src, dst)
            with open(os.path.join(dst, "meta.json"), "w") as fh:
                json.dump(other_meta, fh)
        return rename(src, dst)

    monkeypatch.setattr(cache.os, "rename", racing)


def test_race_on_same_cache_keeps_the_other(tmp_path, monkeypatch):
    out = str(tmp_path / "key")
    _race(monkeypatch, _meta(1))
    cache.save(out, {"x": np.arange(3)}, _meta(1))
    assert cache.is_built(out, _meta(1))
    assert _leftovers(tmp_path) == []


def test_race_on_different_cache_raises(tmp_path, monkeypatch):
    out = str(tmp_path / "key")
    _race(monkeypatch, _meta(2))
    with pytest.raises(OSError):
        cache.save(out, {"x": np.arange(3)}, _meta(1))
