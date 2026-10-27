"""
What every reduced cache (kmerus, walls, qmap ...) looks like on disk:

    <root>/<block>/<key>/
        meta.json       block, version, inputs, params, id, stats
        <column>.npy    one flat numpy array per column

The id is a hash of (block, version, inputs, params): two caches with the same id
were built from the same things. A downstream cache writes the id of the caches
it was built from in its own inputs, so a change upstream changes the id downstream.
"""

import hashlib
import json
import os
import shutil
import subprocess
from os.path import dirname, exists, join

import numpy as np


def sha1(*chunks):
    h = hashlib.sha1()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def sha1_file(path):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stamp(meta):
    # id from what defines the content only, stats and dates stay out of it
    core = {k: meta[k] for k in ("block", "version", "inputs", "params")}
    meta["id"] = sha1(json.dumps(core, sort_keys=True).encode())[:16]
    return meta


def is_built(out_dir, meta):
    # True if out_dir already holds a cache with the same id
    path = join(out_dir, "meta.json")
    if not exists(path):
        return False
    with open(path) as fh:
        return json.load(fh).get("id") == meta["id"]


def _git_head():
    try:
        out = subprocess.run(["git", "-C", dirname(__file__), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def save(out_dir, cols, meta):
    # Written in a .tmp folder then renamed: a crash never leaves half a cache behind
    meta = dict(meta, sherpa=_git_head())
    tmp = out_dir + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for k, v in cols.items():
        np.save(join(tmp, f"{k}.npy"), v)
    with open(join(tmp, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    if exists(out_dir):
        shutil.rmtree(out_dir)
    os.rename(tmp, out_dir)


class Cache:
    """
    Read-only view on one cache folder. Each column becomes an attribute,
    memory-mapped, so processes on the same node share the pages.
    Subclasses only set BLOCK, VERSION and COLUMNS.
    """

    BLOCK = ""
    VERSION = 0
    COLUMNS = ()

    def __init__(self, path: str):
        self.path = path
        with open(join(path, "meta.json")) as fh:
            self.meta = json.load(fh)
        if self.meta["block"] != self.BLOCK or self.meta["version"] != self.VERSION:
            raise ValueError(f"{path} is {self.meta['block']} v{self.meta['version']}, "
                             f"expected {self.BLOCK} v{self.VERSION}: rebuild it")
        self.id = self.meta["id"]
        self.params = self.meta["params"]
        for name in self.COLUMNS:
            setattr(self, name, np.load(join(path, f"{name}.npy"), mmap_mode="r"))

    def __repr__(self):
        return f"{type(self).__name__}({self.path!r}, id={self.id})"
