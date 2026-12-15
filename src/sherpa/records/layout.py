"""How a batch lies on disk: one <uid>/ folder or one <uid>.tar archive per simulation, possibly
under shard or part folders. Read by archive.py (extract) and merge.py (merge)."""

import os
import re
from typing import Any, Dict, List, Tuple

UID_DIR_RE = re.compile(r'^[0-9a-f]+$')


def is_uid_dir(name: str) -> bool:
    return bool(UID_DIR_RE.match(name))


ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".tar")


def strip_archive_suffix(name: str) -> str:
    """``<uid>.tar`` (or ``.tar.gz``, ``.tgz``) -> ``<uid>`` (a plain name is returned unchanged)."""
    for suf in ARCHIVE_SUFFIXES:
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def discover_sim_leaves(root: str) -> List[Tuple[str, str]]:
    """
    Walk ``root`` and return every *leaf batch* it contains, i.e. every directory
    holding a ``parameters_space.tsv`` (next to which the ``<uid>.tar`` archives
    live). Layout-agnostic: it finds the leaves whatever the nesting depth, so it
    transparently handles a flat HPC run (leaf == root) and a sharded QMC study
    (``root/shard_k`` leaves), or any deeper nesting, with no special-casing.

    A leaf's subtree is pruned once found, so extracted ``<uid>/`` simulation
    directories are never mistaken for leaves.

    Returns a sorted list of ``(leaf_abspath, rel_path_from_root)``.
    """
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Batch directory does not exist: {root!r}")

    leaves: List[Tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        if "parameters_space.tsv" in filenames:
            leaves.append((dirpath, os.path.relpath(dirpath, root)))
            dirnames[:] = []  # leaf reached: do not descend into <uid>/ sim dirs
            continue
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]

    leaves.sort()
    return leaves


def scan_leaf_sims(leaf_dir: str) -> Dict[str, Dict[str, Any]]:
    """
    Enumerate the simulations physically present in ``leaf_dir``, recognising both
    archived (``<uid>.tar``) and already-extracted (``<uid>/``) forms.

    Returns ``{uid: {"archive_path", "sim_path", "extracted"}}`` where ``sim_path``
    is always ``<leaf_dir>/<uid>`` (the archive path stripped of its ``.tar`` suffix),
    valid whether or not the simulation is extracted yet.
    """
    sims: Dict[str, Dict[str, Any]] = {}
    with os.scandir(leaf_dir) as it:
        for entry in it:
            name = entry.name
            if entry.is_file() and name.endswith(ARCHIVE_SUFFIXES):
                uid = strip_archive_suffix(name)
                if not is_uid_dir(uid):
                    continue
                rec = sims.setdefault(uid, {"archive_path": "", "sim_path": "", "extracted": False})
                rec["archive_path"] = entry.path
                rec["sim_path"] = os.path.join(leaf_dir, uid)
            elif entry.is_dir() and is_uid_dir(name):
                rec = sims.setdefault(name, {"archive_path": "", "sim_path": "", "extracted": False})
                rec["sim_path"] = entry.path
                rec["extracted"] = True
    return sims
