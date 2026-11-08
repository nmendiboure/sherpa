"""
Where the model is compared with the classic: a construction, parameters, a folder of classic cells.
Names of the points as in docs/etat_des_lieux_reduit.md.
"""

import json
from os.path import join

import numpy as np

from sherpa.reduced.params.theta import ThetaM, ThetaN
from sherpa.reduced.validation.visit.store import Design

HIC = "AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb__5kb_raw"
KEY = f"Lys2_LY__{HIC}__eps0.01"
GENOMES = {"Lys2-Can1_LY": "S288c-Lys2-Can1"}
STEMS = {"LY": "Lys2_LY", "L500": "Lys2_L500", "L": "Lys2_L", "Ty1LTR-LY": "Lys2_Ty1LTR-LY",
         "LY520x4": "Lys2_LY520x4", "LY65x32": "Lys2_LY65x32", "LY130x16": "Lys2_LY130x16", "LY260x8": "Lys2_LY260x8",
         "LY1040x2": "Lys2_LY1040x2", "Lys2-Can1_LY": "Lys2-Can1_LY"}

THETA_N = {"jump1_low": {"r_jump1_max": 0.04}, "jump_fast": {"r_jump1_max": 1.0, "r_jump2": 0.15},
           "koff2_high": {"r_off2": 0.03, "l_half": 60.0}, "dext_slow": {"r_dext": 0.02, "n_dext": 1},
           "no_stop": {"r_stop": 0.0}}
THETA_M = (2, 6, 7, 9, 13, 17, 20, 31, 5, 11, 14, 24, 26)
STABLE = {"mid": {"r_off2": 0.002, "l_half": 60.0}, "max": {"r_off2": 0.0005, "l_half": 150.0}}
NEW = {"Ty1LTR-LY": ("point1", "point2", "point3", "point5", "point6"), "L500": ("point1", "point2"),
       "L": ("point3", "point6"), "LY520x4": ("ref", "point1", "point2"), "LY65x32": ("ref", "point1", "point2")}
SEEN = {"L500": ("ref", "point0", "point4", "point7"), "L": ("ref", "point0", "point4", "point7"),
        "Ty1LTR-LY": ("ref", "point0", "point4", "point7")}


def theta_m(design, theta_id):
    d = Design(design)
    row = int(np.flatnonzero((d.theta_id == theta_id) & (d.rep == 0))[0])
    return {k: (int(v) if k == "l_min" else float(v)) for k, v in zip(d.names, d.x[row])}


def draw_blind(design, n, seed=20261106):
    # theta_M of the blind design, theta_N over its prior, both at once, from a fixed seed
    rng = np.random.default_rng(seed)
    ids = rng.choice(np.arange(1, 33), n, replace=False)
    tn = ThetaN()
    out = []
    for th, x in zip(ids, tn.from_unit(rng.random((n, len(tn))))):
        over = theta_m(design, th)
        for k, v in zip(tn.names, x):
            if k == "onset_mean":
                over["t_cut_tau"] = float(v)
            elif k == "n_dext":
                over[k] = int(v)
            elif k != "onset_k":        # the classic only has k = 1
                over[k] = float(v)
        out.append((int(th), over))
    return out


def draw_fresh(constructions, seed=20261107):
    # new theta_M and theta_N over the whole prior, never run before. Per construction, in the order
    # drawn: two points at l_min <= 16, where the mismatches weigh most, and one above
    rng = np.random.default_rng(seed)
    tm, tn = ThetaM(), ThetaN()
    out = []

    def draw(keep):
        while True:
            over = {k: (int(v) if k == "l_min" else float(v)) for k, v in zip(tm.names, tm.from_unit(rng.random(len(tm))))}
            x = tn.from_unit(rng.random(len(tn)))
            if keep(over["l_min"]):
                break
        for k, v in zip(tn.names, x):
            if k == "onset_mean":
                over["t_cut_tau"] = float(v)
            elif k == "n_dext":
                over[k] = int(v)
            elif k != "onset_k":
                over[k] = float(v)
        return over

    for name in constructions:
        out.append((name, "low0", draw(lambda l: l <= 16)))
        out.append((name, "low1", draw(lambda l: l <= 16)))
        out.append((name, "high", draw(lambda l: l > 16)))
    return out


def fresh_points(out):
    with open(join(out, "fresh_points.json")) as fh:
        return json.load(fh)


def blind_points(out):
    with open(join(out, "blind_points.json")) as fh:
        return [p[1] for p in json.load(fh)]


def lys2_ly(out, caches):
    # every point of Lys2_LY: name -> (overrides, folder of the classic cells)
    design = f"{caches}/visit_design/{KEY}__n32_c4x4_s0"
    pts = {"ref": ({}, join(out, "classic_ref"))}
    pts.update({k: (v, join(out, f"classic_{k}")) for k, v in THETA_N.items()})
    for th in THETA_M:
        pts[f"theta{th}"] = (theta_m(design, th), join(out, f"classic_theta{th}"))
    for th in (31, 14):
        for name, fate in STABLE.items():
            pts[f"theta{th}_{name}"] = (dict(theta_m(design, th), **fate), join(out, f"classic_theta{th}_{name}"))
    for i, over in enumerate(blind_points(out)):
        pts[f"blind{i}"] = (over, join(out, "blind", f"point{i}"))
    return pts


def others(out, table):
    # {construction: points} -> (construction, point name, overrides, folder)
    blind = blind_points(out)
    over = {"ref": {}, **{f"point{i}": b for i, b in enumerate(blind)}}
    return [(name, pt, over[pt], join(out, name, pt)) for name, pts in table.items() for pt in pts]
