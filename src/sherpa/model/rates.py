"""The parameters of the yaml, as the engine reads them: one Params per parameter set.

The two rates that depend on the length of a joint are tabulated by matched length L, its
mismatches m excluded (docs/model.md, 5 and 7):

    koff1(L)    = k_off1 * koff1_adj**n     n: steps of 3 nt beyond the k-mer, constant from l_commit
    koff2(L, m) = k_off2 * 2**(-(L - l_ref) / l_half) * s_mm**m
"""

import numpy as np

from sherpa.model.engine.params import Params
from sherpa.model.kinetics import TimeGrid

RAD51_NT = 3                 # nt covered by one Rad51


def n_triplets(matched: int, ksize: int) -> int:
    """The Rad51 paired beyond the k-mer."""
    return max((matched - ksize + 2) // RAD51_NT, 0)


def fragment_fates(p: dict, grid: TimeGrid, ksize: int, size: int) -> np.ndarray:
    """[L] -> p_off, p_any: koff1, against k_dloop from l_commit on."""
    n_max = n_triplets(p["l_commit"], ksize)
    fates = np.zeros((size + 1, 2))
    for matched in range(size + 1):
        koff1 = p["k_off1"] * p["koff1_adj"] ** min(n_triplets(matched, ksize), n_max)
        if matched < p["l_commit"]:
            fates[matched] = grid.rate_to_prob(koff1)
        else:
            p_off, p_dloop = grid.competing_rates_to_probs(koff1, p["k_dloop"])
            fates[matched] = p_off, p_off + p_dloop
    return fates


def koff2_by_length(p: dict, size: int) -> np.ndarray:
    """[L] -> koff2 without mismatch (1/min)."""
    return np.array([p["k_off2"] * 2.0 ** (-(L - p["l_ref"]) / p["l_half"])
                     for L in range(size + 1)])


def make_params(p: dict, grid: TimeGrid, *, ksize: int, size: int, dsb_bin: int) -> Params:
    """`p`: the parameters of one set, already in their types (sherpa/parameters.py), for a
    filament of `size` nt broken in the Hi-C bin `dsb_bin`."""
    if p["k_off2"] == p["k_dext"] == 0.0:
        raise ValueError("k_off2 and k_dext are both 0: a D-loop would never resolve")
    fates = fragment_fates(p, grid, ksize, size)
    return Params(
        frag_fates=fates,
        p_frag_max=float(fates[:, 1].max()),
        koff2=koff2_by_length(p, size),
        s_mm=p["s_mm"],
        k_clip=p["k_clip"],
        k_dext=p["k_dext"],
        dt=grid.dt_minutes,
        ksize=ksize,
        spacing=p["kmer_spacing"],
        mm_gap=p["mm_gap_rad51"],
        l_commit=p["l_commit"],
        l_flap=p["l_flap"],
        rdh54_blocks=p["rdh54_blocks_elongation"],
        n_steps=grid.n_steps,
        steps_per_dump=grid.steps_per_dump,
        tau_cut=grid.minutes_to_steps(p["tau_cut"]),
        resected=p["v_resec"] * grid.dt_minutes,
        rdh54_mean=size * p["rdh54_per_kb"] / 1000.0,
        p_on=grid.rate_to_prob(p["k_on"]),
        p_stop=grid.rate_to_prob(p["k_stop"]),
        dsb_bin=dsb_bin,
        k_jump1_max=p["k_jump1_max"],
        tau_open=grid.minutes_to_steps(p["tau_open"]),
        p_jump2=grid.rate_to_prob(p["k_jump2"]),
        drop_frags=p["frags_on_move"] == "drop",
        drop_dloops=p["dloops_on_move"] == "drop",
        anchor=p["dloops_on_move"] == "anchor")
