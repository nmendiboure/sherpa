"""The rates of one parameter set, turned into the per-step probabilities a cell draws against.

Built once per parameter set (Filament.bind_dataset_params) and shared by every cell of it.
k_X are the YAML rates (1/min); the stability of a paired tract enters through koff1(n) and
koff2(L, m), tabulated here by matched length so that a fragment or a D-loop only re-reads
one row when it grows:

    koff1(n)    = k_off1 * koff1_adj**min(n, n(l_commit))      vs  k_dloop
    koff2(L, m) = k_off2 * 2**(-(L - l_ref) / l_half) * s_mm**m   vs  k_dext (or k_clip first)
"""

from __future__ import annotations

import math

import sherpa.model.joints as jt
import sherpa.model.kinetics as kn

# Rad51 monomer footprint on ssDNA (nt): the stability unit of koff1 and koff2.
RAD51_SIZE_NT = 3


def n_triplets(matched: int, ksize: int) -> int:
    """Rad51 triplets paired beyond the k-mer seed, from the MATCHED length
    (size minus tolerated mismatches). The stability unit shared by koff1 and
    koff2: 0 for the bare seed, +1 every 3 nt."""
    n = (matched - ksize + 2) // RAD51_SIZE_NT
    return n if n > 0 else 0


class Rates:
    """The kinetics of one parameter set, for a filament of `size` nt and k-mers of `ksize`.

    frag_fates[L]   (p_off, p_any) of a fragment of matched length L: u < p_off is koff1,
                    p_off <= u < p_any is kdloop (only from l_commit on)
    p_frag_max      the largest p_any: the candidate rate of Filament.draw_frag_fates
    koff2[L]        koff2 (1/min) of a clean joint of matched length L
    """

    __slots__ = (
        "frag_fates",
        "k_clip",
        "k_dext",
        "koff2",
        "l_commit",
        "l_flap",
        "p_frag_max",
        "rdh54_blocks_elongation",
        "rdh54_per_kb",
        "s_mm",
        "time_grid",
    )

    def __init__(
            self,
            *,
            ksize: int,
            size: int,
            k_off1: float,
            k_dloop: float,
            koff1_adj: float,
            l_commit: int,
            rdh54_per_kb: float,
            rdh54_blocks_elongation: bool = True,
            k_off2: float,
            k_dext: float,
            k_clip: float,
            l_flap: int,
            l_ref: float,
            l_half: float,
            s_mm: float,
            time_grid: kn.TimeGrid,
    ) -> None:
        """
        koff1 models disruption of Rad51-bound presynaptic fragments:
        k_off1 * koff1_adj**n, n Rad51 triplets (3-nt footprint) past the seed,
        so koff1_adj=0.7 gives 1.0, 0.7, 0.49, ... Past l_commit matched nt it
        holds its value: the tract is committed (Qi 2015: ~15 nt resist
        facilitated exchange; ~13 nt are unique in the yeast genome) and the
        per-triplet stabilization plateaus. Without that floor the geometric
        decay runs to ~0 and makes long fragments irreversible.

        l_commit is also the shortest matched length for a fragment to become a
        D-loop: from there on, its plateau koff1 competes with k_dloop. One
        length for both, so the model does not carry a second free threshold.

        koff2 has its own rate, independent of extension: k_off2 is the reversal
        rate of a clean joint of l_ref matched nt, and koff2 halves every l_half
        nt around that length:
            koff2(L) = k_off2 * 2**(-(L - l_ref) / l_half)
        Each mismatch multiplies it by s_mm. k_off2 scales the
        reversal of every joint alike, which is how a reversal mutant is set.
        l_ref is only the length k_off2 refers to: moving l_ref is the same as
        rescaling k_off2, so vary one of the two. kdext is flat, one exponential
        at k_dext; with k_off2 = k_dext, a joint of l_ref nt extends with
        probability 1/2.

        k_clip is the clipping of the 3' flap of an internal joint (tail_3p >=
        l_flap) by Rad1-Rad10, the step that must precede its kdext.
        koff2 competes with it the same way. k_clip = 0: internal joints never
        extend (rad1 / saw1 / msh3 deletion). l_flap is the shortest such flap:
        shorter tails are trimmed by Pol delta's own 3'->5' exonuclease
        (Paques & Haber 1997, MCB 17:6765: Rad1-Rad10 and Msh2-Msh3 are needed
        only for tails >= 30 nt). Fixed at 30, not fitted; l_flap larger than
        the filament makes every joint terminal (no clip anywhere).

        rdh54_per_kb is the density of the per-cell Rdh54 roadblock map (0 = rdh54
        deletion); rdh54_blocks_elongation says whether they also stop Rad51 3'
        extension (else only Rad54 is blocked). s_mm is the
        heteroduplex rejection: each tolerated mismatch multiplies koff2 by S
        (Sgs1-Msh2/Msh6; Sugawara 2004, Datta 1996). 1.0 = no rejection.
        """
        k_off1 = float(k_off1)
        k_dloop = float(k_dloop)
        koff1_adj = float(koff1_adj)
        l_commit = int(l_commit)
        rdh54_per_kb = float(rdh54_per_kb)
        k_off2 = float(k_off2)
        k_dext = float(k_dext)
        k_clip = float(k_clip)
        l_flap = int(l_flap)
        l_ref = float(l_ref)
        l_half = float(l_half)
        s_mm = float(s_mm)

        if l_flap < 1:
            raise ValueError(
                f"l_flap ({l_flap}) must be >= 1: a terminal joint has tail_3p = 0, "
                "and l_flap <= 0 would make it need a clip too."
            )
        if l_commit < ksize:
            raise ValueError(
                f"l_commit ({l_commit}) must be >= ksize ({ksize}): below the "
                "seed length every fragment would already be D-loop ready, and "
                "koff1 would not depend on length at all."
            )
        if k_off1 < 0.0 or k_dloop < 0.0:
            raise ValueError("k_off1 and k_dloop must be >= 0.")
        if rdh54_per_kb < 0.0:
            raise ValueError("rdh54_per_kb must be >= 0.")
        if k_off2 < 0.0 or k_dext < 0.0:
            raise ValueError(f"k_off2 ({k_off2}) and k_dext ({k_dext}) must be >= 0.")
        if k_off2 == 0.0 and k_dext == 0.0:
            raise ValueError("k_off2 and k_dext are both 0: nascent D-loops would never resolve.")
        if k_clip < 0.0:
            raise ValueError(f"k_clip must be >= 0 (got {k_clip}).")
        if not math.isfinite(l_ref):
            raise ValueError(f"l_ref must be finite (got {l_ref}).")
        if l_half <= 0.0:
            raise ValueError(f"l_half must be > 0 (got {l_half}).")
        if s_mm < 1.0:
            raise ValueError(
                f"s_mm must be >= 1 (got {s_mm}): "
                "below 1 a mismatch would stabilize the joint."
            )

        # One row per matched length: the fate law is set there and nowhere
        # else, so a fragment only re-reads its row when it grows.
        clip_power = n_triplets(l_commit, ksize)
        fates: list[tuple[float, float]] = []
        for matched in range(size + 1):
            # koff1(n) of a fragment of this matched length, in 1/min
            koff1_n = k_off1 * koff1_adj ** min(n_triplets(matched, ksize), clip_power)
            if matched < l_commit:
                p_off = time_grid.rate_to_prob(koff1_n)
                fates.append((p_off, p_off))
            else:
                p_off, p_dloop = time_grid.competing_rates_to_probs(koff1_n, k_dloop)
                fates.append((p_off, p_off + p_dloop))
        self.frag_fates: tuple[tuple[float, float], ...] = tuple(fates)
        self.p_frag_max: float = max(p_any for _, p_any in fates)
        self.koff2: tuple[float, ...] = tuple(
            k_off2 * 2.0 ** (-(L - l_ref) / l_half) for L in range(size + 1)
        )
        self.k_dext: float = k_dext
        self.k_clip: float = k_clip
        self.time_grid: kn.TimeGrid = time_grid
        self.l_commit: int = l_commit
        self.l_flap: int = l_flap
        self.rdh54_per_kb: float = rdh54_per_kb
        self.rdh54_blocks_elongation: bool = bool(rdh54_blocks_elongation)
        self.s_mm: float = s_mm

    def set_fragment_fates(self, fragment: jt.Fragment) -> None:
        """The fragment's (p_off, p_any), from its MATCHED length: an isolated tolerated
        mismatch does not count as stabilizing duplex (Danilowicz/Prentiss energetics).
        Filament.extend_to_walls inlines it."""
        fragment.p_off, fragment.p_any = self.frag_fates[fragment.size - fragment.n_mismatches]

    def set_dloop_fates(self, dloop: jt.Dloop) -> None:
        """Per-step probabilities of the two fates of a nascent joint: koff2 or its forward
        step. Set at its creation, and again after a clip (its size and mismatches never
        change, only the forward step does).

        koff2 is read from the clean-joint table, then raised by S per tolerated mismatch
        (heteroduplex rejection). The forward step is kclip while the joint still
        needs_clip, kdext otherwise. The two compete exactly:
        p_off + p_fwd = 1 - exp(-(koff2 + k_fwd) dt)."""
        m = dloop.n_mismatches
        koff2 = self.koff2[dloop.size - m]
        if m:
            koff2 *= self.s_mm ** m
        k_fwd = self.k_clip if dloop.needs_clip else self.k_dext
        p_off, p_fwd = self.time_grid.competing_rates_to_probs(koff2, k_fwd)
        dloop.p_off = p_off
        dloop.p_any = p_off + p_fwd
