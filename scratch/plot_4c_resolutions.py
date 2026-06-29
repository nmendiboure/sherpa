"""
plot_4c_resolutions.py
======================
Publication-ready stacked 4C-like profiles from a multi-resolution Hi-C map
(.mcool), one panel per resolution, sharing the same genomic X-axis with a
chromosome color strip at the bottom — designed to illustrate how binning
shapes contact profiles seen from a single locus (typically a DSB).

A red arrow annotates the DSB viewpoint at the top of the figure; additional
labelled positions (donors, motifs, …) get a second arrow color. Vertical
dashed guides extend the annotations across every panel.

Usage
-----
Edit the parameters in the `if __name__ == "__main__"` block and run:
    python plot_4c_resolutions.py
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Sequence, Tuple

import cooler
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec

mpl.use("Agg")

# ── shared style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "sans-serif",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.linewidth":     0.8,
    "xtick.major.width":  0.8,
    "ytick.major.width":  0.8,
})

# Same palette / Roman conventions as src/sherpa/plot.py
CHR_COLORS_HEX = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#aec7e8", "#ffbb78",
    "#98df8a", "#ff9896", "#c5b0d5", "#c49c94",
]
ROMAN = [
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII",
    "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI",
]
EXCLUDE_CHR = ["mitochondrion", "2_micron"]

_ROMAN_TO_INT = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


# ───────────────────────────────────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────────────────────────────────

def _roman_to_int(roman: str) -> int | None:
    if not roman:
        return None
    total, prev = 0, 0
    for ch in reversed(str(roman).upper()):
        if ch not in _ROMAN_TO_INT:
            return None
        v = _ROMAN_TO_INT[ch]
        total = total - v if v < prev else total + v
        prev = v
    return total


def _parse_chrom(chrom) -> int:
    """Accept 3, '3', 'III', 'chr3', 'chrIII' → return int 1..16."""
    if isinstance(chrom, (int, np.integer)):
        return int(chrom)
    s = str(chrom).strip()
    s = re.sub(r"^chr", "", s, flags=re.IGNORECASE)
    if s.isdigit():
        return int(s)
    rn = _roman_to_int(s)
    if rn is None:
        raise ValueError(f"Cannot parse chromosome '{chrom}'")
    return rn


def format_bp_label(bp: int) -> str:
    if bp % 1_000_000 == 0:
        return f"{bp // 1_000_000} Mb"
    if bp % 1_000 == 0:
        return f"{bp // 1_000} kb"
    return f"{bp} bp"


def parse_resolution(value) -> int:
    """
    Accept human-friendly resolutions and return base pairs.

    Examples
    --------
    1000      -> 1000
    "1000"    -> 1000
    "1kb"     -> 1000
    "2 kb"    -> 2000
    "10kb"    -> 10000
    "1Mb"     -> 1_000_000
    """
    if isinstance(value, (int, np.integer)):
        return int(value)
    text = str(value).strip().lower().replace(" ", "")
    if text.isdigit():
        return int(text)
    m = re.fullmatch(r"(\d+)(bp|kb|mb)", text)
    if m is None:
        raise ValueError(
            f"Cannot parse resolution '{value}'. "
            "Use ints (bp), or strings like '1000bp', '5kb', '1Mb'."
        )
    return int(m.group(1)) * {"bp": 1, "kb": 1_000, "mb": 1_000_000}[m.group(2)]


def list_mcool_resolutions(mcool_path: str) -> List[int]:
    with h5py.File(mcool_path, "r") as h5:
        if "resolutions" not in h5:
            raise ValueError(f"'{mcool_path}' is not a multi-resolution cooler.")
        return sorted(int(k) for k in h5["resolutions"].keys())


def load_hic_resolution(
    mcool_path: str,
    bin_size: int,
    use_balanced: bool = False,
) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
    """
    Load one resolution from a .mcool. Returns
      - mat            : dense matrix, after excluding plasmids / mt DNA
      - bin_intervals  : list of (chr_id, start, end) per kept bin
    """
    clr = cooler.Cooler(f"{mcool_path}::/resolutions/{bin_size}")
    bins_df = clr.bins()[:].copy()

    bins_df["chrom_norm"] = bins_df["chrom"].astype(str).str.lower().str.strip()
    keep_mask = ~bins_df["chrom_norm"].isin([c.lower() for c in EXCLUDE_CHR])
    bins_df = bins_df.loc[keep_mask]

    arabic = bins_df["chrom"].astype(str).str.extract(r"(\d+)$")[0]
    roman  = bins_df["chrom"].astype(str).str.extract(
        r"([IVXLCDM]+)$", flags=re.IGNORECASE
    )[0]
    chr_ids = arabic.where(arabic.notna(), roman.map(_roman_to_int, na_action="ignore"))
    if chr_ids.isna().any():
        bad = bins_df.loc[chr_ids.isna(), "chrom"].astype(str).unique().tolist()
        raise ValueError(f"Unsupported chromosomes after filtering: {bad}")
    bins_df = bins_df.assign(chr_id=chr_ids.astype(int))

    keep_idx = bins_df.index.to_numpy(dtype=np.int64)
    has_weight = "weight" in clr.bins()[:].columns
    balance = use_balanced and has_weight

    mat = np.asarray(clr.matrix(balance=balance, sparse=False)[:], dtype=np.float64)
    np.nan_to_num(mat, nan=0.0, copy=False)
    mat = mat[np.ix_(keep_idx, keep_idx)]

    bin_intervals = [
        (int(r.chr_id), int(r.start), int(r.end)) for r in bins_df.itertuples()
    ]
    return mat, bin_intervals


def find_bin_index(
    bin_intervals: Sequence[Tuple[int, int, int]],
    chrom: int,
    pos: int,
) -> int | None:
    for i, (c, s, e) in enumerate(bin_intervals):
        if c == chrom and s <= pos < e:
            return i
    return None


def _rolling_mean(arr: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return arr
    if w % 2 == 0:
        w += 1
    pad = w // 2
    kern = np.ones(w) / w
    return np.convolve(np.pad(arr, pad, mode="edge"), kern, mode="valid")


def _build_genome_axis(intervals: Sequence[Tuple[int, int, int]]):
    """
    Concatenate chromosomes head-to-tail into a single genomic X-axis (bp).
    Returns:
        chr_offsets   : dict {chr_id -> offset_bp}
        total_len     : total genome length in bp
    """
    chr_offsets: dict[int, int] = {}
    cum = 0
    # Iterate by chromosome in order of first appearance
    seen_order: List[int] = []
    for c, s, e in intervals:
        if c not in chr_offsets:
            chr_offsets[c] = cum - s
            seen_order.append(c)
        end_in_axis = chr_offsets[c] + e
        cum = max(cum, end_in_axis)
    return chr_offsets, cum, seen_order


def _arrow_annotation(ax, x: float, label: str, color: str,
                      fontsize: int = 11, y_label: float = 1.30):
    """Downward arrow above an axis, label sitting above the arrow."""
    trans = ax.get_xaxis_transform()
    ax.annotate(
        label,
        xy=(x, 1.0), xycoords=trans,
        xytext=(x, y_label), textcoords=trans,
        ha="center", va="bottom",
        fontsize=fontsize, fontweight="bold", color=color,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, shrinkA=0, shrinkB=1),
        annotation_clip=False,
        zorder=10,
    )


# ───────────────────────────────────────────────────────────────────────────
# Main plotting routine
# ───────────────────────────────────────────────────────────────────────────

def plot_4c_resolutions(
    mcool_path: str,
    dsb_chrom,
    dsb_pos: int,
    extra_positions: List[Tuple[str, object, int]] | None = None,
    resolutions: List[int] | None = None,
    use_balanced: bool = False,
    out_path: str = "4c_resolutions.pdf",
    title: str | None = None,
    width: float = 24.0,
    height_per_panel: float = 2.6,
    dpi: int = 600,
    line_color: str = "#1f3a93",
    dsb_color: str = "#c0392b",
    extra_color: str = "#16a085",
    ymin: float | None = None,
    ymax: float | None = None,
    smooth_window: int = 1,
    sort_resolutions: str = "asc",   # "asc" (finest → coarsest top→bot) or "desc"
) -> None:
    """
    Stacked 4C profile (viewpoint = DSB bin) at several resolutions of a
    single .mcool, with arrows annotating DSB and `extra_positions`
    [(label, chrom, pos_bp), ...].
    """
    extra_positions = list(extra_positions or [])
    dsb_chrom = _parse_chrom(dsb_chrom)

    available = list_mcool_resolutions(mcool_path)
    if resolutions is None:
        resolutions = available
    else:
        resolutions = [parse_resolution(r) for r in resolutions]
        missing = [r for r in resolutions if r not in available]
        if missing:
            raise ValueError(
                "Requested resolutions not present in the .mcool: "
                f"{[format_bp_label(r) for r in missing]}. "
                f"Available: {[format_bp_label(r) for r in available]}."
            )
    resolutions = sorted(set(resolutions), reverse=(sort_resolutions == "desc"))
    n_panels = len(resolutions)

    # ── load every panel & gather global y-range ─────────────────────────
    panel_data = []
    finite_min, finite_max = np.inf, -np.inf
    for res in resolutions:
        mat, intervals = load_hic_resolution(mcool_path, res, use_balanced)
        dsb_idx = find_bin_index(intervals, dsb_chrom, dsb_pos)
        if dsb_idx is None:
            raise ValueError(
                f"DSB chr{dsb_chrom}:{dsb_pos:,} not contained in any bin "
                f"at resolution {format_bp_label(res)}."
            )
        profile = mat[dsb_idx, :].astype(float)
        panel_data.append((res, profile, intervals, dsb_idx))

        pos_vals = profile[np.isfinite(profile) & (profile > 0)]
        if pos_vals.size:
            finite_min = min(finite_min, float(pos_vals.min()))
            finite_max = max(finite_max, float(pos_vals.max()))

    if not np.isfinite(finite_min):
        finite_min, finite_max = 1e-12, 1.0
    y_lo = ymin if ymin is not None else finite_min * 0.6
    y_hi = ymax if ymax is not None else finite_max * 1.6

    # ── build a common genomic axis from the FINEST resolution ──────────
    finest_pos = int(np.argmin(resolutions))
    ref_intervals = panel_data[finest_pos][2]
    chr_offsets, total_len, chrom_order = _build_genome_axis(ref_intervals)

    def genome_x(chrom: int, pos: int) -> float:
        return chr_offsets[chrom] + pos

    # ── figure layout ───────────────────────────────────────────────────
    fig_h = height_per_panel * n_panels + 2.0
    fig = plt.figure(figsize=(width, fig_h), dpi=dpi)
    gs = GridSpec(
        nrows=n_panels + 1, ncols=1,
        height_ratios=[1] * n_panels + [0.20],
        hspace=0.22,
    )
    axes = [fig.add_subplot(gs[0, 0])]
    for i in range(1, n_panels):
        axes.append(fig.add_subplot(gs[i, 0], sharex=axes[0]))
    ax_strip = fig.add_subplot(gs[n_panels, 0], sharex=axes[0])

    # ── plot each panel ─────────────────────────────────────────────────
    for ax, (res, profile, intervals, dsb_idx) in zip(axes, panel_data):
        xs = np.array([genome_x(c, (s + e) // 2) for c, s, e in intervals])
        ys = profile.copy()
        if smooth_window > 1:
            ys = _rolling_mean(ys, smooth_window)

        nz = ys > 0
        eps = (ys[nz].min() if nz.any() else 1e-12) * 1e-3
        ys_safe = np.where(nz, ys, eps)

        # sort by x just in case (cooler should already be sorted)
        order = np.argsort(xs)
        ax.plot(xs[order], ys_safe[order],
                color=line_color, linewidth=1.0, zorder=3)

        ax.set_yscale("log")
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(0, total_len)
        ax.grid(True, axis="y", color="lightgray", alpha=0.6)
        ax.grid(False, axis="x")
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.tick_params(axis="y", labelsize=10)

        ax.text(
            0.995, 0.92, format_bp_label(res),
            transform=ax.transAxes, ha="right", va="top",
            fontsize=13, fontweight="bold", color=line_color,
        )

        # vertical guides across every panel
        ax.axvline(genome_x(dsb_chrom, dsb_pos),
                   color=dsb_color, linestyle="--", linewidth=1.0,
                   alpha=0.55, zorder=2)
        for lbl, ch, p in extra_positions:
            try:
                ch_i = _parse_chrom(ch)
            except ValueError:
                continue
            if ch_i not in chr_offsets:
                continue
            ax.axvline(genome_x(ch_i, p),
                       color=extra_color, linestyle="--", linewidth=1.0,
                       alpha=0.55, zorder=2)

    # ── arrows + labels: only above the TOP panel (cleaner) ─────────────
    _arrow_annotation(axes[0], genome_x(dsb_chrom, dsb_pos),
                      label="DSB", color=dsb_color, y_label=1.55)
    for lbl, ch, p in extra_positions:
        try:
            ch_i = _parse_chrom(ch)
        except ValueError:
            continue
        if ch_i not in chr_offsets:
            continue
        _arrow_annotation(axes[0], genome_x(ch_i, p),
                          label=lbl, color=extra_color, y_label=1.30)

    # ── chromosome color strip (built from finest resolution) ───────────
    x_colors = [
        CHR_COLORS_HEX[(c - 1) % len(CHR_COLORS_HEX)]
        for c, _, _ in ref_intervals
    ]
    rgb = np.array([to_rgb(h) for h in x_colors]).reshape((1, len(x_colors), 3))
    ax_strip.imshow(rgb, aspect="auto",
                    extent=[0, total_len, 0, 1], interpolation="none")
    ax_strip.set_yticks([])

    # tick at midpoint of each chromosome on the common axis
    tick_pos, tick_chr = [], []
    for c in chrom_order:
        seg = [genome_x(cc, (s + e) // 2) for cc, s, e in ref_intervals if cc == c]
        tick_pos.append(float(np.mean(seg)))
        tick_chr.append(c)
    ax_strip.set_xticks(tick_pos)
    ax_strip.set_xticklabels(
        [f"$\\mathit{{{ROMAN[c - 1]}}}$" for c in tick_chr],
        fontsize=13,
    )
    for lbl, c in zip(ax_strip.get_xticklabels(), tick_chr):
        lbl.set_color(CHR_COLORS_HEX[(c - 1) % len(CHR_COLORS_HEX)])
        lbl.set_fontweight("bold")
    ax_strip.tick_params(axis="x", length=0)
    ax_strip.set_xlim(0, total_len)
    ax_strip.set_xlabel("Genomic position (chromosome)", fontsize=13, labelpad=8)
    for s in ax_strip.spines.values():
        s.set_visible(False)

    fig.text(0.04, 0.5, "Contact frequency (log scale)",
             rotation=90, va="center", fontsize=14)

    if title is None:
        title = (
            f"4C-like profiles across binning resolutions   •   "
            f"viewpoint: chr{dsb_chrom} : {dsb_pos:,} bp"
        )
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.995)

    out_path = str(out_path)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close(fig)


# ───────────────────────────────────────────────────────────────────────────
# Entry point
# ───────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── Edit here ────────────────────────────────────────────────────────
    MCOOL_PATH      = "/home/adminico/Documents/projects-data/sherpa/inputs/AD265-266/cool/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool"
    DSB_CHROM       = 5                # accepts 5, "5", "V", "chr5", "chrV"
    DSB_POS         = 116_167          # bp

    # [(label, chromosome, position_bp), ...]
    EXTRA_POSITIONS = [
        ("Lys2", 2, 471_856),
        ("Can1", 5, 33026)
    ]

    # None  → every resolution in the .mcool
    # else  → list of ints (bp) or human strings ("1kb", "5kb", "10kb", "1Mb")
    RESOLUTIONS     = ["1kb", "2kb", "5kb", "10kb", "20kb"]
    USE_BALANCED    = False
    OUT_PATH        = "4c_resolutions.pdf"
    TITLE           = None             # auto-built from the DSB

    # Figure size — bump WIDTH / HEIGHT_PER_PANEL for longer, taller plots
    # (the output is vector PDF, so it stays sharp at any zoom level).
    WIDTH            = 24.0            # inches
    HEIGHT_PER_PANEL = 2.6             # inches per resolution panel

    YMIN            = None             # auto
    YMAX            = None             # auto
    SMOOTH_WINDOW   = 1                # odd integer; 1 = no smoothing
    SORT_RES        = "asc"            # "asc": finest on top, "desc": coarsest on top
    DPI             = 600              # raster fallback if you save to .png

    plot_4c_resolutions(
        mcool_path        = MCOOL_PATH,
        dsb_chrom         = DSB_CHROM,
        dsb_pos           = DSB_POS,
        extra_positions   = EXTRA_POSITIONS,
        resolutions       = RESOLUTIONS,
        use_balanced      = USE_BALANCED,
        out_path          = OUT_PATH,
        title             = TITLE,
        width             = WIDTH,
        height_per_panel  = HEIGHT_PER_PANEL,
        ymin              = YMIN,
        ymax              = YMAX,
        smooth_window     = SMOOTH_WINDOW,
        sort_resolutions  = SORT_RES,
        dpi               = DPI,
    )