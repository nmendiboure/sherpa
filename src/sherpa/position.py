"""
Donor position against Hi-C contact, read the way Lee et al. 2016 (PNAS 113:E146) read it.

Their viability becomes the D-loop extension yield at each donor after n_hours,
and their competition assay the relative D-loop extension against a reference
donor: y_i / (y_i + y_ref). The contact frequency is theirs: Hi-C summed over
the bins within +/- 30 kb of the DSB and +/- 20 kb of the donor, read raw from
the kmerus the simulation ran on (no hic_epsilon floor).

Figures (one file each):
    position_contact     Fig. 1C  yield vs total contact
    position_reference   Fig. 2C/D  relative extension vs total / relative contact
    position_windows     Fig. S2/S3  Pearson r over window sizes (sum and max), simulated and measured;
                         solid box = the bin alone (what the model reads), dashed = Lee's +/-30 / +/-20 kb
    position_measured    yield vs the value measured in the paper (donor key `viability`)
    position_kinetics    Fig. 5B  extension normalised to its final value

Pearson r is computed on the interchromosomal donors, as in the paper. Donors on
the broken chromosome stay in the tables and on the measured-viability plot (grey,
left out of r), but not on the contact plots, where their contacts flatten the axis.
"""

from __future__ import annotations

import os
from os.path import join

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from sherpa.utils import MPL_CARLITO_FONT

mpl.rcParams.update(MPL_CARLITO_FONT)

# plots.aggr.list keys, one per figure; the two TSVs are written whenever one is asked
PLOTS = ("position_contact", "position_reference", "position_windows", "position_measured", "position_kinetics")

DSB_WINDOW = 30_000
DONOR_WINDOW = 20_000
WINDOWS = [0, 10_000, 20_000, 30_000, 40_000, 50_000]   # 0 = the bin alone, what the model reads

INTER_COLOR = "black"
INTRA_COLOR = "0.6"
FIT_COLOR = "#d81e5b"

CONTACT = "total contact frequency"
EXTENSION = "D-loop extension (%)"
REL_EXTENSION = "relative D-loop extension (%)"


def _parse_bin(name: str) -> tuple[int, int]:
    c, _, s = name.partition(":")
    return int(c), int(s)


def _short(name: str) -> str:
    """LEU2_19 -> 19: the paper labels points with the locus only."""
    head, sep, tail = name.rpartition("_")
    return tail if sep and head else name


class Contacts:
    """Hi-C between a window around the DSB and a window around each donor."""

    def __init__(self, kmerus_path: str, bins_names: list[str], dsb_bin_id: int):
        with np.load(kmerus_path, allow_pickle=True) as z:
            chr_bins = [str(b) for b in z["chr_bins"]]
            if chr_bins != list(bins_names):
                raise ValueError(f"{kmerus_path} bins differ from this simulation's bins_meta.yaml")
            self.mat = np.asarray(z["hic"], dtype=np.float64)
        self.bins = [_parse_bin(b) for b in bins_names]
        dsb_chr, self.dsb_start = self.bins[dsb_bin_id]
        self.dsb_rows = np.array([i for i, (c, _) in enumerate(self.bins) if c == dsb_chr])
        self.by_chr: dict[int, list[tuple[int, int]]] = {}
        for idx, (c, s) in enumerate(self.bins):
            self.by_chr.setdefault(c, []).append((s, idx))

    def __call__(self, donor_bins: list[str], dsb_w: int, donor_w: int, how: str = "sum") -> float:
        rows = [r for r in self.dsb_rows if abs(self.bins[r][1] - self.dsb_start) <= dsb_w]
        chr_id = _parse_bin(donor_bins[0])[0]
        starts = [_parse_bin(b)[1] for b in donor_bins]
        lo, hi = min(starts) - donor_w, max(starts) + donor_w
        cols = [idx for s, idx in self.by_chr[chr_id] if lo <= s <= hi]
        block = self.mat[np.ix_(rows, cols)]
        if block.size == 0:
            return float("nan")
        return float(block.sum() if how == "sum" else block.max())


def _pearson(x, y) -> tuple[float, float]:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float("nan"), float("nan")
    r, p = pearsonr(x[ok], y[ok])
    return float(r), float(p)


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p >= 1e-3:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return rf"{m}$\times10^{{{int(e)}}}$"


def build_table(meta: dict, ecdf_dict: dict, contacts: Contacts,
                measured: dict[str, float], reference: str | None) -> pd.DataFrame:
    n_cells = meta["n_cells"]
    timepoints = meta["timepoints"]
    hours = np.arange(timepoints) * meta["n_hours"] / timepoints
    dsb_chr = meta["bins_names"][meta["dsb_bin_id"]].split(":")[0]

    rows = []
    for d in meta["donor_names"]:
        ecdf = np.asarray(ecdf_dict.get(f"{d}_t_recombination", np.zeros(timepoints)), dtype=float)
        y = float(ecdf[-1]) if ecdf.size else 0.0
        t_half = float(hours[np.argmax(ecdf >= y / 2)]) if y > 0 else float("nan")
        bins = meta["donors_bins"][d]
        rows.append({
            "donor"       : d,
            "locus"       : _short(d),
            "chr"         : int(bins[0].split(":")[0]),
            "bins"        : ",".join(bins),
            "intra"       : bins[0].split(":")[0] == dsb_chr,
            "contact_sum" : contacts(bins, DSB_WINDOW, DONOR_WINDOW, "sum"),
            "contact_max" : contacts(bins, DSB_WINDOW, DONOR_WINDOW, "max"),
            "dle_pct"     : 100 * y,
            "dle_se_pct"  : 100 * np.sqrt(y * (1 - y) / n_cells),
            "t_half_h"    : t_half,
            "measured"    : measured.get(d, np.nan),
        })
    df = pd.DataFrame(rows)

    if reference is not None:
        ref = df.loc[df["donor"] == reference].iloc[0]
        tot = df["dle_pct"] + ref["dle_pct"]
        df["rel_dle_pct"] = np.where(tot > 0, 100 * df["dle_pct"] / tot, np.nan)
        df["rel_contact"] = df["contact_sum"] / (df["contact_sum"] + ref["contact_sum"])
    return df


def _scatter(ax, df: pd.DataFrame, xcol: str, ycol: str, yerr: str | None = None) -> None:
    inter, intra = df[~df["intra"]], df[df["intra"]]
    for sub, color in ((inter, INTER_COLOR), (intra, INTRA_COLOR)):
        if sub.empty:
            continue
        ax.errorbar(sub[xcol], sub[ycol], yerr=None if yerr is None else sub[yerr],
                    fmt="o", ms=4, color=color, ecolor=color, elinewidth=0.8, capsize=0)
        for _, r in sub.iterrows():
            ax.annotate(r["locus"], (r[xcol], r[ycol]), xytext=(3, 2), textcoords="offset points",
                        fontsize=7, color="#1f4e9c" if color == INTER_COLOR else INTRA_COLOR)

    r, p = _pearson(inter[xcol], inter[ycol])
    ok = np.isfinite(inter[xcol]) & np.isfinite(inter[ycol])
    if np.isfinite(r) and ok.sum() >= 2:
        x_ok = inter.loc[ok, xcol]
        a, b = np.polyfit(x_ok, inter.loc[ok, ycol], 1)
        xs = np.linspace(x_ok.min(), x_ok.max(), 50)
        ax.plot(xs, a * xs + b, ls="--", color=FIT_COLOR, lw=1)
    ax.text(0.04, 0.96, f"r = {r:.2f}, P = {_fmt_p(p)}\nn = {int(ok.sum())} interchromosomal",
            transform=ax.transAxes, va="top", ha="left", color=FIT_COLOR, fontsize=8)


def _save(fig, plots_dir: str, name: str, plot_format: str) -> None:
    fig.tight_layout()
    fig.savefig(join(plots_dir, f"{name}.{plot_format}"), bbox_inches="tight")
    plt.close(fig)


def plot_contact(df, fil, plots_dir, plot_format) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    _scatter(ax, df[~df["intra"]], "contact_sum", "dle_pct", "dle_se_pct")
    ax.set(xlabel=CONTACT, ylabel=EXTENSION, title="D-loop extension vs contact")
    ax.set_ylim(bottom=0)
    _save(fig, plots_dir, f"{fil}_position_contact", plot_format)


def plot_reference(df, reference, fil, plots_dir, plot_format) -> None:
    sub = df[(df["donor"] != reference) & ~df["intra"]]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    _scatter(axes[0], sub, "contact_sum", "rel_dle_pct")
    axes[0].set(xlabel=CONTACT, ylabel=REL_EXTENSION, title=f"Relative D-loop extension vs {reference}")
    _scatter(axes[1], sub, "rel_contact", "rel_dle_pct")
    axes[1].set(xlabel="relative total contact frequency", ylabel=REL_EXTENSION,
                title=f"Relative D-loop extension vs {reference}")
    _save(fig, plots_dir, f"{fil}_position_reference", plot_format)


def windows_table(df: pd.DataFrame, meta: dict, contacts: Contacts) -> pd.DataFrame:
    """Pearson r of contact vs D-loop extension (and vs measured viability) for every window pair."""
    inter = df[~df["intra"]]
    targets = {"dle": inter["dle_pct"]}
    if np.isfinite(inter["measured"]).sum() >= 3:
        targets["measured"] = inter["measured"]
    out = []
    for how in ("sum", "max"):
        for dw in WINDOWS:
            for ow in WINDOWS:
                x = [contacts(meta["donors_bins"][d], dw, ow, how) for d in inter["donor"]]
                for target, y in targets.items():
                    r, p = _pearson(x, y)
                    out.append({"target": target, "how": how, "dsb_window_kb": dw // 1000,
                                "donor_window_kb": ow // 1000, "r": r, "p": p})
    return pd.DataFrame(out)


def plot_windows(win: pd.DataFrame, fil, plots_dir, plot_format) -> None:
    kb = [w // 1000 for w in WINDOWS]
    targets = [t for t in ("dle", "measured") if t in set(win["target"])]
    titles = {"dle": "D-loop extension", "measured": "Viability, Lee 2016"}
    marks = {(0, 0): "model", (DSB_WINDOW // 1000, DONOR_WINDOW // 1000): "Lee 2016"}
    fig, axes = plt.subplots(2, len(targets), figsize=(4.4 * len(targets), 6.8), squeeze=False)
    fig.subplots_adjust(wspace=0.4, hspace=0.35)
    for i, (how, label) in enumerate((("sum", "total contact"), ("max", "maximum contact"))):
        for j, target in enumerate(targets):
            sub = win[(win["how"] == how) & (win["target"] == target)]
            m = sub.pivot(index="donor_window_kb", columns="dsb_window_kb", values="r").loc[kb, kb].to_numpy()
            ax = axes[i, j]
            im = ax.imshow(m, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
            for (a, b), v in np.ndenumerate(m):
                ax.text(b, a, "n/a" if not np.isfinite(v) else f"{v:.2f}", ha="center", va="center", fontsize=6)
            for (dk, ok), name in marks.items():
                ax.add_patch(mpl.patches.Rectangle((kb.index(dk) - 0.5, kb.index(ok) - 0.5), 1, 1, fill=False,
                                                   lw=1.4, ec="black", ls="-" if name == "model" else "--"))
            ax.set_xticks(range(len(kb)), [f"±{k}" for k in kb])
            ax.set_yticks(range(len(kb)), [f"±{k}" for k in kb])
            ax.set(xlabel="DSB window (kb)", ylabel="donor window (kb)", title=f"{titles[target]}, {label}")
    fig.colorbar(im, ax=axes, shrink=0.6, label="Pearson r")
    fig.savefig(join(plots_dir, f"{fil}_position_windows.{plot_format}"), bbox_inches="tight")
    plt.close(fig)


def plot_measured(df, fil, plots_dir, plot_format) -> None:
    sub = df[np.isfinite(df["measured"])]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    _scatter(ax, sub, "measured", "dle_pct", "dle_se_pct")
    ax.set(xlabel="viability, Lee 2016 (%)", ylabel=EXTENSION, title="D-loop extension vs measured viability")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    _save(fig, plots_dir, f"{fil}_position_measured", plot_format)


def plot_kinetics(df, ecdf_dict, meta, fil, plots_dir, plot_format) -> None:
    timepoints = meta["timepoints"]
    hours = np.arange(timepoints) * meta["n_hours"] / timepoints
    c = df["contact_sum"].to_numpy()
    norm = mpl.colors.Normalize(vmin=np.nanmin(c), vmax=np.nanmax(c))
    cmap = mpl.colormaps["viridis"]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for _, r in df.sort_values("contact_sum").iterrows():
        e = np.asarray(ecdf_dict.get(f"{r['donor']}_t_recombination", []), dtype=float)
        if e.size == 0 or e[-1] <= 0:
            continue
        ax.plot(hours[:e.size], 100 * e / e[-1], lw=1, color=cmap(norm(r["contact_sum"])),
                ls=":" if r["intra"] else "-")
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label=CONTACT)
    ax.set(xlabel="time (h)", ylabel=f"% of final D-loop extension", title="D-loop extension kinetics",
           xlim=(0, meta["n_hours"]), ylim=(0, 102))
    _save(fig, plots_dir, f"{fil}_position_kinetics", plot_format)


def run(meta: dict, ecdf_dict: dict, kmerus_path: str | None, aggr_dir: str, plot_format: str,
        plots: list[str] = PLOTS, verbose: bool = True) -> None:
    if kmerus_path is None:
        print("[AGG] :: [WARN ] : position_* plots need the kmerus (aggregate -k KMERUS), skipped", flush=True)
        return
    if verbose:
        print("[AGG] :: [INFO ] : Position tables and plots (Lee 2016)", flush=True)

    fil = meta["filament_name"]
    plots_dir = meta["plots_dir"]
    os.makedirs(plots_dir, exist_ok=True)
    reference = meta.get("position_reference")
    if reference is not None and reference not in meta["donor_names"]:
        raise ValueError(f"position_reference {reference!r} is not a donor: {meta['donor_names']}")

    contacts = Contacts(kmerus_path, meta["bins_names"], meta["dsb_bin_id"])
    df = build_table(meta, ecdf_dict, contacts, meta.get("donors_measured", {}), reference)
    win = windows_table(df, meta, contacts)
    df.to_csv(join(aggr_dir, f"{fil}_position.tsv"), sep="\t", index=False, float_format="%.6g")
    win.to_csv(join(aggr_dir, f"{fil}_position_windows.tsv"), sep="\t", index=False, float_format="%.6g")

    if "position_contact" in plots:
        plot_contact(df, fil, plots_dir, plot_format)
    if "position_reference" in plots and reference is not None:
        plot_reference(df, reference, fil, plots_dir, plot_format)
    if "position_windows" in plots:
        plot_windows(win, fil, plots_dir, plot_format)
    if "position_measured" in plots:
        plot_measured(df, fil, plots_dir, plot_format)
    if "position_kinetics" in plots:
        plot_kinetics(df, ecdf_dict, meta, fil, plots_dir, plot_format)
