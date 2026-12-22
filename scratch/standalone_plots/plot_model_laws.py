# Two laws of the model, for the thesis slides, with the values of config/run/Lys2_LY.yaml: the chance
# of a D-loop to extend before it reverses (model/rates.py), and the opening of the jumps with time
# (model/engine/events.py).
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import yaml

mpl.use("Agg")

plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Arial", "Liberation Sans"],
    "mathtext.fontset":  "custom",
    "font.size":         10,
    "axes.labelsize":    10.5,
    "xtick.labelsize":   9.5,
    "ytick.labelsize":   9.5,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.9,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "pdf.fonttype":      42,
})

BLUE = "#2F7DC1"
GUIDE = "#555555"
ROOT = Path(__file__).resolve().parents[2]


def hill(x, half, n):
    x = np.asarray(x, dtype=float)
    return x ** n / (half ** n + x ** n)


def draw_law(ax, x, y, half, label, note, xlabel, ylabel, xmax, xticks):
    ax.plot(x, y, color=BLUE, lw=2.6, solid_capstyle="round", zorder=3)
    ax.plot([half, half], [0, 0.5], ls="--", lw=0.9, color=GUIDE, zorder=2)
    ax.plot([0, half], [0.5, 0.5], ls="--", lw=0.9, color=GUIDE, zorder=2)
    ax.plot(half, 0.5, "o", ms=6.5, color=BLUE, zorder=4)
    ax.annotate(label, (half, 0.5), xytext=(8, -12), textcoords="offset points",
                fontsize=10.5, va="center")
    ax.text(0.97, 0.06, note, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=10)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.03)
    ax.set_xticks(xticks)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0.0", "0.5", "1.0"])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def p_extend(L, k_dext, k_off2, l_ref, l_half):
    """k_dext against koff2(L), for a joint without mismatch at the 3' end of the filament."""
    koff2 = k_off2 * 2.0 ** (-(np.asarray(L, dtype=float) - l_ref) / l_half)
    return k_dext / (k_dext + koff2)


def plot_extension(out, l_commit, k_dext, k_off2, l_ref, l_half):
    L = np.linspace(l_commit, 290, 600)        # no D-loop is shorter than l_commit
    half = l_ref + l_half * np.log2(k_off2 / k_dext)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    draw_law(ax, L, p_extend(L, k_dext, k_off2, l_ref, l_half), half, f"{half:.0f} nt",
             rf"$l_\mathrm{{half}}$ = {l_half} nt",
             "D-loop length (nt)", "Probability to extend\nbefore reversal",
             xmax=290, xticks=[0, 50, 100, 150, 200, 250])
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def plot_opening(out, tau_open, n=2):
    # kjump1(t) = k_jump1_max * t^n / (tau_open^n + t^n),  t = 0 at the HO cut
    t_h = np.linspace(0, 15, 600)
    tau_h = tau_open / 60
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    draw_law(ax, t_h, hill(t_h, tau_h, n), tau_h,
             rf"$\tau_\mathrm{{open}}$ = {tau_open} min", rf"$n_\mathrm{{Hill}}$ = {n}",
             "time (h)", "Trans jump rate\n" r"($k_\mathrm{jump1}$ / max)",
             xmax=15, xticks=[0, 3, 6, 9, 12, 15])
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    p = yaml.safe_load((ROOT / "config/run/Lys2_LY.yaml").read_text(encoding="utf-8"))["parameters"]
    out_dir = ROOT / "outputs/model_laws"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_extension(out_dir / "extension_vs_length.pdf",
                   **{k: p[k] for k in ("l_commit", "k_dext", "k_off2", "l_ref", "l_half")})
    plot_opening(out_dir / "jumps_vs_time.pdf", tau_open=p["tau_open"])
