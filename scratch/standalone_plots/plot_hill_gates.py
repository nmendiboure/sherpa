# The two Hill gates of the model, for the thesis slides: the D-loop size gate on k_dext
# (filament.py, 1 - S(L)) and the tau_open gate on k_jump1 (simulation.py).
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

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


def hill(x, half, n):
    x = np.asarray(x, dtype=float)
    return x ** n / (half ** n + x ** n)


def draw_gate(ax, x, y, half, label, n, xlabel, ylabel, xmax, xticks):
    ax.plot(x, y, color=BLUE, lw=2.6, solid_capstyle="round", zorder=3)
    ax.plot([half, half], [0, 0.5], ls="--", lw=0.9, color=GUIDE, zorder=2)
    ax.plot([0, half], [0.5, 0.5], ls="--", lw=0.9, color=GUIDE, zorder=2)
    ax.plot(half, 0.5, "o", ms=6.5, color=BLUE, zorder=4)
    ax.annotate(label, (half, 0.5), xytext=(8, -12), textcoords="offset points",
                fontsize=10.5, va="center")
    ax.text(0.97, 0.06, rf"$n_\mathrm{{Hill}}$ = {n}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=10)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.03)
    ax.set_xticks(xticks)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0.0", "0.5", "1.0"])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def plot_dext_gate(out, l_half=80, n=4):
    # kdext = k_dext * (1 - S(L)),  1 - S(L) = L^n / (L_half^n + L^n)
    L = np.linspace(0, 290, 600)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    draw_gate(ax, L, hill(L, l_half, n), l_half, rf"$L_{{1/2}}$ = {l_half} nt", n,
              "D-loop length (nt)", "Probability to pass\nthe size gate",
              xmax=290, xticks=[0, 80, 160, 240])
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def plot_tau_open_gate(out, tau_open_min=180, n=2):
    # kjump1(t) = k_jump1_max * t^n / (tau_open^n + t^n),  t = 0 at the HO cut
    t_h = np.linspace(0, 15, 600)
    tau_h = tau_open_min / 60
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    draw_gate(ax, t_h, hill(t_h, tau_h, n), tau_h,
              rf"$\tau_\mathrm{{open}}$ = {tau_open_min} min", n,
              "time (h)", "Trans jump rate\n" r"($k_\mathrm{jump1}$ / max)",
              xmax=15, xticks=[0, 3, 6, 9, 12, 15])
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    out_dir = Path("scratch/standalone_plots/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dext_gate(out_dir / "hill_dext_L_half.pdf", l_half=80, n=4)
    plot_tau_open_gate(out_dir / "hill_tau_open.pdf", tau_open_min=180, n=2)
