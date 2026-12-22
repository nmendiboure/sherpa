import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc

plt.rcParams.update({"font.sans-serif": ["Arial", "Liberation Sans"], "mathtext.fontset": "custom",
                     "pdf.fonttype": 42})

def make_sobol_vs_random_full_fig(
    n=512,
    seed=42,
    filename="sobol_vs_random_layout_big3d_small2d.pdf",
    show=True,
    save=False,
):
    # Sobol prefers powers of 2
    if n & (n - 1) != 0:
        n = 1 << (n - 1).bit_length()

    sob = qmc.Sobol(d=3, scramble=True, seed=seed)
    X_sob = sob.random(n)

    rng = np.random.default_rng(seed)
    X_rnd = rng.random((n, 3))

    def rescale(x, lo=-100, hi=100):
        return lo + (hi - lo) * x

    S = rescale(X_sob)
    R = rescale(X_rnd)

    COLORS = {(0, 1): "tab:blue", (0, 2): "tab:green", (1, 2): "tab:orange"}

    # --- VISUAL KNOBS ---
    s3d_sob = 10
    s3d_rnd = 10
    a3d_sob = 0.76
    a3d_rnd = 0.76
    s2d     = 5
    a2d     = 0.90

    # --- FIGURE / GRID ---
    fig = plt.figure(figsize=(14, 10.6), dpi=200)
    outer = fig.add_gridspec(
        nrows=2,
        ncols=1,
        height_ratios=[3.1, 2.3],
        hspace=0.22,
    )

    # Top: 1x2 big 3D
    top = outer[0].subgridspec(1, 2, wspace=0.10)

    # Bottom: 2x3 small squares (slightly bigger tiles)
    bot = outer[1].subgridspec(
        2, 3,
        wspace=0.28,
        hspace=0.38,
    )

    elev, azim = 28, -60

    ax_s3d = fig.add_subplot(top[0, 0], projection="3d")
    ax_s3d.scatter(S[:, 0], S[:, 1], S[:, 2], s=s3d_sob, alpha=a3d_sob)
    ax_s3d.set_title("Sobol (QMC)")
    ax_s3d.set_xlabel("p1")
    ax_s3d.set_ylabel("p2")
    ax_s3d.set_zlabel("p3")
    ax_s3d.view_init(elev=elev, azim=azim)

    ax_r3d = fig.add_subplot(top[0, 1], projection="3d")
    ax_r3d.scatter(R[:, 0], R[:, 1], R[:, 2], s=s3d_rnd, alpha=a3d_rnd)
    ax_r3d.set_title("Random uniform")
    ax_r3d.set_xlabel("p1")
    ax_r3d.set_ylabel("p2")
    ax_r3d.set_zlabel("p3")
    ax_r3d.view_init(elev=elev, azim=azim)

    def _make_square(ax):
        # Forces the axes box to be square (best for "small square tiles")
        try:
            ax.set_box_aspect(1)  # matplotlib >= 3.3
        except Exception:
            ax.set_aspect("equal", adjustable="box")

    # 2D projection helper (small square tiles)
    def proj(ax, X, i, j, title):
        ax.scatter(X[:, i], X[:, j], s=s2d, alpha=a2d, color=COLORS[(i, j)])
        ax.set_xlabel(f"p{i+1}", fontsize=9)
        ax.set_ylabel(f"p{j+1}", fontsize=9)
        ax.set_title(title, fontsize=9)

        # Make them true squares + same ranges
        ax.set_xlim(-100, 100)
        ax.set_ylim(-100, 100)
        _make_square(ax)

        ax.tick_params(labelsize=8)

    # Row 1 bottom: Sobol projections
    proj(fig.add_subplot(bot[0, 0]), S, 0, 1, "Sobol: p1 vs p2")
    proj(fig.add_subplot(bot[0, 1]), S, 0, 2, "Sobol: p1 vs p3")
    proj(fig.add_subplot(bot[0, 2]), S, 1, 2, "Sobol: p2 vs p3")

    # Row 2 bottom: Random projections
    proj(fig.add_subplot(bot[1, 0]), R, 0, 1, "Random: p1 vs p2")
    proj(fig.add_subplot(bot[1, 1]), R, 0, 2, "Random: p1 vs p3")
    proj(fig.add_subplot(bot[1, 2]), R, 1, 2, "Random: p2 vs p3")

    # Slight global padding (helps for PDF export)
    fig.tight_layout(pad=0.6)

    if save:
        fig.savefig(filename, bbox_inches="tight")
        print(f"[OK] saved: {filename}")

    if show:
        plt.show()

    plt.close(fig)

if __name__ == "__main__":
    make_sobol_vs_random_full_fig(n=256, save=True, show=True)
