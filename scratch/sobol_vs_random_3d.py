import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc

def make_sobol_vs_random_full_fig(
    n=512,
    seed=42,
    filename="sobol_vs_random_layout_big3d_small2d.png",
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

    COLORS = {
        (0, 1): "tab:blue",
        (0, 2): "tab:green",
        (1, 2): "tab:orange",
    }

    # --- VISUAL KNOBS ---
    s3d_sob = 28   # <- BIGGER Sobol 3D points
    s3d_rnd = 14   # <- smaller Random 3D points
    a3d_sob = 0.95
    a3d_rnd = 0.70 # <- more transparent random
    s2d     = 5
    a2d     = 0.90

    fig = plt.figure(figsize=(14, 14), dpi=200)
    gs = fig.add_gridspec(
        nrows=3,
        ncols=6,
        height_ratios=[3, 1.0, 1.0],
        hspace=0.55,
        wspace=0.35,
    )

    # ---- 3D panels (same view angle for fairness)
    elev, azim = 28, -60

    ax_s3d = fig.add_subplot(gs[0, 0:3], projection="3d")
    ax_s3d.scatter(S[:, 0], S[:, 1], S[:, 2], s=s3d_sob, alpha=a3d_sob)
    ax_s3d.set_title("Sobol (QMC)")
    ax_s3d.set_xlabel("p1")
    ax_s3d.set_ylabel("p2")
    ax_s3d.set_zlabel("p3")
    ax_s3d.view_init(elev=elev, azim=azim)

    ax_r3d = fig.add_subplot(gs[0, 3:6], projection="3d")
    ax_r3d.scatter(R[:, 0], R[:, 1], R[:, 2], s=s3d_rnd, alpha=a3d_rnd)
    ax_r3d.set_title("Random uniform")
    ax_r3d.set_xlabel("p1")
    ax_r3d.set_ylabel("p2")
    ax_r3d.set_zlabel("p3")
    ax_r3d.view_init(elev=elev, azim=azim)

    # ---- 2D projection helper
    def proj(ax, X, i, j, title):
        ax.scatter(X[:, i], X[:, j], s=s2d, alpha=a2d, color=COLORS[(i, j)])
        ax.set_xlabel(f"p{i+1}")
        ax.set_ylabel(f"p{j+1}")
        ax.set_title(title, fontsize=10)

    # Row 2: Sobol projections
    proj(fig.add_subplot(gs[1, 0:2]), S, 0, 1, "Sobol: p1 vs p2")
    proj(fig.add_subplot(gs[1, 2:4]), S, 0, 2, "Sobol: p1 vs p3")
    proj(fig.add_subplot(gs[1, 4:6]), S, 1, 2, "Sobol: p2 vs p3")

    # Row 3: Random projections
    proj(fig.add_subplot(gs[2, 0:2]), R, 0, 1, "Random: p1 vs p2")
    proj(fig.add_subplot(gs[2, 2:4]), R, 0, 2, "Random: p1 vs p3")
    proj(fig.add_subplot(gs[2, 4:6]), R, 1, 2, "Random: p2 vs p3")

    fig.align_labels()

    if save:
        fig.savefig(filename, bbox_inches="tight")
        print(f"[OK] saved: {filename}")

    if show:
        plt.show()

    plt.close(fig)

if __name__ == "__main__":
    make_sobol_vs_random_full_fig(n=1024, save=False, show=True)
