import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc

plt.rcParams.update({"font.sans-serif": ["Arial", "Liberation Sans"], "mathtext.fontset": "custom",
                     "pdf.fonttype": 42})

# ---------- helpers ----------
def snap_to_grid(samples, gx, gy):
    x = samples[:, 0] * (gx.max() - gx.min()) + gx.min()
    y = samples[:, 1] * (gy.max() - gy.min()) + gy.min()
    xs = gx[np.argmin(np.abs(x[:, None] - gx[None, :]), axis=1)]
    ys = gy[np.argmin(np.abs(y[:, None] - gy[None, :]), axis=1)]
    return np.column_stack([xs, ys])

def light_grid(ax, gx, gy, alpha=0.12, s=8):
    X, Y = np.meshgrid(gx, gy, indexing="xy")
    ax.scatter(X.ravel(), Y.ravel(), s=s, alpha=alpha, color="0.6")
    ax.set_xlim(gx.min(), gx.max()); ax.set_ylim(gy.min(), gy.max())
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Parameter A"); ax.set_ylabel("Parameter B")

# ---------- base discrete grid ----------
gx = np.linspace(0, 1, 40)
gy = np.linspace(0, 1, 40)

# ---------- Sobol ----------
sob = qmc.Sobol(d=2, scramble=True, seed=42)
S1 = snap_to_grid(sob.random(n=128), gx, gy)
sob = qmc.Sobol(d=2, scramble=True, seed=42)  # regenerate, extend to 256
S2 = snap_to_grid(sob.random(n=256), gx, gy)
S1_set = set(map(tuple, S1))
new_mask_S = np.array([tuple(p) not in S1_set for p in S2])

# ---------- LHS ----------
lhs = qmc.LatinHypercube(d=2, seed=42)
L1 = snap_to_grid(lhs.random(n=128), gx, gy)
lhs = qmc.LatinHypercube(d=2, seed=42)
L2 = snap_to_grid(lhs.random(n=256), gx, gy)
L1_set = set(map(tuple, L1))
new_mask_L = np.array([tuple(p) not in L1_set for p in L2])

# ---------- plotting ----------
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
(ax_s_full, ax_s_budget, ax_s_add, ax_l_full, ax_l_budget, ax_l_add) = axes.ravel()

# ==== SOBOL LINE ====
# (1) full factorial grid
light_grid(ax_s_full, gx, gy, alpha=0.15, s=8)
ax_s_full.set_title("Full factorial (projection 2D)\nSobol line")

# (2) sobol budget (128 pts)
light_grid(ax_s_budget, gx, gy, alpha=0.08, s=6)
ax_s_budget.scatter(S1[:,0], S1[:,1], s=40, marker="x", linewidths=1.2, color="#ff7f0e")
ax_s_budget.set_title("Sobol sample (128 points)\nuniform and space-filling")

# (3) sobol additivity (128 → 256)
light_grid(ax_s_add, gx, gy, alpha=0.05, s=6)
ax_s_add.scatter(S1[:,0], S1[:,1], s=40, marker="x", linewidths=1.2, color="#ff7f0e", label="previous 128 pts")
ax_s_add.scatter(S2[new_mask_S,0], S2[new_mask_S,1], s=40, marker="x", linewidths=1.2, color="green", label="new 128 pts")
ax_s_add.legend(loc="upper right", frameon=False)
ax_s_add.set_title("Sobol additivity: new points\nfill remaining gaps uniformly")

# ==== LHS LINE ====
# (4) full factorial grid
light_grid(ax_l_full, gx, gy, alpha=0.15, s=8)
ax_l_full.set_title("Full factorial (projection 2D)\nLHS line")

# (5) lhs budget (128 pts)
light_grid(ax_l_budget, gx, gy, alpha=0.08, s=6)
ax_l_budget.scatter(L1[:,0], L1[:,1], s=40, marker="x", linewidths=1.2, color="#1f77b4")
ax_l_budget.set_title("LHS sample (128 points)\nuniform per dimension")

# (6) lhs non-nested (128 → 256)
light_grid(ax_l_add, gx, gy, alpha=0.05, s=6)
ax_l_add.scatter(L1[:,0], L1[:,1], s=40, marker="x", linewidths=1.2, color="#1f77b4", label="previous 128 pts")
ax_l_add.scatter(L2[new_mask_L,0], L2[new_mask_L,1], s=40, marker="x", linewidths=1.2, color="red", label="new 128 pts")
ax_l_add.legend(loc="upper right", frameon=False)
ax_l_add.set_title("LHS extension: new points\ndo not complement the first set")

# overall title
plt.suptitle(
    "Experimental design comparison — Sobol vs LHS\nSobol extends uniformly; LHS does not",
    fontsize=15, fontweight="bold", y=0.98
)
plt.tight_layout()
plt.show()

