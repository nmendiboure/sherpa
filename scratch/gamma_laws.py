
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import math

def gamma_pdf(x, k, theta):
    x = np.asarray(x)
    f = np.zeros_like(x, dtype=float)
    mask = x >= 0
    xm = x[mask]
    if xm.size > 0:
        f[mask] = (xm**(k-1)) * np.exp(-xm/theta) / (math.gamma(k) * (theta**k))
    return f

x = np.linspace(0, 12000, 3000)
ks = [3,4,5]
thetas = [300,400,500]

linestyles = {
    3: (0, ()),   # dash-dot-like
    4: (0, (1, 3)),         # dotted
    5: (0, (7, 3, 1, 3, 1, 3)),  # complex pattern
}

# Use distinct colors for θ
cmap = plt.cm.get_cmap('tab10')
theta_colors = {th: cmap(i) for i, th in enumerate(thetas)}

plt.figure(figsize=(10, 6))

for k in ks:
    for th in thetas:
        y = gamma_pdf(x, k, th)
        plt.plot(
            x, y,
            linestyle=linestyles[k],
            color=theta_colors[th],
            linewidth=1.8,
            label=f"k={k}, θ={th}"
        )

plt.title("Densités Gamma(k, θ) — k∈{3,4,5}, θ∈{300,400,500}\nStyle de ligne = k, Couleur = θ")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.xlim(0, 12000)
plt.ylim(bottom=0)
plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5)

# Legends
k_handles = [
    mlines.Line2D([], [], color='black', linestyle=linestyles[k], linewidth=2, label=f"k = {k}")
    for k in ks
]

theta_handles = [
    mlines.Line2D([], [], color=theta_colors[th], linestyle='-', linewidth=2, label=f"θ = {th}")
    for th in thetas
]

legend1 = plt.legend(handles=k_handles, title="Forme (k)", loc="upper right")
plt.gca().add_artist(legend1)
plt.legend(handles=theta_handles, title="Échelle (θ)", loc="upper center", ncol=3)
plt.show()



