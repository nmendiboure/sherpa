import numpy as np
import matplotlib.pyplot as plt
import math

# ------------------------------------------------------
# Gamma distribution PDF
# ------------------------------------------------------
def gamma_pdf(x, k, theta):
    """
    Gamma density function (for x >= 0).
    k     : shape parameter
    theta : scale parameter
    """
    x = np.asarray(x)
    f = np.zeros_like(x, dtype=float)
    mask = x >= 0
    xm = x[mask]
    if xm.size > 0:
        f[mask] = (xm**(k - 1)) * np.exp(-xm / theta) / (math.gamma(k) * (theta**k))
    return f

# ------------------------------------------------------
# Genomatch time conversion
# ------------------------------------------------------
# 8 hours = 10,000 timesteps  ->  1 timestep = 2.88 seconds
step_duration_seconds = 8 * 3600 / 10_000
step_to_minutes = step_duration_seconds / 60.0

# Target biological delay = ~45 minutes
mean_minutes = 45.0
mean_steps = mean_minutes / step_to_minutes  # ≈ 937.5 steps

print(f"Fixed target mean delay: {mean_minutes:.1f} min ≈ {mean_steps:.1f} steps\n")

# ------------------------------------------------------
# List of k values to compare
# ------------------------------------------------------
ks = [3, 4, 5, 9, 10, 15, 20, 25, 30, 35]

# Compute theta for each k so that mean = k * theta ≈ mean_steps
thetas = {k: mean_steps / k for k in ks}

# ------------------------------------------------------
# Summary table printed in the console
# ------------------------------------------------------
print("Gamma(k, θ) parameters for a fixed mean ~45 minutes")
print("k (shape) | θ (steps) | SD (steps) | SD (minutes)")
print("-" * 60)
for k in ks:
    theta = thetas[k]
    sd_steps = (k**0.5) * theta            # variance = k θ² → SD = sqrt(k) θ
    sd_minutes = sd_steps * step_to_minutes
    print(f"{k:8d} | {theta:10.2f} | {sd_steps:10.2f} | {sd_minutes:11.2f}")

# ------------------------------------------------------
# Plot Gamma densities
# ------------------------------------------------------
x = np.linspace(0, 10_000, 4000)
plt.figure(figsize=(10, 6))

cmap = plt.cm.get_cmap("viridis", len(ks))  # one color per k

for i, k in enumerate(ks):
    theta = thetas[k]
    y = gamma_pdf(x, k, theta)
    plt.plot(
        x, y,
        linewidth=1.8,
        label=f"k={k}, θ≈{theta:.1f}"
    )

plt.title(
    "Gamma(k, θ) Densities with Fixed Mean ≈ 45 min\n"
    "k ∈ {3, 4, 5, 8, 10, 15, 20, 25, 30, 35} | θ adjusted so E[T] stays constant"
)
plt.xlabel("Simulation time (steps)")
plt.ylabel("f(x)")
plt.xlim(0, 10_000)
plt.ylim(bottom=0)
plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
plt.legend(title="Parameters (all centered at 45 min)", fontsize=8)

# Optional secondary axis in minutes
ax = plt.gca()
def steps_to_minutes(x_steps):
    return x_steps * step_to_minutes

def minutes_to_steps(x_minutes):
    return x_minutes / step_to_minutes

secax = ax.secondary_xaxis("top", functions=(steps_to_minutes, minutes_to_steps))
secax.set_xlabel("Time (minutes)")

plt.tight_layout()
plt.show()
