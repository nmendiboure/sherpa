# F: what the Rdh54 density does to a visit (harness runs F_rdh<x>_<bin>): first LYS2 D-loop,
# D-loop sizes, and the extension chance those sizes give through koff2 (fate formula, reference theta_N).

import json
from os.path import join

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yaml

import visit_harness_figures as vf
from anchored_phase import koff2_of

matplotlib.use("Agg")

RDH = (0, 2, 5, 20)
BINS = ("q0.001", "q0.01", "q0.1", "donor")


def p_extension(sizes, p):
    # chance a nascent D-loop is extended before koff2: (a / (a + koff2))^n_dext, a = n_dext * r_dext
    a = p["n_dext"] * p["r_dext"]
    k = np.array([koff2_of(s, p) for s in sizes])
    return (a / (a + k)) ** p["n_dext"]


def main(root, yaml_path):
    with open(yaml_path) as fh:
        p = yaml.safe_load(fh)["parameters"]
    with open(join(root, "bins.json")) as fh:
        q = json.load(fh)
    cmap = plt.get_cmap("magma")
    color = {r: cmap(0.15 + 0.7 * i / (len(RDH) - 1)) for i, r in enumerate(RDH)}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    rows = []
    for r in RDH:
        for lab in BINS:
            m, cols, st, dl = vf.load(join(root, f"F_rdh{r}_{lab}"))
            nv, n = st.shape[:2]
            dt = m["params"]["dt_minutes"]
            T, _ = vf.first_hom(dl, nv, n)
            S = (T[:, None] > np.arange(n)).mean(axis=0)
            sizes = dl["size"][dl["donor"] >= 0]
            pe = p_extension(sizes, p) if len(sizes) else np.array([np.nan])
            i5 = int(round(5 / dt))
            rows.append((r, lab, q[lab], (T < n).mean(), np.median(T[T < n]) * dt if (T < n).any() else np.nan,
                         -np.log(S[i5]) / q[lab] if 0 < S[i5] < 1 else np.nan,
                         np.median(sizes) if len(sizes) else np.nan, pe.mean()))
            tau = np.arange(n) * dt
            if lab == "q0.01":
                ax[0].plot(tau, 1 - S, color=color[r], label=f"{r} /kb")
                ax[1].hist(sizes, bins=np.arange(0, 1000, 20), histtype="step", density=True, color=color[r],
                           label=f"{r} /kb")
    ax[0].set(title="First D-loop with LYS2 in a visit, q 0.01", xlabel="visit age (min)", ylabel="fraction of visits")
    ax[1].set(title="Size of LYS2 D-loops, q 0.01", xlabel="size (nt)", ylabel="density")
    for lab, ls in zip(BINS, (":", "-.", "--", "-")):
        xs = [row[0] for row in rows if row[1] == lab]
        ax[2].plot(xs, [row[7] for row in rows if row[1] == lab], ls, marker="o", color="k", label=f"q {q[lab]:.2g}")
    ax[2].set(title="D-loop extension before koff2", xlabel="Rdh54 (per kb)", ylabel="mean probability",
              xscale="symlog", ylim=(0, 1))
    for a in ax:
        a.legend(frameon=False, fontsize=8, title="Rdh54" if a is not ax[2] else None)
    fig.tight_layout()
    fig.savefig(join(root, "rdh54_density_F.png"), dpi=130)
    fig.savefig(join(root, "rdh54_density_F.pdf"))
    print(f"{'rdh/kb':>6} {'bin':>7} {'q':>7} {'P_DL30':>7} {'T50':>6} {'H/q@5':>6} {'size_med':>8} {'P_ext':>6}")
    for row in rows:
        print(f"{row[0]:>6} {row[1]:>7} {row[2]:7.2g} {row[3]:7.3f} {row[4]:6.2f} {row[5]:6.1f} {row[6]:8.0f} {row[7]:6.3f}")


if __name__ == "__main__":
    ROOT = "/home/nicolas/Documents/projects-data/sherpa/outputs/reduced/visit_harness/Lys2_LY"
    main(ROOT, "yaml/Lys2_LY.yaml")
