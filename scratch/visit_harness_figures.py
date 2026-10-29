# Figures + summary of the visit harness (scratch/visit_harness.py): first LYS2 D-loop of a visit
# against q, the rate h(tau)/q, and the molecular state of the pinned filament.

import glob
import json
import os
from os.path import basename, join

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")


def load(d):
    with open(join(d, "meta.json")) as fh:
        m = json.load(fh)
    cols = {c: i for i, c in enumerate(m["stats"]["state_cols"])}
    st = np.load(join(d, "state.npy"))
    dl = {c: np.load(join(d, f"dloop_{c}.npy")) for c in ("visit", "t_creation", "size", "n_mm", "donor")}
    return m, cols, st, dl


def first_hom(dl, n_visits, n_steps):
    # step of the first LYS2 D-loop of each visit (n_steps if none), its size and mismatches
    T = np.full(n_visits, n_steps)
    size = np.full(n_visits, -1)
    hom = np.flatnonzero(dl["donor"] >= 0)
    for i in hom[np.lexsort((-dl["t_creation"][hom], dl["visit"][hom]))]:
        v = dl["visit"][i]
        T[v], size[v] = dl["t_creation"][i], dl["size"][i]
    return T, size


def hazard(T, n_steps, dt, width=15, min_risk=100):
    # Nelson-Aalen in bins of `width` steps: events / (visits at risk x time), cut when few are left
    at_risk = (T[:, None] >= np.arange(n_steps)[None, :]).sum(axis=0)
    events = np.bincount(T[T < n_steps], minlength=n_steps)
    edges = np.arange(0, n_steps + 1, width)
    h, mid = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if at_risk[a] < min_risk:
            break
        h.append(events[a:b].sum() / (at_risk[a:b].sum() * dt))
        mid.append((a + b) / 2 * dt)
    return np.array(mid), np.array(h)


def main(root, out):
    conds = {}
    for d in sorted(glob.glob(join(root, "A_*"))):
        m, cols, st, dl = load(d)
        nv, n = st.shape[:2]
        dt = m["params"]["dt_minutes"]
        T, size = first_hom(dl, nv, n)
        q = st[:, :, cols["kon_hom"]].sum() / max(st[:, :, cols["kon"]].sum(), 1)
        conds[basename(d)[2:]] = dict(m=m, cols=cols, st=st, T=T, size=size, dt=dt, n=n, q_kon=q)

    with open(join(root, "bins.json")) as fh:
        qmap_q = json.load(fh)
    grid = sorted((k for k in conds if not k.endswith(("_other", "_next"))), key=lambda k: qmap_q[k])
    cmap = plt.get_cmap("viridis")
    lq = np.log10([qmap_q[k] for k in grid])
    color = {k: cmap((np.log10(qmap_q[k]) - lq.min()) / (lq.max() - lq.min())) for k in grid}

    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    tau = lambda c: np.arange(c["n"]) * c["dt"]

    a = ax[0, 0]
    for k in grid:
        c = conds[k]
        a.plot(tau(c), (c["T"][:, None] <= np.arange(c["n"])).mean(axis=0), color=color[k], label=f"q {qmap_q[k]:.2g}")
    a.set(title="First D-loop with LYS2 in a visit", xlabel="visit age (min)", ylabel="fraction of visits")
    a.legend(fontsize=8, frameon=False)

    # h = q x h1 <=> -ln S(tau) / q is the same curve for every q
    a = ax[0, 1]
    for k in grid:
        c = conds[k]
        S = (c["T"][:, None] > np.arange(c["n"])).mean(axis=0)
        ok = (S > 0.01) & (S < 0.995)
        a.plot(tau(c)[ok], -np.log(S[ok]) / qmap_q[k], color=color[k])
    a.set(title="Cumulative D-loop rate per unit q", xlabel="visit age (min)", ylabel="-ln S / q",
          xscale="log", yscale="log")

    a = ax[0, 2]
    for k in grid:
        c = conds[k]
        got = c["size"] > 0
        if got.sum() > 50:
            a.hist(c["size"][got], bins=np.arange(0, 800, 20), histtype="step", density=True, color=color[k])
    a.set(title="Size of the first LYS2 D-loop", xlabel="size (nt)", ylabel="density")

    shown = [k for k in grid if k in ("q0.001", "q0.01", "q0.1", "donor")]
    for a, (title, f) in zip(ax[1, :2], (
            ("Off-target synaptic complexes", lambda c: c["st"][:, :, c["cols"]["n_frag"]] - c["st"][:, :, c["cols"]["n_frag_hom"]]),
            ("Nascent D-loops with LYS2", lambda c: c["st"][:, :, c["cols"]["n_dloop_hom"]]))):
        for k in shown:
            c = conds[k]
            a.plot(tau(c), f(c).mean(axis=0), color=color[k], label=f"q {qmap_q[k]:.2g}")
        a.set(title=title, xlabel="visit age (min)", ylabel="mean per visit")
        a.legend(fontsize=8, frameon=False)

    a = ax[1, 2]
    for k, ls in (("q0.001", "-"), ("q0.01", "-"), ("donor", "-")):
        for kk, style in ((k, "-"), (f"{k}_other" if k != "donor" else "donor_next", "--")):
            c = conds[kk]
            a.plot(tau(c), (c["T"][:, None] <= np.arange(c["n"])).mean(axis=0), style, color=color[k],
                   label=f"{c['m']['stats']['bin_name']} (q {qmap_q[kk]:.2g})")
    a.set(title="First D-loop with LYS2, same q", xlabel="visit age (min)", ylabel="fraction of visits", xscale="log")
    a.legend(fontsize=7, frameon=False)

    fig.tight_layout()
    os.makedirs(out, exist_ok=True)
    fig.savefig(join(out, "visit_harness_A_B.pdf"))
    fig.savefig(join(out, "visit_harness_A_B.png"), dpi=130)

    with open(join(out, "summary_visit__q.tsv"), "w") as fh:
        fh.write("condition\tbin\tq\tq_kon\tP_dloop_60min\tT50_min\tsize_med\tn_dloop_hom_mean_if_any\tn_free_mean\n")
        for k in sorted(conds, key=lambda k: qmap_q[k]):
            c = conds[k]
            got = c["T"] < c["n"]
            ndl = c["st"][:, :, c["cols"]["n_dloop_hom"]]
            fh.write(f"{k}\t{c['m']['stats']['bin_name']}\t{qmap_q[k]:.4g}\t{c['q_kon']:.4g}\t{got.mean():.4f}\t"
                     f"{np.median(c['T'][got]) * c['dt'] if got.any() else np.nan:.2f}\t"
                     f"{np.median(c['size'][got]) if got.any() else np.nan:.0f}\t"
                     f"{ndl[ndl > 0].mean() if (ndl > 0).any() else 0:.2f}\t"
                     f"{c['st'][:, :, c['cols']['n_free']].mean():.1f}\n")


if __name__ == "__main__":
    ROOT = "/home/nicolas/Documents/projects-data/sherpa/outputs/reduced/visit_harness/Lys2_LY"
    main(ROOT, out=ROOT)
