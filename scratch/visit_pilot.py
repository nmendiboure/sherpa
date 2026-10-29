# Pilot of the visit block: do the reference findings hold across theta_M?
#   linearity  T50 at each q against the one predicted from q 0.003 by h = q * h1
#   twins      same q, other bin: first D-loop law (KS)
#   seeds      spread of T50 over the seeds of the check thetas
#   off-target share of the D-loops that are not on a donor
#   size       median D-loop size against q

import glob
from os.path import basename, join

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from sherpa.reduced.visit.store import Design, Visit

matplotlib.use("Agg")


def first_minutes(v):
    t = v.first().astype(np.float64)
    t[t >= len(v.state_mean)] = np.inf
    return t * v.dt_minutes


def t50_linear(t0, q0, q, tau):
    # S_q(tau) = S_q0(tau)^(q / q0): first tau where it falls under 1/2
    s = (t0[:, None] > tau).mean(axis=0) ** (q / q0)
    k = np.flatnonzero(s <= 0.5)
    return tau[k[0]] if len(k) else np.nan


def load(root, design):
    rows = []
    for path in sorted(glob.glob(join(root, "*"))):
        if ".tmp." in path or ".old." in path:
            continue
        v = Visit(path)
        p = v.params
        label = basename(path).split("__", 1)[1]
        t = first_minutes(v)
        hom = v.dloop_donor >= 0
        rows.append({"row": p["row"], "theta_id": p["theta_id"], "rep": p["rep"], "label": label, "q": p["q"],
                     "t": t, "t50": np.median(t), "p60": np.isfinite(t).mean(),
                     "n_hom": hom.sum() / v.n_visits, "off": (~hom).sum() / max(len(hom), 1),
                     "size": np.median(v.dloop_size[hom]) if hom.any() else np.nan,
                     "seconds": v.meta["stats"]["seconds"]})
    return pd.DataFrame(rows)


def main(design_dir, root, out):
    d = Design(design_dir)
    df = load(root, d)
    tau = np.arange(0, 60, 1 / 30)
    main_ = df[~df.label.str.endswith("_twin") & (df.rep == 0)]
    print(f"{len(df)} tasks, {df.seconds.sum() / 3600:.1f} h of fill, slowest {df.seconds.max():.0f} s")

    # linearity, per theta, from q 0.003
    lin = []
    for th, g in main_.groupby("theta_id"):
        base = g[g.label == "q0.003"]
        if base.empty:
            continue
        t0, q0 = base.t.iloc[0], base.q.iloc[0]
        for _, r in g.iterrows():
            pred = t50_linear(t0, q0, r.q, tau)
            lin.append({"theta_id": th, "label": r.label, "q": r.q, "t50": r.t50, "t50_lin": pred,
                        "ratio": r.t50 / pred if np.isfinite(r.t50) and pred > 0 else np.nan})
    lin = pd.DataFrame(lin)
    print("\nT50 / T50 predicted from q 0.003 (h = q h1), quantiles over theta")
    print(lin.groupby("label").ratio.describe(percentiles=[0.1, 0.5, 0.9])[["count", "10%", "50%", "90%"]].round(2))

    # twins
    tw = []
    for _, r in df[df.label.str.endswith("_twin")].iterrows():
        m = df[(df.row == r.row) & (df.label == r.label.removesuffix("_twin"))].iloc[0]
        tw.append({"theta_id": r.theta_id, "label": m.label, "q": m.q, "q_twin": r.q,
                   "t50": m.t50, "t50_twin": r.t50, "ks_p": ks_2samp(m.t, r.t).pvalue})
    tw = pd.DataFrame(tw)
    print("\ntwins (same q, other bin)")
    print(tw.round(3).to_string(index=False))

    # seeds
    seeds = df[(df.theta_id < d.n_check) & ~df.label.str.endswith("_twin")].groupby(["theta_id", "label"]).t50
    cv = (seeds.std() / seeds.mean()).unstack()
    print("\nT50 spread over seeds (sd / mean)")
    print(cv.round(3))

    print("\noff-target share of D-loops: max over theta", df.off.max().round(4),
          "| theta with > 1 %:", sorted(df[df.off > 0.01].theta_id.unique().tolist()))
    sz = main_.pivot_table(index="theta_id", columns="label", values="size")
    print("\nmedian D-loop size, q 0.1 / q 0.001, quantiles over theta",
          (sz["q0.1"] / sz["q0.001"]).quantile([0.1, 0.5, 0.9]).round(2).tolist())

    # figure: T50 against q per theta, and the ratio to the linear prediction
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for th, g in main_.sort_values("q").groupby("theta_id"):
        ax[0].plot(g.q, g.t50, color="k" if th == 0 else "0.6", lw=2 if th == 0 else 0.8, marker="o", ms=2)
    ax[0].set(xscale="log", yscale="log", title="Median time to the first donor D-loop", xlabel="q", ylabel="T50 (min)")
    for lab, g in lin.groupby("label"):
        ax[1].scatter(np.full(len(g), g.q.median()), g.ratio, s=8, color="0.4")
    ax[1].axhline(1, color="k", lw=0.8)
    ax[1].set(xscale="log", title="T50 against h = q h1 (from q 0.003)", xlabel="q", ylabel="observed / linear")
    for th, g in main_.sort_values("q").groupby("theta_id"):
        ax[2].plot(g.q, g["size"], color="k" if th == 0 else "0.6", lw=2 if th == 0 else 0.8, marker="o", ms=2)
    ax[2].set(xscale="log", title="Median donor D-loop size", xlabel="q", ylabel="size (nt)")
    fig.tight_layout()
    fig.savefig(join(out, "visit_pilot.png"), dpi=130)
    df.drop(columns="t").to_csv(join(out, "visit_pilot_tasks.tsv"), sep="\t", index=False)
    lin.to_csv(join(out, "visit_pilot_linearity.tsv"), sep="\t", index=False)
    print(f"\n-> {out}")


if __name__ == "__main__":
    O = "/home/nicolas/Documents/projects-data/sherpa/outputs/reduced/caches"
    KEY = "Lys2_LY__AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb__5kb_raw__eps0.01__n32_c4x4_s0"
    OUT = "/home/nicolas/Documents/projects-data/sherpa/outputs/reduced/visit_pilot"
    import os
    os.makedirs(OUT, exist_ok=True)
    main(join(O, "visit_design", KEY), join(O, "visit", KEY), OUT)
