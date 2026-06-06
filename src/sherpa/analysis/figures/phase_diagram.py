"""Phase diagram: project the sweep onto the two parameters most associated with the
combined DLC+DLE distance and colour the (p1,p2) grid by the median distance -- a map of
where good fits live (regime boundaries), with the accepted ensemble + best fit overlaid.
Turns the 'bazaar' of sims into intuition."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch


def _rank01(s: pd.Series) -> np.ndarray:
    return s.rank(method="average").to_numpy(dtype=float) / max(1, len(s))


def main(batch_dir, *, output_dir=None, infer_dir=None, axes=None, plot_format="png"):
    import matplotlib.pyplot as plt
    import sherpa.utils as utils
    plt.rcParams.update(utils.MPL_CARLITO_FONT)

    batch_dir = Path(batch_dir).expanduser().resolve()
    _sd, df_params, _f, donors, _nc, _ntp = io_batch.resolve_sim_dirs(batch_dir)
    infer = Path(infer_dir) if infer_dir else (batch_dir / "analysis" / "inference")
    out = Path(output_dir) if output_dir else (batch_dir / "analysis" / "figures")
    out.mkdir(parents=True, exist_ok=True)

    ignore = {"uid", "n_cells", "capture_every"}
    changing = [c for c in df_params.columns if c not in ignore and df_params[c].nunique(dropna=True) > 1]

    for donor in donors:
        ps = infer / f"pareto_scores_{donor}.tsv"
        if not ps.is_file():
            print(f"[PHASE] skip {donor}: {ps.name} missing (run `sherpa infer` first)")
            continue
        df = pd.read_csv(ps, sep="\t", dtype={"uid": str})
        df["dist"] = _rank01(df["score_total_dlc"]) + _rank01(df["score_total_dle"])

        if axes:
            p1, p2 = axes
        else:
            corr = {c: abs(pd.Series(df[c]).corr(df["dist"], method="spearman")) for c in changing}
            p1, p2 = sorted(corr, key=lambda c: corr[c], reverse=True)[:2]

        piv = (df.groupby([p1, p2])["dist"].median().reset_index()
                 .pivot(index=p2, columns=p1, values="dist").sort_index().sort_index(axis=1))

        fig, ax = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
        im = ax.pcolormesh(piv.columns.astype(float), piv.index.astype(float), piv.values,
                           cmap="viridis_r", shading="nearest")
        fig.colorbar(im, ax=ax, label="median combined distance (low = good)")

        acc_p = infer / f"abc_accepted_{donor}.tsv"
        if acc_p.is_file():
            acc = pd.read_csv(acc_p, sep="\t")
            ax.scatter(acc[p1], acc[p2], s=9, c="white", edgecolors="k", lw=0.3, alpha=0.6, label="accepted")
        best = df.loc[df["dist"].idxmin()]
        ax.scatter([best[p1]], [best[p2]], marker="*", s=320, c="red", edgecolors="k",
                   lw=0.6, zorder=5, label="best fit")

        ax.set_xlabel(p1)
        ax.set_ylabel(p2)
        ax.set_title(f"Phase diagram ({donor}): {p1} vs {p2}")
        ax.legend(fontsize=8, loc="best")
        p = out / f"phase_diagram_{donor}.{plot_format}"
        fig.savefig(p, dpi=180)
        plt.close(fig)
        print(f"[PHASE] {donor}: axes=({p1}, {p2}) -> {p.name}")

    return out
