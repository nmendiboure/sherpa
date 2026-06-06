"""Identifiability / sloppiness of the accepted (near-Pareto) parameter ensemble. We PCA
the accepted params in the [0,1] prior cube: SMALL-variance directions are STIFF (the data
constrains that parameter combination), LARGE ones are SLOPPY (free). The stiff eigenvectors
are the combinations the system appears to tune -- the design-principle readout. A log
eigen-spectrum is the classic sloppy-model fingerprint."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch


def main(batch_dir, *, output_dir=None, infer_dir=None, plot=True, plot_format="png"):
    batch_dir = Path(batch_dir).expanduser().resolve()
    _sd, df_params, _f, donors, _nc, _ntp = io_batch.resolve_sim_dirs(batch_dir)

    infer = Path(infer_dir) if infer_dir else (batch_dir / "analysis" / "inference")
    out = Path(output_dir) if output_dir else infer
    out.mkdir(parents=True, exist_ok=True)

    ignore = {"uid", "n_cells", "capture_every"}
    changing = [c for c in df_params.columns if c not in ignore and df_params[c].nunique(dropna=True) > 1]
    lo = {c: float(df_params[c].min()) for c in changing}
    hi = {c: float(df_params[c].max()) for c in changing}

    for donor in donors:
        acc_p = infer / f"abc_accepted_{donor}.tsv"
        if not acc_p.is_file():
            print(f"[SLOPPY] skip {donor}: {acc_p.name} missing (run `sherpa infer` first)")
            continue
        acc = pd.read_csv(acc_p, sep="\t")
        # standardize to the prior cube so 'stiff' = narrow relative to the explored range
        Z = np.column_stack([(acc[c].to_numpy(dtype=float) - lo[c]) / max(hi[c] - lo[c], 1e-12)
                             for c in changing])
        cov = np.cov(Z, rowvar=False)
        w, V = np.linalg.eigh(cov)            # ascending eigenvalues; columns of V are eigenvectors

        spec = pd.DataFrame({"rank": range(len(w)), "eigenvalue": w,
                             "std_along_dir": np.sqrt(np.clip(w, 0.0, None))})
        spec.to_csv(out / f"sloppy_spectrum_{donor}.tsv", sep="\t", index=False)
        pd.DataFrame(V, index=changing, columns=[f"dir{i}" for i in range(len(w))]).to_csv(
            out / f"sloppy_vectors_{donor}.tsv", sep="\t")

        cond = float(w[-1] / max(w[0], 1e-12))
        print(f"[SLOPPY] {donor}: {len(changing)} params, eig [{w[0]:.2e}, {w[-1]:.2e}], "
              f"condition number {cond:.1f}", flush=True)
        stiff = pd.Series(V[:, 0], index=changing)
        print("  stiffest (most constrained) combination:")
        for p, v in stiff.reindex(stiff.abs().sort_values(ascending=False).index).head(4).items():
            print(f"    {p:18s} {v:+.2f}", flush=True)

        if plot:
            import matplotlib.pyplot as plt
            import sherpa.utils as utils
            plt.rcParams.update(utils.MPL_CARLITO_FONT)
            fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
            ax.semilogy(range(1, len(w) + 1), w[::-1], "o-", color="#444")  # largest -> smallest
            ax.set_xlabel("eigen-direction (sloppy -> stiff)")
            ax.set_ylabel("variance (log)")
            ax.set_title(f"Parameter sloppiness spectrum ({donor})")
            ax.grid(True, which="both", alpha=0.3)
            fig.savefig(out / f"sloppy_spectrum_{donor}.{plot_format}", dpi=180)
            plt.close(fig)

    return out
