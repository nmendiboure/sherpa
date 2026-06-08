"""Identifiability / sloppiness of the accepted (near-Pareto) parameter ensemble. We PCA
the accepted params in the prior cube (rate params in log10, matching the QMC grid):
SMALL-variance directions are STIFF (the data constrains that parameter combination),
LARGE ones are SLOPPY (free). The stiff eigenvectors are the combinations the system
appears to tune -- the design-principle readout. A log eigen-spectrum is the classic
sloppy-model fingerprint, here with bootstrap confidence intervals.

Caveat: this is a posterior-covariance proxy (cov of the ABC-accepted ensemble ~ inverse
Hessian under a Laplace approx), bounded by the prior cube and inflated by the ABC
tolerance -- it tends to UNDERstate the condition number. We therefore cross-check the
three identifiability views that should agree: the ABC marginal entropy (inference/abc.py),
this PCA's per-parameter posterior spread, and -- if computed -- the mechanistic couplings
(sensitivity/couplings.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import sherpa.utils as utils
from sherpa.analysis.io import batch as io_batch


def _to_cube(acc: pd.DataFrame, changing, lo, hi, log_params) -> np.ndarray:
    """Standardise each accepted param to [0,1] over its prior range; rate params are
    taken in log10 first so 'narrow' means narrow on the scale they were sampled on."""
    cols = []
    for c in changing:
        x = acc[c].to_numpy(dtype=float)
        a, b = lo[c], hi[c]
        if c in log_params and a > 0 and b > 0:
            x = np.log10(np.clip(x, 1e-300, None))
            a, b = np.log10(a), np.log10(b)
        cols.append((x - a) / max(b - a, 1e-12))
    return np.column_stack(cols)


def _bootstrap_spectrum(Z: np.ndarray, n_boot: int = 300, seed: int = 0):
    """Percentile CIs on the ORDERED eigenvalues + condition number, by resampling the
    accepted rows. Eigenvalues are sorted ascending each replicate, so the CI is on the
    ordered spectrum (rank positions can swap for near-degenerate directions)."""
    n, d = Z.shape
    if n < d + 2:
        return None
    rng = np.random.default_rng(seed)
    eig = np.empty((n_boot, d), dtype=float)
    cond = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        Zb = Z[rng.integers(0, n, size=n)]
        wb = np.sort(np.clip(np.linalg.eigvalsh(np.cov(Zb, rowvar=False)), 0.0, None))
        eig[b] = wb
        cond[b] = wb[-1] / max(wb[0], 1e-12)
    return {"eig_lo": np.percentile(eig, 5, axis=0), "eig_hi": np.percentile(eig, 95, axis=0),
            "cond_lo": float(np.percentile(cond, 5)), "cond_hi": float(np.percentile(cond, 95))}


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
        if len(acc) < max(3, len(changing) + 1):
            print(f"[SLOPPY] skip {donor}: only {len(acc)} accepted sims -- too few for a covariance.")
            continue

        # standardize to the prior cube (rates in log10) so 'stiff' = narrow relative to the range
        Z = _to_cube(acc, changing, lo, hi, utils.LOG_PARAMS)
        cov = np.cov(Z, rowvar=False)
        w, V = np.linalg.eigh(cov)            # ascending eigenvalues; columns of V are eigenvectors
        boot = _bootstrap_spectrum(Z)

        spec = pd.DataFrame({"rank": range(len(w)), "eigenvalue": w,
                             "std_along_dir": np.sqrt(np.clip(w, 0.0, None))})
        if boot is not None:
            spec["eig_lo"], spec["eig_hi"] = boot["eig_lo"], boot["eig_hi"]
        spec.to_csv(out / f"sloppy_spectrum_{donor}.tsv", sep="\t", index=False)
        pd.DataFrame(V, index=changing, columns=[f"dir{i}" for i in range(len(w))]).to_csv(
            out / f"sloppy_vectors_{donor}.tsv", sep="\t")

        cond = float(w[-1] / max(w[0], 1e-12))
        cond_ci = f" (90% CI [{boot['cond_lo']:.1f}, {boot['cond_hi']:.1f}])" if boot else ""
        print(f"[SLOPPY] {donor}: {len(changing)} params, eig [{w[0]:.2e}, {w[-1]:.2e}], "
              f"condition number {cond:.1f}{cond_ci}", flush=True)
        stiff = pd.Series(V[:, 0], index=changing)
        print("  stiffest (most constrained) combination:")
        for p, v in stiff.reindex(stiff.abs().sort_values(ascending=False).index).head(4).items():
            print(f"    {p:18s} {v:+.2f}", flush=True)

        # ---- Cross-check the three identifiability views (they should agree) ----
        post_std = np.sqrt(np.clip(np.diag(cov), 0.0, None))   # marginal posterior spread per param (cube units)
        combined = pd.DataFrame({"param": changing, "post_std_cube": post_std,
                                 "stiffest_dir_loading": np.abs(V[:, 0])})
        abc_p = infer / f"abc_posterior_{donor}.tsv"
        if abc_p.is_file():
            abc = pd.read_csv(abc_p, sep="\t")[["param", "norm_entropy"]]
            combined = abc.merge(combined, on="param", how="outer")
            sub = combined.dropna(subset=["norm_entropy", "post_std_cube"])
            if len(sub) >= 3:
                rho = float(sub["norm_entropy"].corr(sub["post_std_cube"], method="spearman"))
                print(f"[SLOPPY] {donor}: ABC-entropy vs PCA posterior-spread concordance "
                      f"(Spearman) = {rho:+.2f} (positive = the two views agree on what is constrained)",
                      flush=True)
        combined = combined.sort_values("post_std_cube").reset_index(drop=True)
        combined.to_csv(out / f"identifiability_summary_{donor}.tsv", sep="\t", index=False)

        coupl_p = batch_dir / "analysis" / "sensitivity" / f"couplings_{donor}.tsv"
        if coupl_p.is_file():
            cp = pd.read_csv(coupl_p, sep="\t")
            if {"cv_r2_raw", "cv_r2_raw_plus_couplings"} <= set(cp.columns) and len(cp):
                dr = float(cp["cv_r2_raw_plus_couplings"].iloc[0]) - float(cp["cv_r2_raw"].iloc[0])
                print(f"[SLOPPY] {donor}: mechanistic couplings add {dr:+.3f} CV R^2 over raw params "
                      f"(sensitivity/couplings_{donor}.tsv) -- a third view of where the constraint lives.",
                      flush=True)

        if plot:
            import matplotlib.pyplot as plt
            plt.rcParams.update(utils.MPL_CARLITO_FONT)
            fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
            order = np.arange(1, len(w) + 1)
            ax.semilogy(order, w[::-1], "o-", color="#444")  # largest -> smallest
            if boot is not None:
                ax.fill_between(order, boot["eig_lo"][::-1], boot["eig_hi"][::-1],
                                color="#888", alpha=0.25, label="90% bootstrap CI")
                ax.legend(fontsize=8)
            ax.set_xlabel("eigen-direction (sloppy -> stiff)")
            ax.set_ylabel("variance (log)")
            ax.set_title(f"Parameter sloppiness spectrum ({donor})")
            ax.grid(True, which="both", alpha=0.3)
            fig.savefig(out / f"sloppy_spectrum_{donor}.{plot_format}", dpi=180)
            plt.close(fig)

    return out
