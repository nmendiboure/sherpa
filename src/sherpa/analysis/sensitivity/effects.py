"""QUALITATIVE per-observable sensitivity (phase A, exploratory). No model, no
assumptions, nothing to trust-gate: just LOOK at the data.

For every (parameter, metric) pair we draw the main-effect curve E[Y | level of the
parameter] with a bootstrap band, exploiting the fact that the QMC samples the 11
parameters INDEPENDENTLY -- so averaging over the other (varying) parameters returns
the true marginal effect of the one on the x-axis, with no confounding. Because the
parameters live on a discrete grid, the grouping is EXACT (no arbitrary binning).

Paper-ready (PNAS / eLife) outputs under analysis/sensitivity/:
  - effects_by_family.pdf      : multipage, ONE family per page (rows = its metrics,
                                 cols = the 11 parameters). The legible detail figure.
  - effects_overview.{pdf,png} : the full 28 x 11 small-multiples matrix, the glance.
  - effects_target_correlation.{pdf,png} : Spearman correlation between targets,
                                 clustered -- a visual check of the de-redundification.
  - effects_main_curves.tsv    : the curves as a tidy table.

This is the ground truth you fall back to: if the quantitative ranking (importance.py)
looks odd, come back here and SEE what the parameter actually does."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch
from sherpa.analysis.reduce.stats import KEY_METRICS_FAMILIES, detect_metric_columns

# Wong colour-blind-safe palette (blue accent), and journal-grade vector style.
_ACCENT = "#0072B2"
_PAPER_RC = {
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "axes.titlesize": 8, "axes.labelsize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "lines.linewidth": 1.0, "legend.fontsize": 6, "figure.dpi": 150,
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,   # embed editable TrueType text (journal req.)
}


def _short_label(metric: str) -> str:
    """Compact a 5-token metric name for axis labels: 'level quantity [cond] stat',
    keeping the conditioning token only when it carries meaning (e.g. per_pos_cell,
    cond_dloop) so count metrics stay unambiguous."""
    parts = metric.split("__")
    if len(parts) >= 5:
        cond = parts[3] if parts[3] not in ("raw", "event") else ""
        return " ".join(t for t in (parts[0], parts[2], cond, parts[-1]) if t)
    return metric.replace("__", " ")


def _boot_median_ci(
    vals: np.ndarray, n_boot: int, rng: np.random.Generator, lo: float = 5.0, hi: float = 95.0
) -> Tuple[float, float, float]:
    """Median + percentile bootstrap CI of the median (uncertainty on the central
    estimate, not the spread of Y). Returns (median, ci_lo, ci_hi)."""
    vals = vals[np.isfinite(vals)]
    n = vals.size
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    med = float(np.median(vals))
    if n < 5 or n_boot <= 0:
        return med, med, med
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_meds = np.median(vals[idx], axis=1)
    return med, float(np.percentile(boot_meds, lo)), float(np.percentile(boot_meds, hi))


def _resolve_targets(
    df: pd.DataFrame, df_params: pd.DataFrame, all_metrics: bool
) -> List[Tuple[str, str]]:
    """Ordered (family, metric) list. Default = the curated KEY_METRICS_FAMILIES
    targets present in df; --all-metrics = every detected metric column."""
    if all_metrics:
        return [("all metrics", m) for m in detect_metric_columns(df, df_params)]
    out: List[Tuple[str, str]] = []
    for fam, mets in KEY_METRICS_FAMILIES.items():
        for m in mets:
            if m in df.columns:
                out.append((fam, m))
    return out


def _draw_cell(ax, levels: np.ndarray, center, lo, hi, *, log: bool) -> None:
    levels = np.asarray(levels, dtype=float)
    if log and np.all(levels > 0):
        ax.set_xscale("log")
    ax.fill_between(levels, lo, hi, color=_ACCENT, alpha=0.18, linewidth=0)
    ax.plot(levels, center, "-", color=_ACCENT, lw=1.0)
    ax.plot(levels, center, "o", color=_ACCENT, ms=2.0, mec="white", mew=0.3)
    ax.margins(x=0.04)


def _render_grid(
    curves: Dict[Tuple[str, str], tuple],
    targets: Sequence[Tuple[str, str]],
    params: Sequence[str],
    log_params: set,
    *,
    title: str,
    row_h: float,
    col_w: float,
):
    """One small-multiples grid: rows = targets, cols = params. Columns share x
    (same parameter), rows share y (same metric) so magnitudes are comparable."""
    import matplotlib.pyplot as plt
    n_tar, n_par = len(targets), len(params)
    fig, axes = plt.subplots(
        n_tar, n_par, figsize=(col_w * n_par + 1.2, row_h * n_tar + 0.8),
        squeeze=False, sharex="col", sharey="row", constrained_layout=True,
    )
    for i, (_fam, m) in enumerate(targets):
        for j, p in enumerate(params):
            ax = axes[i][j]
            lv, c, lo, hi = curves.get((m, p), (None, None, None, None))
            if lv is None or len(lv) == 0 or not np.any(np.isfinite(c)):
                ax.set_axis_off()
                continue
            _draw_cell(ax, lv, c, lo, hi, log=(p in log_params))
            if i == 0:
                ax.set_title(p, fontsize=7, pad=3)
            if j == 0:
                ax.set_ylabel(_short_label(m), rotation=0, ha="right", va="center",
                              fontsize=6, labelpad=2)
    fig.suptitle(title, fontsize=10)
    return fig


def main(
    batch_dir,
    *,
    output_dir=None,
    stats_path=None,
    all_metrics: bool = False,
    n_boot: int = 400,
    seed: int = 0,
    dpi: int = 300,
) -> Optional[Dict[str, Path]]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import sherpa.utils as utils
    plt.rcParams.update(utils.MPL_CARLITO_FONT)
    plt.rcParams.update(_PAPER_RC)

    batch_dir = Path(batch_dir).expanduser().resolve()
    _sd, df_params, _f, _donors, _nc, _ntp = io_batch.resolve_sim_dirs(batch_dir)

    stats_p = Path(stats_path) if stats_path else (batch_dir / "analysis" / "statistics" / "stats_summary.tsv")
    out = Path(output_dir) if output_dir else (batch_dir / "analysis" / "sensitivity")
    out.mkdir(parents=True, exist_ok=True)

    if not stats_p.is_file():
        print(f"[EFFECTS] skip: {stats_p} missing (run `sherpa stats` first)")
        return None
    df = pd.read_csv(stats_p, sep="\t", dtype={"uid": str})

    ignore = {"uid", "n_cells", "capture_every"}
    changing = [c for c in df_params.columns
                if c not in ignore and c in df.columns and df_params[c].nunique(dropna=True) > 1]
    targets = _resolve_targets(df, df_params, all_metrics)
    if not targets or not changing:
        print("[EFFECTS] skip: no targets / no changing params.")
        return None
    log_params = set(getattr(utils, "LOG_PARAMS", set()))
    rng = np.random.default_rng(seed)
    print(f"[EFFECTS] {len(targets)} targets x {len(changing)} params on {len(df)} sims", flush=True)

    # --- precompute every curve ONCE (median + bootstrap band), reused by all figures ---
    curves: Dict[Tuple[str, str], tuple] = {}
    rows = []
    seen_m = {m for _, m in targets}
    for m in seen_m:
        ym = df[[*changing, m]]
        for p in changing:
            sub = ym[[p, m]].dropna()
            if sub.empty:
                curves[(m, p)] = (np.array([]), [], [], [])
                continue
            lv, c, lo, hi = [], [], [], []
            for level, grp in sub.groupby(p)[m]:
                med, clo, chi = _boot_median_ci(grp.to_numpy(dtype=float), n_boot, rng)
                lv.append(float(level)); c.append(med); lo.append(clo); hi.append(chi)
                rows.append({"target": m, "param": p, "level": float(level),
                             "median": med, "ci_lo": clo, "ci_hi": chi})
            curves[(m, p)] = (np.array(lv, dtype=float), c, lo, hi)
    tidy = out / "effects_main_curves.tsv"
    fam_of = {m: fam for fam, m in targets}
    tdf = pd.DataFrame(rows)
    tdf.insert(0, "family", tdf["target"].map(fam_of))
    tdf.to_csv(tidy, sep="\t", index=False)

    # --- (1) multipage PDF: one family (or chunk) per page -- the legible figure ---
    if all_metrics:
        groups = [(f"all metrics [{i+1}]", targets[i:i + 12]) for i in range(0, len(targets), 12)]
    else:
        groups = []
        for fam in dict.fromkeys(f for f, _ in targets):
            groups.append((fam, [(f, m) for f, m in targets if f == fam]))
    f_fam = out / "effects_by_family.pdf"
    with PdfPages(f_fam) as pdf:
        for fam, sub in groups:
            fig = _render_grid(curves, sub, changing, log_params,
                               title=f"Main-effect curves — {fam}", row_h=1.25, col_w=0.95)
            pdf.savefig(fig); plt.close(fig)

    # --- (2) full overview matrix (the glance), vector + raster ---
    figo = _render_grid(curves, targets, changing, log_params,
                        title=f"Main-effect curves  E[metric | parameter level]  ({len(df)} QMC sims)",
                        row_h=0.62, col_w=0.95)
    f_ov_pdf = out / "effects_overview.pdf"
    f_ov_png = out / "effects_overview.png"
    figo.savefig(f_ov_pdf); figo.savefig(f_ov_png, dpi=dpi); plt.close(figo)

    # --- (3) target-target Spearman correlation, clustered ---
    f_corr = None
    tgt_cols = [m for _, m in targets]
    corr = df[tgt_cols].corr(method="spearman")
    corr.index = [_short_label(m) for m in corr.index]
    corr.columns = [_short_label(m) for m in corr.columns]
    try:
        import seaborn as sns
        cg = sns.clustermap(
            corr.fillna(0.0), cmap="RdBu_r", vmin=-1, vmax=1, center=0,
            figsize=(0.40 * len(tgt_cols) + 4, 0.40 * len(tgt_cols) + 4),
            xticklabels=True, yticklabels=True,
            dendrogram_ratio=0.12, cbar_pos=(0.02, 0.83, 0.03, 0.15),
            cbar_kws={"label": "Spearman ρ"},
            linewidths=0.2, linecolor="white",
        )
        cg.ax_heatmap.tick_params(labelsize=6)
        cg.ax_heatmap.set_title("Target correlation (de-redundification check)", fontsize=10, pad=24)
        f_corr = out / "effects_target_correlation.pdf"
        cg.savefig(f_corr)
        cg.savefig(out / "effects_target_correlation.png", dpi=dpi)
        plt.close(cg.fig)
    except Exception as e:
        print(f"[EFFECTS] WARN target-correlation clustermap skipped: {e}", flush=True)

    print(f"[EFFECTS] wrote {f_fam.name}, {f_ov_pdf.name}(+png)"
          + (f", {f_corr.name}(+png)" if f_corr else "") + f", {tidy.name}", flush=True)
    return {"by_family": f_fam, "overview": f_ov_pdf, "correlation": f_corr, "table": tidy}
