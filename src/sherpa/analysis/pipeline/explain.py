"""How the parameters act together on each metric (sherpa importance --explain), one PDF per metric:

    page 1   SHAP: what each parameter adds to the prediction for each simulation. A wide spread at one
             colour means that the effect depends on the other parameters.
    page 2   partial dependence on two parameters at a time, for the three that matter most
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from sherpa.analysis.figures.style import apply_style, param_label
from sherpa.analysis.io.mapreduce import imap
from sherpa.analysis.pipeline.metrics import Metric
from sherpa.analysis.pipeline.sensitivity import fit_forest
from sherpa.parameters import LOG_PARAMS

SHAP_POINTS = 2000          # simulations drawn at most
SHAP_BLOCK = 250            # simulations per task
N_PAIRED = 3                # parameters taken two by two


def explain(df: pd.DataFrame, params: Sequence[str], metrics: Sequence[Metric], cfg, folder: Path) -> None:
    """Fit the forests, compute the SHAP values, draw: each step spread over the cores. The SHAP values
    of a simulation do not depend on the others, so they are computed by blocks."""
    data = [_data(df, params, metric) for metric in metrics]
    run = {"n_workers": cfg.n_workers}
    forests = list(imap(_fit, [(X, y, cfg) for X, y in data], desc="[forests]", unit="forest", **run))
    points = [_sample(X, cfg.seed) for X, _ in data]
    blocks = [(i, block) for i, X in enumerate(points)
              for block in np.array_split(X, int(np.ceil(len(X) / SHAP_BLOCK)))]
    values = [[] for _ in metrics]
    done = list(imap(_shap_values, [(forests[i], block) for i, block in blocks],
                     desc="[shap]", unit="block", **run))
    for (i, _), v in zip(blocks, done):
        values[i].append(v)
    pages = [(metric, list(params), forest, X, sample, np.concatenate(v), folder / f"{metric.name}.pdf")
             for metric, forest, (X, _), sample, v in zip(metrics, forests, data, points, values)]
    list(imap(_draw, pages, desc="[explain]", unit="pdf", **run))


def _data(df, params, metric) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(df[metric.name].to_numpy(dtype=float))
    return df.loc[ok, list(params)].to_numpy(dtype=float), df.loc[ok, metric.name].to_numpy(dtype=float)


def _sample(X: np.ndarray, seed: int) -> np.ndarray:
    n = min(SHAP_POINTS, len(X))
    return X[np.random.default_rng(seed).choice(len(X), size=n, replace=False)]


def _fit(task):
    X, y, cfg = task
    return fit_forest(X, y, cfg, cfg.seed)


def _shap_values(task) -> np.ndarray:
    import shap
    forest, X = task
    return shap.TreeExplainer(forest).shap_values(X)


def _draw(task) -> None:
    metric, params, forest, X, sample, values, path = task
    apply_style()
    title = f"{metric.label} ({'log10 ' if metric.log else ''}{metric.unit})"
    with PdfPages(path) as pdf:
        for fig in (_shap_page(params, sample, values), _pairs_page(params, forest, X)):
            fig.suptitle(title, fontsize=10)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def _shap_page(params, sample, values):
    import shap
    np.random.seed(0)            # shap spreads its points at random: the same figure every time
    with plt.rc_context({"figure.constrained_layout.use": False}):      # the colorbar of shap clashes with it
        shap.summary_plot(values, sample, feature_names=[param_label(p) for p in params],
                          show=False, plot_size=(6.5, 4.0))
        return plt.gcf()


def _pairs_page(params, forest, X):
    from sklearn.inspection import PartialDependenceDisplay
    top = np.argsort(forest.feature_importances_)[::-1][:N_PAIRED]
    pairs = [(int(a), int(b)) for i, a in enumerate(top) for b in top[i + 1:]] or [int(top[0])]
    display = PartialDependenceDisplay.from_estimator(
        forest, X, features=pairs, feature_names=[param_label(p) for p in params], kind="average",
        grid_resolution=20, n_cols=len(pairs))
    for ax, pair in zip(display.axes_.ravel(), pairs):
        a, *b = np.atleast_1d(pair)
        ax.set_xscale("log" if params[a] in LOG_PARAMS else "linear")
        if b:
            ax.set_yscale("log" if params[b[0]] in LOG_PARAMS else "linear")
    display.figure_.set_size_inches(3.3 * len(pairs), 2.9)
    return display.figure_
