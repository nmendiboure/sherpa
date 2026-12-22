"""What doubling a parameter does to each metric: ×1.3, or +8 points of percentage (20 % to 28 %). The
importances of the forest say which parameters matter; this says which way and by how much, in the unit
of the metric.

It is a linear regression of the metric on every parameter at once, each in log2, so that a slope is
the mean effect of one doubling over the tested range. The design draws each parameter independently
of the others, so no effect is mistaken for another. An effect that changes sign over the range (an
optimum) averages out: main_effects.pdf shows it, and the forest still ranks the parameter.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from sherpa.analysis.pipeline.metrics import Metric
from sherpa.parameters import CATEGORICAL_LEVELS, category_name

COLUMNS = ["metric", "param", "change", "effect", "low", "high", "unit", "in_sd", "linear_r2"]
CI95 = 1.96


def _changes(df: pd.DataFrame, params: Sequence[str]) -> dict[tuple[str, str], np.ndarray]:
    """(parameter, change) -> the column whose slope is the effect of that change: ×2, +1 for a
    parameter that can be 0, or for a category each level against the first one."""
    out = {}
    for p in params:
        x = df[p].to_numpy(dtype=float)
        if p in CATEGORICAL_LEVELS:
            first, *others = np.unique(x)
            for level in others:
                name = f"{category_name(p, first)} → {category_name(p, level)}"
                out[p, name] = (x == level).astype(float)
        elif x.min() > 0:
            out[p, "×2"] = np.log2(x)
        else:
            out[p, "+1"] = x
    return out


def _regression(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(slopes, their standard errors, R^2). The errors (HC3) hold when the noise of y depends on the
    parameters, as it does here."""
    A = np.column_stack([np.ones(len(y)), X - X.mean(axis=0)])
    inverse = np.linalg.pinv(A.T @ A)
    beta = inverse @ A.T @ y
    residual = y - A @ beta
    leverage = np.einsum("ij,jk,ik->i", A, inverse, A)
    weight = (residual / np.clip(1 - leverage, 1e-9, None)) ** 2
    covariance = inverse @ (A.T * weight) @ A @ inverse
    r2 = 1 - residual.var() / y.var() if y.var() > 0 else np.nan
    return beta[1:], np.sqrt(np.diag(covariance))[1:], float(r2)


def doubling_table(df: pd.DataFrame, params: Sequence[str], metrics: Sequence[Metric]) -> pd.DataFrame:
    """One row per metric and change of a parameter: its effect, with the 95 % interval. `df` is on the
    analysis scale: the effect on a metric in log is a factor. in_sd is the effect over the standard
    deviation of the metric in the batch, to compare metrics; linear_r2 is the share of its variance that
    these slopes explain."""
    columns, rows = _changes(df, params), []
    for metric in metrics:
        y = df[metric.name].to_numpy(dtype=float)
        ok = np.isfinite(y)
        X, y = np.column_stack(list(columns.values()))[ok], y[ok]
        if len(y) < 2 * X.shape[1]:
            continue
        slopes, errors, r2 = _regression(X, y)
        read = (lambda v: 10.0 ** v) if metric.log else float
        unit = "factor" if metric.log else "% points" if metric.unit.startswith("%") else metric.unit
        for (param, change), slope, error in zip(columns, slopes, errors):
            rows.append({"metric": metric.name, "param": param, "change": change, "effect": read(slope),
                         "low": read(slope - CI95 * error), "high": read(slope + CI95 * error),
                         "unit": unit, "in_sd": slope / y.std() if y.std() > 0 else 0.0, "linear_r2": r2})
    return pd.DataFrame(rows, columns=COLUMNS)
