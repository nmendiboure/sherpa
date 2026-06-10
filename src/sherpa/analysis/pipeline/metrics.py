"""The ~138-metric per-simulation reducer — the new, single home for the metric math
(quantiles, deciles, medians, thresholded homologous/heterologous D-loop rates, ...).

The math itself is the proven, unchanged reducer currently living in reduce/stats.py; this
module re-exports it under the clean name the new pipeline uses, so stages.py imports from
`analysis.metrics` and never from a `reduce/` driver. The physical code moves into this file
when the legacy `sherpa stats` command is retired (cleanup phase) -- until then both paths
share ONE implementation, so there is no second copy to drift. Pure reduce math: no plotting.

  reduce_metrics(sim, param_row, ctx) -> the ~138 scalar metrics for one sim (module-level,
                                         picklable -> usable by io.mapreduce.imap).
  KEY_METRICS_FAMILIES                 -> the curated headline targets, grouped by family.
  detect_metric_columns(...)           -> the metric columns in a summary table.
"""
from sherpa.analysis.reduce.stats import (
    KEY_METRICS_FAMILIES,
    detect_metric_columns,
    process_single_uid,
    _reduce_stats as reduce_metrics,
)

__all__ = ["reduce_metrics", "process_single_uid", "KEY_METRICS_FAMILIES", "detect_metric_columns"]
