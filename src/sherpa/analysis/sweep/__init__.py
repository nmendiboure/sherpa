"""sherpa.analysis.sweep -- the kon/koff1 parameter-sweep analysis.

A thin layer on top of the calibration pipeline's IO/reducers, for the "vary kon and koff1
off a good fit and see what changes" study. Three pieces: data (tidy table), plots (generic
heatmap/curve drawers), recipes (the kon/koff1 figure set).

    from sherpa.analysis.sweep import SweepData, plots as P, recipes as R
    d = SweepData.load("HPC/Lys2-LY__r_on__r_off1")
    R.kon_koff1_report(d, d.batch_dir / "analysis" / "sweep")

or from the shell:

    python -m sherpa.analysis.sweep -b HPC/Lys2-LY__r_on__r_off1
"""
from sherpa.analysis.sweep.data import SweepData
from sherpa.analysis.sweep import plots, recipes

__all__ = ["SweepData", "plots", "recipes"]
