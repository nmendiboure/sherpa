"""sherpa.analysis.sweep -- focused parameter-sweep analysis.

A thin, parameter-agnostic layer on top of the calibration pipeline's IO/reducers, for the
"vary one or two parameters off a good fit and see what changes" studies (kon/koff1 first).
Three pieces: data (tidy table), plots (generic drawers), recipes (named studies).

    from sherpa.analysis.sweep import SweepData, plots as P, recipes as R
    d = SweepData.load("HPC/Lys2-LY__r_on__r_off1")
    R.kon_koff1_report(d, d.batch_dir / "analysis" / "sweep")

or from the shell:

    python -m sherpa.analysis.sweep -b HPC/Lys2-LY__r_on__r_off1 --recipe kon_koff1
"""
from sherpa.analysis.sweep.data import SweepData
from sherpa.analysis.sweep import plots, recipes

__all__ = ["SweepData", "plots", "recipes"]
