"""SHERPA: stochastic model of the homology search that follows a DNA double-strand break.

    cli/            the `sherpa` command and its subcommands
    parameters.py   the type and the limits of each parameter of the yaml
    design.py       which parameter sets a study simulates, their uids and seeds
    kmerization.py  the kmerus a run searches (k-mer index + Hi-C)
    model/          one cell: genome and donors, filament, fragments and D-loops, kinetics
    run/            a study on disk: preparation of the inputs, the orchestrator of the cells
    records/        what a simulation leaves: aggregation, archives, merging of batches
    plots/          figures of one cell or one simulation
    analysis/       analyses of a whole batch: importance, calibration, comparisons, sweeps
    progress.py     the progress bars of the commands
    smoothing.py    the moving average of the curves
"""

# pyproject.toml reads it here: the version is the one of the code, whatever was last installed.
__version__ = "2.0.0"
