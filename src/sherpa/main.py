#! /usr/bin/env python
# Based on Rémy Greinhofer (rgreinho) tutorial on subcommands in docopt
# https://github.com/rgreinho/docopt-subcommands-example


"""
Comprehensive stochastic model to gain insight of homology search process during DSB (DNA Double Strand Break).
The model is based on the assumption that the search process is a random walk on the DNA sequence.
The model is able to simulate the search process of a single-stranded DNA (ssDNA), called Nucleo-Protein Filament (NPF).


usage:
    sherpa [-hv] <command> [<args>...]

options:
    -h, --help                  shows the help
    -v, --version               shows the version

The subcommands are:
    aggregate               Aggregate every individual trajectory of a simulation, merge statistics files
                            and plot aggregated trajectory with different convolution.

    compress                Compress the outputs (records and plots)
                            of the simulation into tar.gz file so that it can be easily shared or archived

    kmerize                 Generate k-mers index using shhicstuff (pipeline output profile),
                            genome of reference and sequence of NPF of interest.
                            This step is crucial for memoization (cache) to speed up the
                            search process main step.

    merge                   Merge several batches/shards of simulations into a single
                            analysis-ready directory: concatenated completed_datasets
                            plus a manifest of absolute simulation paths + provenance.

    extract                 Extract <uid>.tar.gz archives in place (-> <uid>/ dirs) so the
                            loader can read them from disk; removes the tars unless --keep-tar.

    stats                   Build the per-simulation sensitivity table (parameters x ~138
                            metrics) from a merged/extracted batch (streaming, low-RAM).

    calibrate               Score every simulation against the experimental WT DLC + DLE
                            curves (streaming) -> per-donor calibration score tables.

    ecdf                    Quantitative ECDF analysis (cumulative recombination/dloop
                            dynamics): univariate + bivariate figures (streaming).

    infer                   Simulation-based inference on the calibration scores: Pareto
                            front, ABC posterior + identifiability, active-learning next batch.

    sensitivity             Parameter sensitivity, two modes: --metrics (phase A,
                            per-observable: main-effect curves + Spearman/RF/CV-R² heatmap)
                            or --fit (phase B, SA of the DLC+DLE calibration fit).

    profile                 Profile one simulation of the homology search process.

    run                     Run the main homology search process simulation.
"""

import importlib.metadata

from docopt import DocoptExit, docopt

import sherpa.commands as cmd

__version__ = importlib.metadata.version("sherpa")

def main():
    """
    Main entry point for the sherpa command.
    """

    args = docopt(__doc__, version=__version__, options_first=True)
    # Retrieve the command to execute.
    command_name = args.pop("<command>").capitalize()

    # Retrieve the command arguments.
    command_args = args.pop("<args>")
    if command_args is None:
        command_args = {}
    # After 'popping' '<command>' and '<args>', what is left in the
    # args dictionary are the global arguments.

    # Retrieve the class from the 'commands' module.
    try:
        command_class = getattr(cmd, command_name)
    except AttributeError:
        print("Unknown command.")
        raise DocoptExit() from None
    # Create an instance of the command.
    command = command_class(command_args, args)
    # Execute the command.
    command.execute()


if __name__ == "__main__":
    main()
