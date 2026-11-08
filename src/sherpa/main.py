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

    importance              What the parameters do to the model (no experiment): per-parameter
                            sensitivity of the simulated observables, into <batch>/importance/.

    calibrate               Calibrate a batch against one set of experiments (DLC and/or DLE
                            and/or 4C), into its own <batch>/calib-<NAME>/: fit -> noisefloor
                            -> jointfit -> posterior -> figures. One batch, many calibrations.

    compare                 Compare calibrations of several batches (a calibration chain).

    combine                 Find the theta that reproduce several constructs at once (L, LY,
                            L500, ...): joins their calibrations on the common theta (uid).

    profile                 Profile one simulation of the homology search process.

    reduced                 Run the two-layer reduced model on one construction: same records and
                            figures as a run, from the walls, qmap and hicmap caches.

    run                     Run the main homology search process simulation.

    sweep                   Sweep the reduced model on one construction by the master equation:
                            a plan of parameters from the lists of a yaml, resumable.
"""

import importlib.metadata

from docopt import DocoptExit, docopt

import sherpa.classic.commands as cmd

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
