"""The `sherpa` command line: one subcommand per class of COMMANDS.

The commands live by theme: simulate.py (kmerize, run, scan, grid, profile), records.py (aggregate, compress,
extract, merge), analyse.py (importance, calibrate, compare, combine); base.py holds what they share.
"""

import argparse

from sherpa import __version__
from sherpa.cli.analyse import Calibrate, Combine, Compare, Importance
from sherpa.cli.base import AbstractCommand, HelpFormatter
from sherpa.cli.records import Aggregate, Compress, Extract, Merge
from sherpa.cli.simulate import Grid, Kmerize, Profile, Run, Scan

DESCRIPTION = """
SHERPA simulates the homology search of a Rad51-ssDNA filament after a double-strand break in
budding yeast, one cell at a time, from the break to the extension of a D-loop. It pools thousands
of cells into D-loop capture (DLC), D-loop extension (DLE) and 4C-like profiles, and calibrates the
model against the measured ones.

Typical order: kmerize once; run one configuration, grid every combination of its lists, or scan
many of them at once; then importance and calibrate on a scan.
`sherpa <command> -h` lists the options of one command. Documentation: README.md and docs/.
"""

# Subcommands in the order `sherpa -h` lists them: build, simulate, collect, analyse.
COMMANDS: dict[str, type[AbstractCommand]] = {
    "kmerize": Kmerize,
    "run": Run,
    "scan": Scan,
    "grid": Grid,
    "profile": Profile,
    "aggregate": Aggregate,
    "compress": Compress,
    "extract": Extract,
    "merge": Merge,
    "importance": Importance,
    "calibrate": Calibrate,
    "compare": Compare,
    "combine": Combine,
}


def build_parser() -> argparse.ArgumentParser:
    """The `sherpa` parser: one subparser per entry of COMMANDS."""
    parser = argparse.ArgumentParser(
        prog="sherpa", description=DESCRIPTION, formatter_class=HelpFormatter,
        suggest_on_error=True,
    )
    parser.add_argument("-v", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(title="commands", dest="command", metavar="<command>", required=True)
    for name, command_class in COMMANDS.items():
        p = sub.add_parser(name, help=command_class.summary, description=command_class.__doc__,
                           formatter_class=HelpFormatter, suggest_on_error=True, allow_abbrev=False)
        command_class.add_arguments(p)
        p.set_defaults(command_class=command_class)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point of the `sherpa` command (argv: sys.argv[1:] when None)."""
    args = build_parser().parse_args(argv)
    args.command_class(args).execute()
