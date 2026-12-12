#! /usr/bin/env python
"""
Comprehensive stochastic model to gain insight of homology search process during DSB (DNA Double Strand Break).
The model is based on the assumption that the search process is a random walk on the DNA sequence.
The model is able to simulate the search process of a single-stranded DNA (ssDNA), called Nucleo-Protein Filament (NPF).

`sherpa <command> -h` lists the options of one command.
"""

import argparse
import importlib.metadata

import sherpa.commands as cmd

__version__ = importlib.metadata.version("sherpa")


def build_parser() -> argparse.ArgumentParser:
    """The `sherpa` parser: one subparser per entry of commands.COMMANDS."""
    parser = argparse.ArgumentParser(
        prog="sherpa", description=__doc__, formatter_class=cmd.HelpFormatter,
        suggest_on_error=True,
    )
    parser.add_argument("-v", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(title="commands", dest="command", metavar="<command>", required=True)
    for name, command_class in cmd.COMMANDS.items():
        p = sub.add_parser(name, help=command_class.summary, description=command_class.__doc__,
                           formatter_class=cmd.HelpFormatter, suggest_on_error=True)
        command_class.add_arguments(p)
        p.set_defaults(command_class=command_class)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point of the `sherpa` command (argv: sys.argv[1:] when None)."""
    args = build_parser().parse_args(argv)
    args.command_class(args).execute()


if __name__ == "__main__":
    main()
