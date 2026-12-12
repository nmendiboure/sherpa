"""What every command shares: the help formatter, the command base class, exit codes.
"""

from __future__ import annotations

import argparse
import os
import textwrap


def _exit_if_failed(failed_uids: list[str]) -> None:
    """End with status 1 on every rank if a simulation failed, so that mpiexec, Slurm and the
    `if [ $? -ne 0 ]` of the bash/ scripts see the job as failed. The orchestrator has already
    finished everything else and logged the failed uids."""
    if failed_uids:
        raise SystemExit(1)


class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Keeps the line breaks of descriptions and help texts (wrapping what is too long) and
    appends an option's default when it tells something (not None, False or empty)."""

    def _split_lines(self, text, width):
        lines = []
        for raw in text.splitlines():
            indent = raw[:len(raw) - len(raw.lstrip())]
            follow = indent + "  " if indent else ""      # an indented item hangs under itself
            lines += textwrap.wrap(raw, width, subsequent_indent=follow) or [""]
        return lines

    def _get_help_string(self, action):
        text = action.help or ""
        d = action.default
        if (action.option_strings and "%(default)" not in text and "(default:" not in text
                and d is not None and d is not False and d != [] and d is not argparse.SUPPRESS):
            text += " (default: %(default)s)"
        return text


class AbstractCommand:
    """One subcommand: `add_arguments` declares its command line, `execute` runs it on the
    parsed namespace. The class docstring is the description `sherpa <command> -h` prints."""

    summary = ""   # one line in `sherpa -h`

    def __init__(self, args: argparse.Namespace):
        self.args = args

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        raise NotImplementedError

    def execute(self):
        raise NotImplementedError


def check_if_exists(path: str) -> None:
    """Check if the file exists"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
