"""What every command shares: its base class, the format of its help, two small checks."""

from __future__ import annotations

import argparse
import os
import textwrap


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


def workers(text: str) -> int:
    """The value of --workers."""
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"expected a number of processes, 1 or more (got {text!r})")
    return int(text)


def require(path: str) -> None:
    """Refuse a file or folder that does not exist."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")


def exit_if_failed(failed_uids: list[str]) -> None:
    """End with status 1 if a simulation failed, so that Slurm and the bash/ scripts see it. The
    orchestrator has finished everything else and logged the failed uids."""
    if failed_uids:
        raise SystemExit(1)
