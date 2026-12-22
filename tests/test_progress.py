"""The progress of the commands: a bar in a terminal, a few lines in a file."""

import pytest

import sherpa.progress as progress


@pytest.fixture
def terminal(monkeypatch):
    monkeypatch.setattr(progress, "in_terminal", lambda: True)


@pytest.mark.parametrize("step", progress.COLOURS)
def test_a_bar_in_a_terminal(terminal, capsys, step):
    assert list(progress.track(iter("abc"), step, 3, "sim")) == ["a", "b", "c"]
    shown = capsys.readouterr().err
    assert step in shown and "100%" in shown and "3/3 sims" in shown


def test_a_file_gets_lines_only_when_it_is_long(monkeypatch, capsys):
    assert list(progress.track(range(3), "fit", 3, "sim")) == [0, 1, 2]
    assert capsys.readouterr() == ("", "")
    monkeypatch.setattr(progress, "LINE_EVERY", 0)
    list(progress.track(range(2), "fit", 2, "sim"))
    out, err = capsys.readouterr()
    assert "[fit] : 1/2 sims (50 %)" in out and not err


def test_nothing_to_do_shows_nothing(terminal, capsys):
    assert list(progress.track([], "fit", 0, "sim")) == []
    assert capsys.readouterr().err == ""
