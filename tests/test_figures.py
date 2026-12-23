"""The figures of a simulation."""

import pytest
from helpers import sherpa, simulations
from matplotlib import font_manager

from sherpa.plots.parallel import Figures
from sherpa.plots.style import figure_font

FIGURES = {"list": ["dlc_aggregated", "dloops_sizes_hist", "dloops_period_hist", "ecdf",
                    "fraction_bp_total", "bins_contacts_aggregated", "4c_profiles"]}


def test_aggregate_draws_them(run, make_config, tiny_genome):
    sim, = simulations(run(make_config(plots=FIGURES), "-K"))
    assert not list(sim.glob("plots/*.png"))
    sherpa("aggregate", "-s", sim, "--format", "png", "-k", tiny_genome["kmerus"])
    assert len(list(sim.glob("plots/*.png"))) > 10


def test_aggregate_draws_in_the_format_of_the_yaml(run, make_config):
    sim, = simulations(run(make_config(plots={"list": ["ecdf"]}, plot_format="svg"), "-K"))
    sherpa("aggregate", "-s", sim)
    assert {path.suffix for path in sim.glob("plots/*")} == {".svg"}


def test_drawn_together_or_one_by_one(monkeypatch, run, make_config):
    """A run draws its figures on every core, -w 1 one after the other: the same files."""
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")                    # the date written in a PDF
    config = make_config(plots=FIGURES, plot_format="pdf")
    drawn = []
    for workers in (1, 3):
        sim, = simulations(run(config, "-A", "-w", workers, out=f"w{workers}"))
        drawn.append({path.name: path.read_bytes() for path in sim.glob("plots/*.pdf")})
    assert len(drawn[0]) > 10 and drawn[0] == drawn[1]


@pytest.mark.parametrize("workers", [1, 2])
def test_an_error_in_a_figure_is_not_lost(workers):
    def plot(fail):
        if fail:
            raise ValueError("test figure")
    figures = Figures()
    for fail in (False, True, False):
        figures.add(plot, fail=fail)
    with pytest.raises(ValueError, match="test figure"):
        figures.draw(workers)


def test_without_arial_the_shipped_font_is_used(monkeypatch):
    """A cluster: neither Arial nor Liberation Sans, and all four styles are found."""
    monkeypatch.setattr(font_manager, "fontManager", font_manager.FontManager.__new__(font_manager.FontManager))
    font_manager.fontManager.__dict__.update(ttflist=[], afmlist=[], _version="", default_size=None)
    monkeypatch.setattr(font_manager, "get_font_names", lambda: [])
    assert figure_font() == "Liberation Sans"
    assert {(font.weight, font.style) for font in font_manager.fontManager.ttflist} == {
        (400, "normal"), (400, "italic"), (700, "normal"), (700, "italic")}
