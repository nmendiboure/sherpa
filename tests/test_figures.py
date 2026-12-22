"""The figures of a simulation."""

import pytest

from helpers import sherpa, simulations
from sherpa.plots.parallel import Figures

FIGURES = {"list": ["dlc_aggregated", "dloops_sizes_hist", "dloops_period_hist", "ecdf",
                    "fraction_bp_total", "bins_contacts_aggregated", "4c_profiles"]}


def test_aggregate_draws_them(run, make_config, tiny_genome):
    sim, = simulations(run(make_config(plots=FIGURES), "-K"))
    assert not list(sim.glob("plots/*.png"))
    sherpa("aggregate", "-s", sim, "--format", "png", "-k", tiny_genome["kmerus"])
    assert len(list(sim.glob("plots/*.png"))) > 10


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
