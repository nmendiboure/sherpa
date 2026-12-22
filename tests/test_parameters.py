"""The type and the limits of each parameter: a wrong value is refused, never adjusted."""

import pandas as pd
import pytest

from conftest import PARAMETERS
from sherpa.parameters import code_categories, read_value, read_values


def test_every_value_gets_its_type():
    """YAML reads 1e-3 as a text, and 20.0 is a whole number."""
    given = {"k_on": "1e-3", "k_off1": 1, "l_commit": 20.0, "k_dloop": [1, "2e-1"],
             "rdh54_blocks_elongation": True, "frags_on_move": "drop"}
    read = read_values(given)
    assert read == {**given, "k_on": 0.001, "k_dloop": [1, 0.2]}
    assert isinstance(read["k_off1"], float) and isinstance(read["l_commit"], int)
    assert read_values(PARAMETERS) == PARAMETERS


@pytest.mark.parametrize("name, value, message", [
    ("l_commit", 15.7, "a whole number"),
    ("n_cells", 0, ">= 1"),
    ("k_on", -1, ">= 0"),
    ("tau_cut", 0, "> 0"),
    ("s_mm", 0.9, ">= 1"),
    ("koff1_adj", 7, "> 0 and <= 1"),
    ("k_on", "1,2", "a number"),
    ("k_on", None, "a number"),
    ("k_on", float("nan"), "a number"),
    ("k_on", True, "a number"),
    ("rdh54_blocks_elongation", "ture", "true or false"),
    ("rdh54_blocks_elongation", 1, "true or false"),
    ("dloops_on_move", "Anchor", "one of drop, keep, anchor"),
])
def test_a_wrong_value_is_refused(name, value, message):
    with pytest.raises(ValueError, match=f"{name} must be {message}"):
        read_value(name, value)


def test_the_analyses_read_a_category_as_its_rank():
    table = pd.DataFrame({"dloops_on_move": ["drop", "anchor"], "k_on": [1.0, 2.0]})
    assert code_categories(table)["dloops_on_move"].tolist() == [0, 2]
