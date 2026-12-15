"""The look shared by every figure of a run: font, colour scales, chromosome names.
"""

from __future__ import annotations

import matplotlib as mpl

MPL_CARLITO_FONT = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Carlito"],
    "font.cursive": ["Carlito"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Carlito",
    "mathtext.it": "Carlito:italic",
    "mathtext.bf": "Carlito:bold",

    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


DEFAULT_COLOR_SCALE = 'YlOrBr'


CHR_COLORS_HEX = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
    '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94'
]


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI"]


# Every figure of a run: no display needed, Carlito everywhere. Set when any plots module is imported.
mpl.use('agg')
mpl.rcParams.update(MPL_CARLITO_FONT)
