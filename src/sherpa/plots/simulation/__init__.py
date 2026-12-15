"""Figures of one simulation (one parameter set), drawn from its aggregated records, one family
per module:

    occupancy.py   DLC curve of a donor, fraction of filament bp in each state, over time
    events.py      ECDF of the first association, D-loop and extension
    ratios.py      one donor against another, DLC or DLE
    contacts.py    4C-like profiles and bin x time contact heatmaps
    dloops.py      histograms of D-loop lifetime, size and bin
"""

import sherpa.plots.style  # noqa: F401  (Agg backend and the shared font)
