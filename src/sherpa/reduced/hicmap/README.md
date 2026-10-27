# hicmap

One resolution of a .mcool, as measured. Same reader as `kmerize` (mitochondrion and
2 micron dropped), so same bins and matrix as the SHERPA npz. No floor, no landing: see qmap.

`python -m sherpa.reduced.hicmap.build -m MCOOL -r 5kb [--balanced] -o CACHES`
-> `hicmap/<mcool>__<res>_<raw|balanced>/`

| column | dtype | shape | |
|---|---|---|---|
| bin_chr | uint8 | (n_bins,) | chr id, cooler order |
| bin_start | int64 | (n_bins,) | watson start |
| contacts | float64 | (n_bins, n_bins) | dense matrix, nan -> 0 |
| chr_size | int64 | (max_chr + 1,) | chromosome sizes of the cooler, by chr id |

Dense: 47 MB at 5 kb (2420 bins), ~1.2 GB at 1 kb.
