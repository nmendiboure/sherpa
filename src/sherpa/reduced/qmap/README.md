# qmap

What the filament sees from each bin, for one construction. The `kmer_sampling` law before
any blocking, with H the hicmap floored by `hic_epsilon` as in `setup_shared_data`:

```
Z[v]    = H[v] @ bin_pairs
q[v, d] = H[v] @ donor_pairs[:, d] / Z[v]      P(kon on donor d | filament in v)
```

`python -m sherpa.reduced.qmap.build -K KMERUS -W WALLS -H HICMAP -y CONSTRUCTION.yaml -o CACHES [--epsilon E]`
-> `qmap/<yaml>__<hicmap>__eps<E>/` (epsilon defaults to the yaml `hic_epsilon`)

| column | dtype | shape | |
|---|---|---|---|
| pair_bin | int32 | (n_pairs,) | bin of each walls pair, -1 if not in the cooler |
| bin_pairs | int64 | (n_bins,) | pairs per bin |
| donor_pairs | int64 | (n_bins, n_donors) | donor pairs per bin, donors in yaml order |
| z | float64 | (n_bins,) | Z[v] |
| q | float64 | (n_bins, n_donors) | q[v, d] |
| landing | float64 | (n_bins,) | jump1: uniform over bins with any contact |

- Crick pairs are binned on `chr_size - pos - k` with the fasta sizes, as SHERPA does.
- Donor pair: same chr, same strand, seed start in [start, end] (`Donor.is_matched`).
- `stats`: `dsb_bin` (jump2 target), `donors`, `n_pairs_dropped`, `chr_size_differ`.

Lys2_LY, 5 kb raw, eps 0.01: 5 MB (almost all `pair_bin`); q = 1.1e-5 at the DSB, 0.31 in the LYS2 bin.
