# Parameters

Every key of a configuration file, its unit and its role. Values are those of
[config/run/Lys2_LY.yaml](../config/run/Lys2_LY.yaml). The formulas are in [model.md](model.md).

Every parameter must be in the yaml: a missing or an unknown one is refused, so a typo cannot go
unnoticed. Options such as `drop` are written exactly as below.

## Time

| Key | Value | Unit | Role |
|---|---|---|---|
| `n_hours` | 8 | **hours** | simulated duration |
| `dt` | 2 | **seconds** | time step |
| `capture_every_min` | 2 | **minutes** | interval between two recorded points |

Decimals are allowed. The program then rounds to whole numbers:

1. `capture_every_min` is rounded to a whole number of steps `dt`;
2. `n_hours` is rounded to a whole number of recorded intervals.

| `n_hours` | `dt` | `capture_every_min` | Really recorded every | Really simulated |
|---|---|---|---|---|
| 8 | 2 | 2 | 2 min (60 steps) | 8 h |
| 8 | 2 | 0.5 | 0.5 min (15 steps) | 8 h |
| 8 | 2 | 2.05 | 2.03 min (61 steps) | 7.998 h |
| 1.5 | 2 | 4 | 4 min (120 steps) | 1.467 h |

The values really used are printed at the start of a run (`Time grid`).

## Units

The first letters of a key give its unit.

| Key | Kind | Unit |
|---|---|---|
| `k_...` | rate | min⁻¹ |
| `v_...` | speed | nt/min |
| `tau_...` | time | min |
| `l_...` | length | nt |

A rate of 0.2 min⁻¹ means once every 5 minutes on average.

## Onset

| Key | Value | Unit | Role |
|---|---|---|---|
| `tau_cut` | 22 | min | mean time of the HO cut |
| `v_resec` | 65 | nt/min | resection speed |

## Mobility

| Key | Value | Unit | Role |
|---|---|---|---|
| `k_jump1_max` | 0.16 | min⁻¹ | leaving the DSB bin, maximum rate |
| `tau_open` | 180 | min | time after the cut when leaving reaches half its maximum |
| `k_jump2` | 0.05 | min⁻¹ | return to the DSB bin |
| `frags_on_move` | drop | – | what a jump does to the fragments |
| `dloops_on_move` | keep | – | what a jump does to the D-loops |

| Option | Fragments | D-loops |
|---|---|---|
| `drop` | lost | lost |
| `keep` | kept | kept |
| `anchor` | – | no jump while a D-loop exists |

`frags_on_move: keep` with `dloops_on_move: drop` is refused.

## Pairing

| Key | Value | Unit | Role |
|---|---|---|---|
| `k_on` | 1.2 | min⁻¹ per free site | pairing of an 8-nt site |
| `hic_epsilon` | 0.01 | – | small contact given to the empty Hi-C pixels |
| `kmer_spacing` | 1 | nt | gap kept around an occupied tract |
| `mm_gap_rad51` | 4 | nt | two mismatches closer than this stop the pairing |
| `k_off1` | 0.7 | min⁻¹ for an 8-nt fragment | fragment dissociation |
| `koff1_adj` | 0.7 | per 3 nt | factor on dissociation as the fragment grows |
| `l_commit` | 20 | nt | shortest fragment that can form a D-loop |

## D-loop formation

| Key | Value | Unit | Role |
|---|---|---|---|
| `k_dloop` | 0.2 | min⁻¹ | a fragment becomes a D-loop |
| `rdh54_per_kb` | 5 | per kb | density of Rdh54 roadblocks; 0 = none |
| `rdh54_blocks_elongation` | true | – | Rdh54 also stops the growth of fragments |

## D-loop reversal

| Key | Value | Unit | Role |
|---|---|---|---|
| `k_off2` | 0.165 | min⁻¹ **for a 100-nt D-loop** | reversal of a D-loop without mismatch |
| `l_ref` | 100 | nt | the length at which `k_off2` is given; leave it fixed |
| `l_half` | 25 | nt | extra length that halves reversal |
| `s_mm` | 1.3 | per mismatch | factor on reversal; 1 = no rejection |

## D-loop extension

| Key | Value | Unit | Role |
|---|---|---|---|
| `k_dext` | 0.2 | min⁻¹ | D-loop extension |
| `k_clip` | 0.05 | min⁻¹ | clipping of a 3′ flap before extension; not fitted |
| `l_flap` | 30 | nt | shortest flap that needs clipping |
| `k_stop` | 0.01 | min⁻¹ | end of the search after the first extension; 0 = never |

## Run

| Key | Value | Role |
|---|---|---|
| `n_cells` | 6000 | cells simulated per parameter set |
| `seed_zero` | 1999 | seed of the random numbers |

Same yaml, same seed: same results, on any number of cores.

## Scan

Only in `config/scan/`.

| Key | Value | Role |
|---|---|---|
| `points` | 8192 | number of parameter sets, a power of 2 |
| `block` | 0 | 1 = the next 8192 sets, to extend a finished scan |

## Filament and donors

| Key | Example | Role |
|---|---|---|
| `filament: name` | LY | name used in the output files |
| `filament: sequence` | ATGACT… | sequence of the filament, 5′ to 3′ |
| `filament: dsb_pos` | 5:116167 | chromosome : position of the break |
| `donors: name` | LYS2 | name of the donor |
| `donors: chr, start, end` | 2, 339258, 341327 | its position in the genome |
| `donors: strand` | 1 | its strand |
| `donors: viability` | 37 | measured viability (%), Lee et al. 2016 only |

## Plots

| Key | Value | Unit | Role |
|---|---|---|---|
| `format` | pdf | – | file format: pdf, png or svg |
| `traj: n` | 5 | cells | cells drawn one by one |
| `crosslinkers` | 250, 500, 1000, 2000 | bp | mean distance between crosslinks, one DLC curve each |
| `dlc_smoothing` | 1 | records | moving average on the DLC; 1 = none |
| `step_4c_hour` | 2, 4, 6, 8 | h | times of the 4C profiles, for an 8-h simulation |
| `step_4c_smoothing` | 4 | records | records averaged on each side of these times |
| `bin_size_4c` | 1000 | bp | bin size of the 4C profiles |
| `convolution_4c` | 4 | bins | moving average along the genome |
| `donor_ratios` | LEU2_1/LEU2_2 | – | pairs of donors to compare |
| `position_reference` | LEU2_2 | – | donor the others are compared to |

The figures to draw are named in two lists. `[]` draws none.

| `traj: list` | Figure, one per cell |
|---|---|
| `mobility` | bin of the filament over time |
| `n_bp_total`, `n_bp_ontarget`, `n_bp_offtarget` | paired bp over time |
| `occupancy_states_cell` | state of each nucleotide over time |
| `bins_contacts_cell` | contacts per bin |

| `aggr: list` | Figure, all cells together |
|---|---|
| `dlc_aggregated` | DLC |
| `ecdf` | first pairing, first D-loop, first extension (DLE) |
| `4c_profiles` | 4C profiles |
| `dloops_sizes_hist`, `dloops_period_hist` | D-loop sizes, D-loop lifetimes |
| `dloops_bins_hist`, `dloops_bins_grouped_hist` | where the D-loops form |
| `bins_contacts_aggregated`, `bins_contacts_dloops_aggregated` | contacts per bin: all, D-loops only |
| `fraction_bp_total`, `fraction_bp_donors`, `fraction_bp_offtarget` | fraction of the filament paired |
| `log10_ontarget_offtarget_frac_bp` | on-target against off-target |
| `inter_donors_dlc`, `inter_donors_dle` | ratio between two donors |
| `position_contact`, `position_reference`, `position_windows`, `position_measured` | effect of the donor position, Lee et al. 2016 |
