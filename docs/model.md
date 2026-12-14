# The model (version 1.0)

One cell, one resected 3′ end coated by Rad51 (the **filament**), no sister chromatid. The filament
sits in one Hi-C bin at a time and samples the genome through 8-nt words. A cell is simulated until
its first D-loop extension, or until the end of the horizon (8 h).

Values quoted below are those of [yaml/Lys2_LY.yaml](../yaml/Lys2_LY.yaml). The code is in
[classes/simulation.py](../src/sherpa/classes/simulation.py) (the time loop) and
[classes/filament.py](../src/sherpa/classes/filament.py) (the events).

## Time and rates

Time advances in steps of `dt` (1 s). Every rate `r` is given in min⁻¹ and fires in one step with
probability

    p = 1 − exp(−r · dt)                       dt in minutes

Two events that compete for the same object (koff1 / kdloop, koff2 / kdext) are drawn exclusively:

    p_any = 1 − exp(−(r_a + r_b) · dt),   then A with share r_a / (r_a + r_b), B otherwise

An object undergoes at most one event per step. A warning is printed when `r · dt ≥ 0.1` (the step is
then too coarse for that rate).

## The steps at a glance

| # | Step | Rate / parameter | What happens |
|---|---|---|---|
| 1 | Onset | `t_cut_tau`, `r_resec` | HO cut, then the whole filament is available at once |
| 2 | Mobility | `r_jump1_max`, `tau_open`, `r_jump2` | the filament leaves the DSB bin and comes back (telegraph) |
| 3 | Association | `r_on` | an 8-nt site pairs with a genomic copy, weighted by Hi-C |
| 4 | Elongation | `r_elong`, `mm_gap_rad51` | the fragment grows 3′ at constant speed until a wall |
| 5 | Dissociation | `r_off1`, `koff1_adj`, `koff1_clip_nt` | the fragment leaves; longer ones leave less |
| 6 | D-loop formation | `r_dloop`, `dloop_min_size`, `dloop_mean_spacing` | Rad54 opens the donor 5′ of the fragment |
| 7 | D-loop fate | `r_off2`, `r_dext`, `joint_l_min`, `joint_hill_n`, `reject_stringency_S` | reversal, or extension that ends the cell |

Within a step the order is: mobility, elongation, then association, D-loop formation, dissociation,
reversal, extension.

## 1. Onset

    t_cut   ~ Exp(mean = t_cut_tau)                     HO cut, the only random part
    t_start = t_cut + filament_length / r_resec         resection of the modelled tract

Nothing happens before `t_start`. From `t_start` on, every site of the filament can pair.
With LY: 22 min on average + 2,069 / 65 ≈ 32 min.

## 2. Mobility: the cis/trans telegraph ("jump")

The filament starts in the DSB bin. Two states, two rates:

| From | To | Rate |
|---|---|---|
| DSB bin | any bin of the genome, uniformly (bins without any Hi-C contact excluded) | `k_jump1(t)` |
| elsewhere | DSB bin | `r_jump2` (constant) |

Leaving the DSB bin opens up with time since the cut, as resection lengthens the filament:

    k_jump1(t) = r_jump1_max · x² / (tau_open² + x²)          x = t − t_cut

Half-open at `x = tau_open` (180 min), plateau `r_jump1_max` (0.16 min⁻¹). Return: `r_jump2` (0.05 min⁻¹).

What a jump erases, set by `reset_sc_level`:

| `reset_sc_level` | Fragments | D-loops |
|---|---|---|
| 0 | kept | kept |
| **1** (default) | dropped | kept |
| 2 | dropped | dropped |

## 3. Association (kon)

Each step, the number of new pairings is drawn among the free sites:

    n_kon ~ Binomial(n_free, p_on)         n_free = free 8-mer sites / (k + kmer_spacing)

Each pairing picks one (filament site, genomic copy) pair whose 8-mers match. With the filament in
bin v, a copy in bin b is chosen with weight

    weight(copy in b) = H[v, b]

where `H` is the Hi-C map. All copies of all words count, so a bin is chosen with probability
∝ `H[v, b] × (number of matching copies in b)`. A site already covered is rejected and redrawn.
Zero contacts are floored at `hic_epsilon × s_v · s_b / S` (row sums `s`, total `S`), so a bin is
never unreachable because of sequencing depth alone.

The new **fragment** is 8 nt long. It is **homologous** if it lies on a donor of the configuration,
**heterologous** otherwise.

## 4. Elongation

Every fragment grows from its 3′ end at `r_elong` nt/min (300, i.e. 5 nt per step), deterministically,
until a wall:

| Wall | Permanent? |
|---|---|
| a 2nd mismatch less than `mm_gap_rad51` nt (4) after the previous one | yes |
| end of the filament or of the donor chromosome | yes |
| another fragment or D-loop in the way | no: growth resumes when it leaves |

An isolated mismatch is tolerated and counted.

## 5. Fragment dissociation (koff1)

Longer fragments are more stable. The basal rate is thinned per Rad51 triplet beyond the seed:

    koff1(m) = r_off1 · koff1_adj^min(n, n_clip)

    m      = fragment length − its mismatches       (matched nt)
    n      = ceil((m − k) / 3)                       triplets past the 8-nt seed
    n_clip = ceil((koff1_clip_nt − k) / 3)           stabilisation stops there

With `r_off1` = 0.7, `koff1_adj` = 0.7, `koff1_clip_nt` = 18: from 0.7 min⁻¹ for a bare seed down to
0.7 × 0.7⁴ ≈ 0.17 min⁻¹ past 18 matched nt.

## 6. D-loop formation (kdloop)

A fragment of at least `dloop_min_size` nt (18) can invade, at `r_dloop` (0.2 min⁻¹), in competition
with its dissociation. Rad54 then opens the donor 5′ of the fragment's 3′ end, up to the first of:

| 5′ bound | Origin |
|---|---|
| an Rdh54 at `Exp(mean = dloop_mean_spacing)` nt (200) | drawn at each formation |
| the 3′ end of an existing D-loop | |
| the start of the donor, the start of the filament | |
| a 2nd mismatch closer than `mm_gap_rad51` nt | same rule as elongation |

A D-loop shorter than `dloop_min_size` does not form. Fragments inside the opened tract are absorbed.

## 7. D-loop fate: reversal (koff2) or extension (kdext)

Every D-loop competes between two rates, exclusively:

| Event | Rate | Effect |
|---|---|---|
| reversal | `r_off2` (0.01 min⁻¹), flat | the D-loop disappears, its sites are freed |
| extension attempt | `r_dext` (0.2 min⁻¹) | succeeds with probability `P_ext` |

    P_ext(L, mm) = (1 − J(L)) · S^(−d)

    J(L) = 1 / (1 + (L / joint_l_min)^joint_hill_n)        joint_hill_n > 0
    J(L) = min(1, joint_l_min / L)                          joint_hill_n = 0
    d    = 100 · mm / L                                     mismatches per 100 nt
    S    = reject_stringency_S                              1 = no rejection

`L` is the D-loop length in nt. With `joint_l_min` = 80 and `joint_hill_n` = 4: an attempt succeeds
1 time in 17 at 40 nt, 1 in 2 at 80 nt, 16 in 17 at 160 nt. Each mismatch per 100 nt divides it by
`S` = 1.4.

A failed attempt leaves the D-loop in place. The first successful extension ends the cell: it is the
time recorded as `t_recombination` (code name) and read as the DLE.

## Readouts

| Readout | Definition | Parameter |
|---|---|---|
| DLC(t) | mean over cells of `min(L_c(t), xc) / xc`, `L_c` = bp of D-loop on the donor; a cell that extended counts 0 afterwards | `crosslinkers` (xc, default 500 bp) |
| DLE(t) | fraction of cells whose first extension on the donor happened before t | – |
| 4C | bp of filament engaged with each bin, at fixed times | `step_4c_hour`, `bin_size_4c` |

`crosslinkers` and the 4C settings are in the `plots.aggr` block of the yaml.

## Parameters

Rates in min⁻¹, lengths in nt. A list in the yaml is swept (`sherpa run -m`).

| Name | Value | Sets |
|---|---|---|
| `r_on` | 1.2 | association per free site |
| `r_off1` | 0.7 | basal fragment dissociation |
| `koff1_adj` | 0.7 | koff1 factor per matched triplet |
| `koff1_clip_nt` | 18 | matched length beyond which koff1 stops decreasing |
| `r_elong` | 300 | Rad51 elongation speed, nt/min |
| `mm_gap_rad51` | 4 | a 2nd mismatch closer than this stops pairing |
| `r_dloop` | 0.2 | D-loop formation |
| `dloop_min_size` | 18 | shortest fragment that invades, shortest D-loop |
| `dloop_mean_spacing` | 200 | mean distance to the Rdh54 roadblock |
| `r_off2` | 0.01 | D-loop reversal |
| `r_dext` | 0.2 | D-loop extension attempts |
| `joint_l_min` | 80 | D-loop length extended with probability 1/2 |
| `joint_hill_n` | 4 | steepness of that threshold; 0 = 1/L tail |
| `reject_stringency_S` | 1.4 | extension divided by S per mismatch per 100 nt; 1 = off |
| `r_jump1_max` | 0.16 | departure from the DSB bin, once open |
| `tau_open` | 180 | half-opening time of departure, min |
| `r_jump2` | 0.05 | return to the DSB bin |
| `reset_sc_level` | 1 | what a jump erases (see 2) |
| `t_cut_tau` | 22 | mean HO cut time, min |
| `r_resec` | 65 | resection speed, nt/min (onset delay only) |
| `hic_epsilon` | 0.01 | floor of zero Hi-C contacts |
| `kmer_spacing` | 1 | margin (nt) kept free around occupied tracts |
| `n_hours`, `dt`, `capture_every_min` | 8, 1 s, 2 | horizon, time step, recording interval |
| `n_cells`, `seed_zero` | 5000, 1999 | cells per parameter set, base seed |

Each parameter set gets a **uid**, a hash of its parameters (`n_cells`, seeds and recording settings
excluded). Cell `c` of set `uid` is seeded from (`seed_zero`, uid, c): a run is reproducible.

## Scope

| Modelled | Not modelled |
|---|---|
| Hi-C-weighted search with a cis/trans telegraph | second end, sister chromatid, crossovers |
| exact 8-mer pairing, per-triplet stabilisation | Rad52 mediation, filament assembly, progressive resection |
| several fragments and D-loops per filament | Srs2, Mph1, Sgs1 as actors (folded into the rates) |
| Rad54 opening bounded by Rdh54 | DNA synthesis after extension |
| length- and mismatch-dependent extension | 3D trajectories (one population Hi-C map) |
