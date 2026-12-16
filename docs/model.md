# The model (version 1.2)

SHERPA follows one cell after a double-strand break. The cell has one resected 3′ end coated by
Rad51, the **filament**, and no sister chromatid. The filament sits in one Hi-C bin at a time and
probes the genome with 8-nt words until one of them lands on a donor and turns into a D-loop that
extends.

Values below are those of [config/run/Lys2_LY.yaml](../config/run/Lys2_LY.yaml). The time loop is in
[model/simulation.py](../src/sherpa/model/simulation.py), the events in
[model/filament.py](../src/sherpa/model/filament.py), the rate formulas in
[model/rates.py](../src/sherpa/model/rates.py).

## Time and rates

Time moves in steps of `dt` = 2 s, for 8 h. A rate `k` (min⁻¹) fires during one step with
probability

    p = 1 − exp(−k · dt)

Two events that compete for the same object are drawn together: one coin decides whether anything
happens, then each wins in proportion to its rate. An object undergoes at most one event per step.
A warning is printed when `k · dt` exceeds 0.1, because the step is then too coarse for that rate.

## The life of a cell at a glance

| # | Step | Parameters | In one sentence |
|---|---|---|---|
| 1 | Onset | `tau_cut`, `v_resec` | HO cuts at a random time, then resection exposes the filament from its 3′ end |
| 2 | Mobility | `k_jump1_max`, `tau_open`, `k_jump2` | the filament leaves the DSB bin more and more often as resection proceeds, and comes back |
| 3 | Association | `k_on`, `hic_epsilon` | a free 8-nt site pairs with a copy of its word, chosen by Hi-C contact |
| 4 | Growth | `mm_gap_rad51`, `rdh54_blocks_elongation` | the new fragment grows 3′ at once, up to its first wall |
| 5 | Fragment fate | `k_off1`, `koff1_adj`, `l_commit`, `k_dloop` | it falls off, or, once long enough, invades |
| 6 | D-loop | `rdh54_per_kb` | Rad54 opens the donor 5′ of the fragment, up to the first roadblock |
| 7 | D-loop fate | `k_off2`, `l_ref`, `l_half`, `k_dext`, `s_mm`, `k_clip`, `l_flap` | it reverses, or it extends; long ones and clean ones extend more often |
| 8 | End | `k_stop` | some time after the first extension, the search stops |

Within a step the order is: resection front, move, growth, then association, invasion,
dissociation, reversal, clipping, extension.

## 1. Onset

    t_cut  ~ Exp(mean = tau_cut)                       the only random part of the onset
    front  = L − v_resec · (t − t_cut)                 sites 3′ of the front are single-stranded

The filament exists from the cut on, but only its 3′ part: the resection front uncovers the rest at
`v_resec` nt/min. With LY (2,069 nt), the whole filament is exposed about 32 min after the cut.
Waiting for the whole tract instead would penalise long filaments, which the cell does not do.

## 2. Mobility: the cis/trans telegraph

The filament starts in the DSB bin. It switches between two states:

| From | To | Rate |
|---|---|---|
| the DSB bin | any bin of the genome, uniformly (bins without Hi-C contacts excluded) | `k_jump1(t)` |
| any other bin | the DSB bin | `k_jump2` (0.05 min⁻¹) |

Leaving opens up with time since the cut, because a long resected tract licenses the genome-wide
search (Dumont et al. 2024):

    k_jump1(t) = k_jump1_max · x² / (tau_open² + x²)          x = t − t_cut

Half-open at `tau_open` (180 min), plateau `k_jump1_max` (0.16 min⁻¹).

### Moves of the filament

What a jump does to what the filament holds:

| Key | `drop` | `keep` | `anchor` |
|---|---|---|---|
| `frags_on_move` | the fragments dissociate | they stay paired on their donor | – |
| `dloops_on_move` | the D-loops dissociate | they stay on their donor while the filament moves on | no jump while a D-loop exists |

`config/run/Lys2_LY.yaml` uses `drop` and `keep`. Dropping the D-loops while keeping the less stable
fragments is refused.

## 3. Association (kon)

Each step, the number of new pairings is drawn among the free sites:

    n_kon ~ Binomial(n_free, p_on)         n_free = free sites, one per (k + kmer_spacing) nt

Each pairing picks one (filament site, genomic copy) whose 8-mers match. With the filament in bin
v, a copy in bin b is chosen with weight `H[v, b]`, the Hi-C contact between the two bins. A word
with many copies in a bin does not win more often: the bin is more likely, but the pick is then
shared among its copies, so only contact counts.

A contact recorded as zero gets a small floor, `hic_epsilon` × the contact expected from the two
bins' coverage. A bin is then never unreachable because of sequencing depth alone.

A pairing is **on-target** when the copy lies on a donor of the configuration, **off-target**
otherwise.

## 4. Fragment growth

A new fragment of 8 nt grows from its 3′ end at once, the step after it forms, up to its first
wall. The wall is fixed when the seed pairs:

| Wall | Permanent? |
|---|---|
| a second mismatch less than `mm_gap_rad51` nt (4) after the previous one | yes |
| the end of the filament or of the donor chromosome | yes |
| an Rdh54 of the cell's map (if `rdh54_blocks_elongation`) | yes |
| another fragment or D-loop in the way | no: growth resumes when it leaves |

An isolated mismatch is tolerated and counted.

## 5. Fragment fate: dissociation (koff1) or invasion (kdloop)

A longer fragment holds better. Its dissociation rate drops by `koff1_adj` per Rad51 triplet beyond
the seed, until it reaches `l_commit` matched nt:

    koff1(n) = k_off1 · koff1_adj^min(n, n_commit)       n = Rad51 triplets past the 8-nt seed

From `l_commit` (20 nt) on, the fragment can also invade at `k_dloop` (0.2 min⁻¹), in competition
with its dissociation. Example: a bare seed leaves at 0.7 min⁻¹, a fragment of 20 matched nt at
0.7 × 0.7⁴ ≈ 0.17 min⁻¹.

## 6. D-loop formation

Rad54 opens the donor from the fragment's 3′ end toward 5′, up to the first of:

| 5′ bound | Comes from |
|---|---|
| an Rdh54 | a Poisson map of `rdh54_per_kb` per kb (5, one every 200 nt on average), drawn once per cell |
| the 3′ end of another D-loop | |
| the start of the donor, the resection front, the start of the filament | |
| a second mismatch closer than `mm_gap_rad51` nt | the same rule as growth |

Fragments inside the opened tract are absorbed. A D-loop with fewer than `l_commit` matched nt does
not form. `rdh54_per_kb: 0` is an *rdh54Δ* cell.

## 7. D-loop fate: reversal (koff2) or extension (kdext)

Every D-loop either reverses or extends, each at its own rate. Extension is flat, `k_dext`; reversal
is `k_off2` for a clean D-loop of `l_ref` nt, and slows down with length:

    koff2(L, m) = k_off2 · 2^(−(L − l_ref) / l_half) · s_mm^m       L matched nt, m mismatches
    P(extension) = k_dext / (k_dext + koff2)

With `k_off2` = `k_dext` = 0.2, a clean D-loop of `l_ref` nt (93) extends one time in two, and the
odds double every `l_half` nt (25): 1 in 3 at 68 nt, 2 in 3 at 118 nt. Each mismatch multiplies koff2 by `s_mm` = 1.3 (S in the figures), which costs
as much as `l_half · log2(s_mm)` ≈ 9 nt of homology.

To model a reversal mutant, change `k_off2` alone: it scales the reversal of every D-loop and leaves
extension as it is. `k_off2: 0.1` halves reversal, so one D-loop in two now extends at 68 nt. `l_ref`
is only the length `k_off2` refers to; moving it has the same effect, so vary one or the other.

**Terminal and internal joints.** Pol δ extends from the 3′ end of the filament, so that end must be
paired. When the filament runs on for `l_flap` nt (30) or more past a joint, without homology,
Rad1-Rad10 must first clip that flap at `k_clip`, while koff2 still competes. LYS2 joints are
terminal; nearly every off-target joint is internal. `k_clip: 0` is a *rad1Δ* cell.

The extended joint leaves the filament; the rest of the filament goes on searching.

## 8. End of the search

After the first extension, Srs2 strips the filament: the search stops after a random delay of rate
`k_stop` (0.01 min⁻¹). Until then, further extensions are recorded. `k_stop: 0` never stops it, as
in some *srs2* mutants.

## Readouts

| Readout | Definition | Settings (`plots.aggr` of the yaml) |
|---|---|---|
| DLC(t) | a cell with L bp of D-loop on the donor is captured with probability `1 − exp(−L / xc)`, as if psoralen crosslinks fell every xc bp on average; DLC is the mean over cells | `crosslinkers`: 250, 500, 1,000, 2,000 bp |
| DLE(t) | the fraction of cells whose first extension on the donor happened before t | – |
| 4C | bp of filament in contact with each bin, at fixed times | `step_4c_hour`, `bin_size_4c` |

## Parameters

Rates in min⁻¹, lengths in nt. A list in the yaml is swept (`sherpa scan` or `sherpa grid`, see
[usage.md](usage.md)).

| Name | Value | Sets |
|---|---|---|
| `k_on` | 1.2 | association, per free site |
| `k_off1` | 0.7 | dissociation of a bare seed |
| `koff1_adj` | 0.7 | koff1 factor per matched Rad51 triplet |
| `l_commit` | 20 | where koff1 stops decreasing, and the shortest tract that invades |
| `mm_gap_rad51` | 4 | a second mismatch closer than this ends pairing |
| `k_dloop` | 0.2 | invasion |
| `rdh54_per_kb` | 5 | Rdh54 density; 0 = *rdh54Δ* |
| `rdh54_blocks_elongation` | true | an Rdh54 also stops fragment growth |
| `k_dext` | 0.2 | D-loop extension |
| `k_off2` | 0.2 | D-loop reversal, for a clean D-loop of `l_ref` nt |
| `l_ref` | 93 | the D-loop length `k_off2` refers to |
| `l_half` | 25 | koff2 halves every `l_half` nt |
| `s_mm` | 1.3 | koff2 factor per mismatch; 1 = no rejection |
| `k_clip` | 0.05 | clipping of the 3′ flap of internal joints; 0 = *rad1Δ* (placeholder, not fitted) |
| `l_flap` | 30 | shortest flap that needs a clip (fixed) |
| `k_stop` | 0.01 | end of the search after the first extension; 0 = never |
| `k_jump1_max` | 0.16 | departure from the DSB bin, once open |
| `tau_open` | 180 | half-opening time of departure, min |
| `k_jump2` | 0.05 | return to the DSB bin |
| `frags_on_move`, `dloops_on_move` | drop, keep | what a jump does (see [Moves of the filament](#moves-of-the-filament)) |
| `tau_cut` | 22 | mean HO cut time, min |
| `v_resec` | 65 | resection speed, nt/min |
| `hic_epsilon` | 0.01 | floor of zero Hi-C contacts |
| `kmer_spacing` | 1 | free margin (nt) kept around occupied tracts |
| `n_hours`, `dt`, `capture_every_min` | 8, 2 s, 2 | horizon, time step, recording interval |
| `n_cells`, `seed_zero` | 6,000, 1999 | cells per parameter set, base seed |

Each parameter set gets a **uid**, a hash of its model parameters (`n_cells`, seeds and recording
settings excluded). Cell c of set uid is seeded from (`seed_zero`, uid, c) only, so a run gives the
same records whatever the number of workers.

### Naming

| Form | Kind | Unit | Examples |
|---|---|---|---|
| `k_X` | rate of an event | min⁻¹ | `k_on`, `k_dext` |
| `v_X` | speed | nt/min | `v_resec` |
| `tau_X` | time constant | min | `tau_cut`, `tau_open` |
| `l_X` | length | nt | `l_commit`, `l_flap` |
| `X_on_Y` | named options | – | `frags_on_move` |
| `kX` | an event, or a rate derived per object (code) | min⁻¹ | `koff1`, `kdext`, counter `n_kdext` |
| `p_X` | per-step probability (code) | – | `p_on`, `p_stop` |

Figure symbols are in `PARAM_LABELS` ([analysis/figures/style.py](../src/sherpa/analysis/figures/style.py)).
The last modelled step is the **D-loop extension**, never "recombination": `t_1st_dext` per cell
(its ECDF is the DLE), `t_dext` per D-loop.

## Scope

| Modelled | Not modelled |
|---|---|
| Hi-C-weighted search with a cis/trans telegraph | second end, sister chromatid, SDSA, crossovers |
| exact 8-mer pairing, per-triplet stabilisation | Rad52 mediation, Rad51 loading, filament mechanics |
| several fragments and D-loops per filament | Srs2, Mph1, Sgs1 as actors (folded into koff1, koff2, `k_stop`) |
| Rad54 opening bounded by Rdh54 | mismatch repair beyond the gap rule and `S` |
| length- and mismatch-dependent reversal | DNA synthesis, 3D trajectories (one population Hi-C map) |
| terminal and internal joints | seeds with a mismatch |

Known limit: the LY / L / L500 ranking is reproduced, but the simulated DLC of L500 stays high at
8 h.

What changed since version 1.0: [changes_1.2.0.md](changes_1.2.0.md). The literature behind each
step: [references.md](references.md).
