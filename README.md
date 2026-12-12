![strip](img/logos/strip.png)

# SHERPA — Stochastic Homology Exploration and Recognition Pathway Analysis

SHERPA simulates the homology search of one Rad51–ssDNA filament in one budding-yeast cell, from the
double-strand break (DSB) to D-loop extension. Its inputs are the genome sequence and a Hi-C contact
map. It works at nucleotide resolution: 8-nt seed pairing, elongation, strand invasion, reversal and
extension. Thousands of single-cell trajectories are pooled into synthetic DLC, DLE and 4C-like
(ssHi-C) profiles, which are scored against the measured ones.

Reference system: a DSB at *ura3Δ* (chr V) exposes 2,069 nt homologous to the *LYS2* donor on chr II.

- Branch `feature` is the main line. `reduced` is an experimental two-layer remake (cached molecular
  kernels + nuclear master equation), not described here.
- Other READMEs: [test_data/README.md](test_data/README.md) (input files and naming),
  [bash/README.md](bash/README.md) (parallel runs and clusters).

## Contents

| Path | What it holds |
|---|---|
| `src/sherpa/cli/` | the `sherpa` command: `simulate.py` (kmerize, run, profile), `records.py` (aggregate, compress, extract, merge), `analyse.py` (importance, calibrate, compare, combine) |
| `src/sherpa/design.py` | which parameter sets a study runs (sequential, factorial, QMC), their uids and seeds |
| `src/sherpa/model/` | one cell: `genome.py` (genome, donors), `filament.py` (state and events), `sites.py` (free k-mer sites), `pairs.py` (site × locus table), `rates.py` (per-step probabilities), `homology.py` (how far a joint pairs), `joints.py` (fragments, D-loops), `kinetics.py`, `simulation.py`, `tracker.py` |
| `src/sherpa/run/` | a study: `prepare.py` (inputs of a run), `executor.py` (worker processes), `orchestrator.py` (the queue of cells) |
| `src/sherpa/records/` | what a simulation leaves: `aggregate.py`, `position.py`, `archive.py` (compress, extract), `merge.py` |
| `src/sherpa/plots/` | figures of one cell (`cell.py`), Hi-C map (`hic.py`), shared look (`style.py`); figures of one simulation in `simulation/`: `occupancy.py` (DLC, fraction bp), `events.py` (ECDF), `ratios.py` (donor vs donor), `contacts.py` (4C, contact heatmaps), `dloops.py` (D-loop histograms) |
| `src/sherpa/analysis/` | analyses of a batch: importance, calibration, compare, combine, sweep figures |
| `src/sherpa/kmerization.py` | the kmerus: k-mer index of a genome joined to its Hi-C map |
| `yaml/` | run configurations (see [Configurations](#configurations)) |
| `test_data/` | genomes, Hi-C, experimental DLC / DLE / 4C used for calibration |
| `tests/` | pytest suite: design of experiments, UIDs, kmerus, command line, end-to-end runs |
| `bash/` | local run script and Slurm scripts (in2p3, IFB, PSMN) |
| `scratch/` | one-off scripts and standalone plots, not part of the package |

## Installation

```bash
git clone https://github.com/nmendiboure/sherpa.git
```

```bash
cd sherpa && mamba env create -f environment.yml
```

```bash
mamba activate sherpa_env && pip install -e .
```

Python 3.14, NumPy 2.5, no MPI. `pip install -e .` installs the `sherpa` command. Extras:
`.[test]` for pytest, `.[profile]` for snakeviz and tuna, `.[hic]` for hicstuff (`bash/hicstuff_rebin_sparse`).

The tests run in a few seconds on a synthetic genome built on the fly (no `test_data/` needed):

```bash
python -m pytest
```

`tests/test_run.py` compares a seeded run with the fingerprint in `tests/golden/tiny_run.json`, so it
fails on any change of the simulated numbers. After a deliberate change of the model, regenerate it
with `SHERPA_UPDATE_GOLDEN=1 python -m pytest tests/test_run.py` and commit the new file.

## Quick start

Unpack the genomes and the Hi-C outside the repository (details in
[test_data/README.md](test_data/README.md)):

```bash
7z x test_data/S288c_genomes.7z -o$HOME/sherpa-data && 7z x test_data/AD265_AD266_mcool.7z -o$HOME/sherpa-data/hic
```

Build the k-mer index once, then run the reference configuration on every physical core:

```bash
sherpa kmerize -b 5kb -k 8 -g ~/sherpa-data/S288c_genomes/S288c-Lys2.fa -m ~/sherpa-data/hic/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool -o ~/sherpa-data/kmerus/
```

```bash
sherpa run -f ~/sherpa-data/S288c_genomes/S288c-Lys2.fa -k ~/sherpa-data/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw -y yaml/Lys2_LY.yaml -o ~/sherpa-data/outputs/ -N test -A
```

This runs the 6,000 cells of the reference configuration and aggregates them. For a quick try, lower
`n_cells` in a copy of the yaml.

## Pipeline

```
genome .fa + Hi-C .mcool ──kmerize──> kmerus/        (once per genome x resolution)
yaml + kmerus ─────────────run──────> OUT/NAME/<uid>/ (one uid per parameter set)
                           aggregate  <uid>/records/aggregated/ + plots (or run -A)
on a cluster: run -C (tar) → extract → merge ──> one analysis-ready batch
batch ──importance──> <batch>/importance/   what the parameters do (no data)
batch ──calibrate───> <batch>/calib-NAME/   chi2 to DLC / DLE / 4C, posteriors
calib-*/ ──compare──> a calibration chain (X1 → X2 → ...)
calib-*/ ──combine──> parameter sets that fit several constructs at once
```

## Commands

`sherpa <command> -h` prints every option. An option that takes several paths takes them at once
or repeated (`-c A B` or `-c A -c B`). The usual forms:

| Command | Typical call | Does |
|---|---|---|
| `kmerize` | `sherpa kmerize -b 5kb -k 8 -g G.fa -m H.mcool -o kmerus/ [--balanced] [--plot-hic] [-F]` | k-mer index of the genome on the Hi-C bins, see [Kmerus](#kmerus) |
| `run` | `sherpa run -f G.fa -k KMERUS -y CONF.yaml -o OUT -N NAME -A [-w N]` | simulates every parameter set of the yaml |
| `profile` | `sherpa profile -f G.fa -k KMERUS -y CONF.yaml -o OUT` | one run under the profiler |
| `aggregate` | `sherpa aggregate -s OUT/NAME/<uid> -k KMERUS` | pools the cells of one uid: DLC, DLE, 4C, D-loop sizes, plots. `-k` only feeds the `position` plot |
| `compress` | `sherpa compress -s OUT/NAME/<uid> -r` | `<uid>.tar` (plain tar: the `.npz` are already compressed), same as `run -C` |
| `extract` | `sherpa extract -b OUT/STUDY [--keep-tar] [--workers 16]` | unpacks every `<uid>.tar` (or older `.tar.gz`) to `<uid>/`, then deletes the archive unless `--keep-tar` |
| `merge` | `sherpa merge -o OUT/STUDY_merged -b OUT/STUDY` | one batch from many shards or parts: `completed_datasets.tsv` + `manifest.tsv`. Simulations are not moved |
| `importance` | `sherpa importance -b BATCH -t 16 [--explain]` | one random forest per observable, permutation importance, Spearman signs, into `BATCH/importance/` |
| `calibrate` | `sherpa calibrate -b BATCH -n NAME --dlc DLC.tsv --dle DLE.tsv --4c2h 4C_2h.tsv --4c4h 4C_4h.tsv -t 16` | fit → noisefloor → jointfit → posterior → figures, into `BATCH/calib-NAME/` |
| `compare` | `sherpa compare -o OUT/cmp -c X1/calib-A -c X2/calib-A -c X3/calib-A` | calibrations of a chain of batches, in chain order (the first is the prior design) |
| `combine` | `sherpa combine -o OUT -n L_LY_L500 -c L/calib-A -c LY/calib-A -c L500/calib-A` | parameter sets accepted by several constructs, matched by uid |

There is no `analyze` command. The analysis is `importance` (model only) and `calibrate` (model vs data),
then `compare` and `combine` on calibrations. `importance` and `calibrate` run serially with `-t 1`, for a debugger.

### `run` options that matter

| Option | Meaning |
|---|---|
| `-m sequential` (default) | one parameter set per position of the yaml lists, all lists the same length |
| `-m factorial` | every combination of the lists. Split it over jobs with `--part-id P --n-parts M` |
| `-m qmc -B 1000` | scrambled Sobol design snapped on the yaml grids, `-B` sets per job. Shards: `--shard-id k --n-shards K [--stride S]`, continuation: `-c CURSOR` |
| `-w N` | worker processes, one per physical core by default (`--hyperthreads`: one per logical CPU). The cells of every parameter set form one queue, whatever the design. `-w 1` runs everything in the main process, for a debugger. `-P` and `mpiexec` are gone |
| `-A`, `-C`, `-K` | aggregate at the end / one `.tar` per uid / keep per-cell files after aggregation (without `-A` they are always kept) |
| `-T TMPDIR` | write on the node's local disk, archive and move at the end (implies `-C`) |
| `-E params.tsv` | skip the parameter sets already in that table (same `seed_zero`); join the batches with `merge` |

A parameter set is identified by its **uid**, a hash of the model parameters (`n_cells`, `seed_zero`
and `force_seed` excluded). Two batches drawn from the same `parameters` block share uids.

### Calibration data

`--dlc` / `--dle`: TSV `time_hour time_frac mean sd n`, wild type, mean and SD over `n` replicates.
`--4c2h` / `--4c4h`: TSV `chr chr_bins genome_bins frequency`, donorless ssHi-C 4C-like profiles. The files
are in `test_data/dlc`, `test_data/dle`, `test_data/4c`. A curve with `n = 1` has `sd = 0` and no usable
error bar: wait for replicates rather than borrowing an SD from another curve.

## The model

One resected end, haploid cell, no sister chromatid. Time step `dt = 2 s`, horizon `n_hours = 8`. A
rate `k` (min⁻¹) fires in one step with probability `1 − exp(−k·dt)`. Each object undergoes at most one
stochastic event per step, and fragment and D-loop fates are drawn by binomial thinning.

**1. Onset.** HO cut at `t_cut ~ Exp(tau_cut)`. From then on, a resection front exposes the tract from
its 3′ end at `v_resec` nt/min. A k-mer site can pair once it is on ssDNA. No D-loop reaches 5′ of the
front.

**2. Mobility (cis/trans telegraph).** The filament sits either in the DSB bin or in another Hi-C bin.
It leaves the DSB bin for a bin drawn uniformly, at

    k_jump1(t) = k_jump1_max · t² / (tau_open² + t²)      t = time since the cut

and returns to the DSB bin at the constant `k_jump2`.

Moves of the filament. What a jump does to what the filament holds is not known experimentally, so it
is a choice of the configuration, one key per kind of object:

| key | `drop` | `keep` | `anchor` |
|---|---|---|---|
| `frags_on_move` | the fragments dissociate (a koff1 paid on each jump) | they stay paired on their donor | – |
| `dloops_on_move` | the D-loops dissociate (counted as koff2) | they stay on their donor and go on (koff2, kclip, kdext) while the filament searches elsewhere | no jump while a D-loop exists |

Default: `frags_on_move: drop`, `dloops_on_move: anchor`. `keep` for D-loops is the multi-invasion
picture: one end engaged on a donor while another part of it pairs elsewhere (Piazza 2017). Dropping
the D-loops while keeping the fragments, which are less stable, is refused. That leaves five
hypotheses; the old `reset_sc_level` 0 / 1 / 2 are keep+keep, drop+keep and drop+drop (fragments +
D-loops). `anchor` and `keep` mostly differ in where the filament is (4C, Hi-C of the broken end),
`keep` and `drop` in how long D-loops live (DLC).

**3. Association.** Every free k-mer site (k = 8, exact match) attempts pairing at `k_on`. Overlapping
sites and a margin of `kmer_spacing` nt around occupied tracts are excluded. With the filament in bin v,
the site carrying word κ and its genomic copy in bin b are drawn with weight

    W(κ, b) = N(κ, b) · C(v, b)

where N counts the copies of κ in b, on both strands, and C is the Hi-C contact. A zero contact gets the
floor `hic_epsilon · s_v · s_b / S` (row sums s, total S). Bins with no contact at all are never visited.

**4. Fragment (synaptic complex).** Rad51 elongation is instantaneous on the model's time scale (seconds,
against minutes for koff1 and kdloop), so it has no speed. When the seed pairs, its permanent wall is
fixed once: an isolated mismatch is tolerated and a second one within `mm_gap_rad51` nt of the previous
one stops it, as does the end of the donor or of the filament, or an Rdh54 if `rdh54_blocks_elongation`.
The step after it forms, the fragment jumps to that wall. A neighbour in the way stops it earlier; it then
waits and jumps again the step after that neighbour leaves. Dissociation and invasion compete:

    koff1  = k_off1 · koff1_adj^n      n = ⌈(min(m, l_commit) − 8) / 3⌉,  m = matched nt
    kdloop = k_dloop                   only for fragments with m ≥ l_commit

`l_commit` is one commitment length for two things: past it the tract is stable (koff1 stops decreasing;
Qi 2015: ~15 nt resist facilitated exchange) and it can invade. koff1 stays on its plateau above
`l_commit`, not at 0: in the cell Srs2, Mph1 and the like still undo committed tracts.

**5. D-loop formation.** Rad54 invasion is instantaneous. The D-loop extends 5′ of the fragment with the
same mismatch rule, up to the first roadblock: an Rdh54 of the cell's map (a Poisson process of
`rdh54_per_kb`, drawn once per cell), another D-loop, the donor start, the resection front or the
filament start. Several D-loops coexist but never overlap.

**6. D-loop fate.** Extension, one exponential event at `k_dext`, competes with reversal, which depends
on length and mismatches:

    koff2 = k_dext · 2^(−(L − l_mid) / l_half) · S^mm
    P(extension) = k_dext / (k_dext + koff2)

L is the matched length of the joint and mm its number of mismatches. A clean joint of `l_mid` nt
extends with probability 1/2, and the odds of extension double every `l_half` nt (a logistic in L).
`S = reject_stringency_S`; each mismatch costs `l_half · log2(S)` nt (9.5 nt for Lys2_LY), and `S = 1`
turns divergence rejection off. The extension is one step: the X1000 batches swept a chain of 1 to 6
steps and DLC/DLE left it unconstrained (posterior = prior).

Terminal and internal joints. Pol δ primes from the 3′ end of the invading strand, so that end must be
paired. `tail_3p` is the part of the filament 3′ of the joint that cannot pair with the same donor in
register (Rad51's mismatch rule, Rdh54 ignored), computed once when the D-loop forms. Below `l_flap`
(30 nt) the joint is **terminal** (Pol δ trims short tails itself) and extends at `k_dext`. From
`l_flap` on it is **internal**: Rad1-Rad10 must first clip the 3′ flap, at `k_clip`, and only then can it extend
(Pâques & Haber 1997: Rad1-Rad10 and Msh2-Msh3 are needed only for tails ≥ 30 nt). Reversal competes at
both steps, so P(extension) = k_clip · k_dext / ((k_clip + koff2)(k_dext + koff2)) for an internal joint.
LYS2 joints are terminal; nearly every off-target joint is internal. The flap is not cut off the
filament: what it holds carries on until the search stops.

**7. After an extension.** The extension is recorded and the joint leaves the filament. The filament
stays where it is, with its other fragments and D-loops, and the search goes on. It stops a
Geometric(`k_stop`) time after the **first** extension: Srs2, recruited by PCNA, strips Rad51 upstream of
the extended joint, and nothing is left 3′ of it (Mendiboure 2026). Later extensions are recorded and do
not redraw the delay. `k_stop = 0` lets the search run to the end.

**Synthetic readouts.** DLC: a cell holding L bp of D-loop on the donor is captured with probability
`1 − exp(−L / xc)` (psoralen crosslinks as a Poisson process of spacing xc, `crosslinkers` = 250 to
2,000 bp; xc = 1 gives the raw bp), averaged over cells. DLE: empirical CDF of the first-extension time.
4C: genome-wide filament contacts pooled per bin.

### Parameters

Values from [yaml/Lys2_LY.yaml](yaml/Lys2_LY.yaml). Rates in min⁻¹, lengths in nt. Symbols are those of the
figures (`PARAM_LABELS` in `analysis/figures/style.py`, units in `PARAM_UNITS`); δ marks an on/off
switch.

| yaml name | Symbol | Value | What it sets |
|---|---|---|---|
| `k_on` | k_on | 1.2 | association attempt per free site |
| `k_off1` | k_off1 | 0.7 | basal fragment dissociation |
| `koff1_adj` | α_off1 | 0.7 | koff1 factor per matched triplet past the seed (≈ 0.36 kT) |
| `mm_gap_rad51` | g_mm | 4 | a second mismatch closer than this stops growth |
| `l_commit` | L_commit | 20 | commitment length: koff1 plateau and matched length needed to invade |
| `k_dloop` | k_dloop | 0.2 | invasion of a competent fragment |
| `rdh54_per_kb` | ρ_Rdh54 | 5 | Rdh54 per kb of filament (Poisson map, one per cell), mean spacing 1000/ρ nt; 0 = *rdh54Δ* |
| `rdh54_blocks_elongation` | δ_Rdh54 | true | an Rdh54 is also a wall for fragment growth, so a D-loop is never shorter than its fragment |
| `k_dext` | k_dext | 0.2 | D-loop extension, mean time 1/k_dext |
| `k_clip` | k_clip | 0.05 | 3′ flap clipping of an internal D-loop (tail ≥ l_flap) before its extension; placeholder, not fitted; 0 = *rad1Δ* |
| `l_flap` | L_flap | 30 | shortest 3′ tail that needs a clip, nt (Pâques & Haber 1997); fixed, not fitted; above the filament length = every joint terminal |
| `l_mid` | L_mid | 93 | joint length extended with probability 1/2 |
| `l_half` | λ_off2 | 25 | koff2 halves every l_half nt |
| `reject_stringency_S` | S | 1.3 | koff2 × S per mismatch, 1 = off |
| `k_stop` | k_stop | 0.01 | end of the search after the first extension, 0 = never |
| `k_jump1_max` | k_jump1,max | 0.16 | departure from the DSB bin, once open |
| `tau_open` | τ_open | 180 | time after the cut at which departure is half open, min |
| `k_jump2` | k_jump2 | 0.05 | return to the DSB bin |
| `frags_on_move`, `dloops_on_move` | M_frag, M_dloop | drop, anchor | what a jump does to the fragments (drop / keep) and to the D-loops (drop / keep / anchor), see step 2 |
| `tau_cut` | τ_cut | 22 | mean HO cut time, min (Piazza 2019) |
| `v_resec` | v_resec | 65 | resection, nt/min ≈ 3.9 kb/h (Zhu 2008) |
| `hic_epsilon` | ε_HiC | 0.01 | floor of zero Hi-C contacts |
| `kmer_spacing` | s_kmer | 1 | margin around occupied tracts, nt |
| `n_hours`, `dt`, `capture_every_min` | – | 8, 2 s, 2 | horizon, time step, recording interval |
| `n_cells`, `seed_zero`, `force_seed` | – | 6000, 1999, – | cells per set, design seed, fixed per-cell seed (debug) |

A parameter given as a list is swept (see `run -m`). Batches simulated before these names (`r_*`,
`shed_frags`, `l_min`, ...) are not read by this version: re-simulate them.

### Naming of parameters

The prefix of a name says what kind of quantity it is, and so its unit. The YAML key is also the symbol
of the figures and the text. Keep to it when adding a parameter.

| Prefix | Kind | Unit | Examples |
|---|---|---|---|
| `k_X` | rate of a stochastic event, mean waiting time 1/k_X | min⁻¹ | `k_on`, `k_off1`, `k_dloop`, `k_clip`, `k_dext`, `k_stop`, `k_jump2` |
| `v_X` | speed of a deterministic front | nt min⁻¹ | `v_resec` |
| `tau_X` | time constant | min | `tau_cut`, `tau_open` |
| `l_X` | length | nt | `l_commit`, `l_flap`, `l_mid`, `l_half` |
| verb | on/off switch | – | `rdh54_blocks_elongation` |
| `X_on_Y` | choice among named options (categorical) | – | `frags_on_move`, `dloops_on_move` |
| other | factor or density, named by what it is | as named | `koff1_adj`, `reject_stringency_S`, `rdh54_per_kb`, `mm_gap_rad51` |

Inside the model:

- **`koff1(n)`, `koff2(L, m)`** (no underscore) are rates in min⁻¹ derived from the `k_X` for one
  fragment (n Rad51 triplets) or one D-loop (L matched nt, m mismatches). Event names follow the same
  spelling: `kon`, `koff1`, `kdloop`, `koff2`, `kclip`, `kdext`, and counters `n_kon`, `n_kclip`, ...
- **`p_X`** is the probability that X fires in one time step, `1 − exp(−k · dt)`. It depends on `dt` and
  has no unit: `p_on`, `p_stop`, `p_jump2`, and per fragment or D-loop `p_off`, `p_any`.
- **Categorical parameters** are words in the YAML. The analyses, which work on numbers, replace each
  by its rank in `design.CATEGORICAL_LEVELS` (drop = 0, keep = 1, anchor = 2: how much survives a
  jump; `design.code_categories`), and the figures print the word back (`style.param_value`).
- **Physical constants** that no experiment would change are module constants in capitals with
  their unit: `RAD51_SIZE_NT`. A value taken from the literature but open to a mutant or a test
  stays a YAML parameter, even when it is not fitted: `l_flap`.

So: **k is a rate, p is a per-step probability.** A step of the pathway (invasion, clipping, extension)
is an event, so it gets a `k_`: `k_clip` is the rate at which Rad1-Rad10 clips a flap, and its 30 nt
threshold is the length `l_flap`.

### What is modelled, what is not

Modelled: Hi-C-weighted exploration with an opening cis/trans telegraph; exact 8-mer capture weighted by
copy number and contact; per-triplet stabilisation; instantaneous elongation to a wall set by the mismatch
rule; several fragments and D-loops on one filament; a Rad54 sweep bounded by Rdh54; length- and
mismatch-dependent D-loop reversal; terminal and internal joints, the latter extended only after their 3′
flap is clipped; a search that goes on after an extension until Srs2 stops it.

Not modelled (scope):
- one DSB end, haploid, no sister chromatid; no second-end capture, SDSA, DSBR or crossovers;
- Rad52 mediation and Rad51 loading (folded into the onset), Rad55-Rad57, filament mechanics and shape;
- anti-recombinases as actors: Srs2, Mph1 and STR are folded into koff1, koff2 and `k_stop`;
- mismatch repair: rejection is the gap rule plus `S`; 3′ tails gate extension (`k_clip`), not rejection;
- newly synthesised DNA: an extension adds no sequence to the filament;
- a 3D trajectory: every cell uses one population Hi-C map, measured in undamaged metaphase cells;
- seeds with a mismatch: a pairing needs one exact 8-mer, so a donor mismatched every ≤ 7 nt never pairs.

Phenomenological choices, not measured as such: the triplet form α^n of koff1, the 2^(−L/l_half) form of
koff2, the Hill exponent 2 of the mobility gate, the reuse of the Rad51 mismatch rule for the Rad54 sweep,
and the Poisson crosslink capture of the DLC (the crosslink spacing is not fitted).

Known partial result: the 2.1 / 1.0 / 0.5 kb ranking (LY, L, L500) is reproduced, but the simulated DLC
of L500 stays high at 8 h while the measured one returns to baseline.

### Differences from the thesis chapter

The thesis Methods describe the model that the B1–B4 calibration ran on. This branch has moved on since:

| Thesis | This branch |
|---|---|
| all sites open together, `L / v_resec` after the cut | progressive resection front from the 3′ end |
| flat `k_off2`, extension gate `Hill(L / L_1/2) · S^(−d)` (`joint_l_min`, `joint_hill_n`) | length- and mismatch-dependent koff2 (`l_mid`, `l_half`, `S^mm`), flat one-step `k_dext` |
| `dloop_min_size` and `koff1_clip_nt` (two lengths), `dloop_mean_spacing` (exponential roadblock) | one `l_commit`, `rdh54_per_kb` (one Rdh54 map per cell) |
| the first extension ends the run | the search goes on where it is, stopped by `k_stop` |
| every joint extends at the same pace | internal joints (3′ tail ≥ `l_flap`, 30 nt) need a clip first (`k_clip`) |
| elongation at `v_elong` = 300 nt/min | instantaneous jump to a precomputed wall |
| `reset_sc_level` 0 / 1 / 2 | `frags_on_move` (drop / keep), `dloops_on_move` (drop / keep / anchor) |
| DLC = D-loop length / 500, capped at 1 | DLC = `1 − exp(−L / xc)`, several xc |

## Configurations

A yaml has four blocks: `parameters` (above), `plots`, `filament` (`name`, `sequence`, `dsb_pos: chr:pos`)
and `donors` (a list of `name`, `chr`, `strand`, `start`, `end`).

| Folder | Content |
|---|---|
| `yaml/Lys2_LY.yaml` | reference: LY filament, LYS2 donor |
| `yaml/variants/` | other filaments and donors, one parameter set each |
| `yaml/X/` | calibration designs `<Donors>_<Filament>_X<n>.yaml`, lists sampled with `-m qmc` |
| `yaml/F/` | mechanistic grids `<Donors>_<Filament>__<p1>__<p2>.yaml`, run with `-m factorial` |
| `yaml/lee2016/` | the 24-donor panel of Lee et al. 2016 (CAN1 DSB, LEU2 donors) |

Filaments (sequences in `test_data/filaments-sequences.yaml`; DSB at chr V 116,167 unless noted):

| Filament | Length | What it is |
|---|---|---|
| `LY` | 2,069 | reference, homologous to LYS2 |
| `L`, `L500` | 1,045, 500 | the first 1 kb / 500 nt of LY |
| `Ty1LTR-LY` | 2,469 | a 0.4 kb Ty1 LTR 5′ of LY |
| `LY<B>x<n>` | 2,105 – 3,305 | LY cut into n blocks of B nt (65×32 … 1040×2), separated by 40-nt heterologous inserts |
| `L2R` | 1,321 | LEU2 filament at a CAN1 DSB (chr V 32,580), Lee 2016 |

Donors:

| Donor | Locus | Used in |
|---|---|---|
| `LYS2` | chr II 339,258–341,327 | most configurations |
| `CAN1` | chr V 33,026–35,095 | `Can1_LY`, `Lys2-Can1_LY` (intrachromosomal competitor) |
| `L200`, `L600` | chr V from 33,026, 200 / 600 nt | `Lys2-L200_LY`, `Lys2-L600_LY` (short competitor at CAN1) |
| `LEU2_1` … `LEU2_24` | 24 loci across the genome | `lee2016/` |

Vocabulary: a pairing or D-loop on a donor of the configuration's list (LYS2, CAN1, …) is
**on-target**; anywhere else in the genome it is **off-target** (the `"H"` pseudo-donor,
`donor_id = -1`). Output keys follow it as one word: `n_ontarget_dloops` / `n_offtarget_dloops`,
`n_bp_ontarget` / `n_bp_offtarget`, `ontarget__…` / `offtarget__…` metrics. On-target sums the
listed donors; each donor keeps its own series (`LYS2_DLC`, `LYS2_t_1st_dloop`, …) and metrics
(`donor__LYS2__…`), and figures name the donor rather than "on-target" when there is only one.

The last event of the model is a **D-loop extension** (`dext`), never "recombination": the steps
after it are not modelled, and a cell can extend several D-loops before `k_stop` ends the search.
Per cell, keys say `1st` for the first one, as for the first pairing and the first D-loop:
`t_1st_dext` (its ECDF is the DLE), `donor_1st_dext`, `LYS2_t_1st_dext`; `n_kdext` and `LYS2_n_kdext`
count all of them. Per D-loop, `t_dext` is the step at which that D-loop was extended (empty if it
never was). Metrics read `…__dext__…`, and `delta_1st_dext-1st_dloop` / `delta_dext-creation` are
the matching delays.

The genome must carry the donors: `S288c-Lys2.fa` (= the R64 reference) for LYS2, `S288c-Can1.fa`,
`S288c-Lys2-Can1.fa`, `S288c-Lys2-L200.fa`, `S288c-Lys2-L600.fa` and `S288c-Leu2-*.fa` for the others.

## Kmerus

`kmerize` writes `<genome>_kmerus_k<k>_<bin>bp_<raw|balanced>/`, a folder of `.npy` files read by memory
map, so a process only loads the k-mers of its filament:

| File | Content |
|---|---|
| `kmer_ptr.npy` | occurrences of k-mer code c are rows `ptr[c]:ptr[c+1]` (code: a=0 c=1 g=2 t=3, alphabetical order) |
| `occ_chr`, `occ_strand`, `occ_pos`, `occ_bin` | chromosome, strand (crick = reverse complement), strand-local start, Hi-C column (−1 = no cooler bin) |
| `hic.npy`, `bin_chr.npy`, `bin_start.npy` | the Hi-C at that resolution, nuclear chromosomes only, and its bins |
| `meta.json` | k, bin size, raw or balanced, fasta name and sha1 |

One kmerus per genome and per resolution: about 230 MB at 5 kb, 1.3 GB at 1 kb, a few seconds to build.
`run` reads k and the bin size from `meta.json` and warns when `-f` is not the fasta it was built on. The
old per-k-mer `.npz` format is refused.

## Outputs

```
OUT/NAME/
  parameters_space.tsv        every parameter set of the design, by uid
  completed_datasets.tsv      the finished ones
  <conf>.yaml                 copy of the configuration
  <uid>/
    <uid>.yaml, bins_meta.yaml
    records/trajectories/<fil>_track_traj_cell_<i>.npz     per cell, removed after -A unless -K
    records/statistics/<fil>_stats_cell_<i>.json, <fil>_dloops_cell_<i>.npz
    records/occupancy/<fil>_occupancy_matrix_cell_<i>.npz   plotted cells only
    records/aggregated/
      <fil>_<donor>_dlc_crosslinked_aggr.npz, <fil>_<donor>_dlc_raw.npz    DLC
      <fil>_ecdf_aggr.npz                                                  DLE (extension times)
      <fil>_4c_profiles_aggr.npz, <fil>_bins_aggr.npz                      contacts
      <fil>_frac_bp_aggr.npz, <fil>_mi_aggr.npz, <fil>_dloops.tsv.gz, <fil>_summary_stats.tsv.gz
    plots/
```

`<fil>` is the filament name. After `run -C` each `<uid>/` is a `<uid>.tar`, and `extract` restores it.

## References

From the thesis chapter (Mendiboure et al., *Mechanisms of homology search from multi-scale stochastic
simulations*), grouped by the part of the model they support.

**Pairing and stabilisation** (association, koff1)
- Qi et al. (2015). DNA sequence alignment by microhomology sampling during homologous recombination. *Cell*.
- Lee et al. (2015). Base triplet stepping by the Rad51/RecA family of recombinases. *Science*.
- Forget & Kowalczykowski (2012). Single-molecule imaging of DNA pairing by RecA reveals a three-dimensional homology search. *Nature*.

**Mismatches and divergence** (`mm_gap_rad51`, `S`)
- Anand et al. (2017). Rad51-mediated double-strand break repair and mismatch correction of divergent substrates. *Nature*.
- Danilowicz et al. (2015). The poor homology stringency in the heteroduplex allows strand exchange to incorporate desirable mismatches without sacrificing recognition in vivo. *Nucleic Acids Res*.
- Datta et al. (1996). Mitotic crossovers between diverged sequences are regulated by mismatch repair proteins in *S. cerevisiae*. *Mol Cell Biol*.
- Datta et al. (1997). Dual roles for DNA sequence identity and the mismatch repair system in the regulation of mitotic crossing-over in yeast. *PNAS*.
- Sugawara et al. (2004). Heteroduplex rejection during single-strand annealing requires Sgs1 helicase and mismatch repair proteins Msh2 and Msh6 but not Pms1. *PNAS*.
- Choi et al. (2022). Repair of mismatched templates during Rad51-dependent break-induced replication. *PLoS Genet*.

**D-loop formation, length and fate** (`l_commit`, Rdh54, koff2, kdext, `k_stop`)
- Amitani et al. (2006). Visualization of Rad54, a chromatin remodeling protein, translocating on single DNA molecules. *Mol Cell*.
- Shah et al. (2020). Rdh54/Tid1 inhibits Rad51–Rad54-mediated D-loop formation and limits D-loop length. *eLife*.
- Danilowicz et al. (2017). ATP hydrolysis provides functions that promote rejection of pairings between different copies of long repeated sequences. *Nucleic Acids Res*.
- Piazza et al. (2019). Dynamic processing of displacement loops during recombinational DNA repair. *Mol Cell*.
- Piazza et al. (2017). Multi-invasions are recombination byproducts that induce chromosomal rearrangements. *Cell*.
- Wright et al. (2018). Homologous recombination and the repair of DNA double-strand breaks. *J Biol Chem*.
- Ira & Haber (2002). Characterization of RAD51-independent break-induced replication that acts preferentially with short homologous sequences. *Mol Cell Biol*.
- Jinks-Robertson et al. (1993). Substrate length requirements for efficient mitotic recombination in *S. cerevisiae*. *Mol Cell Biol*.
- Fujitani et al. (1995). Dependence of frequency of homologous recombination on the homology length. *Genetics*.

**Mobility and nuclear context** (telegraph, Hi-C)
- Dumont et al. (2024). Mechanism of homology search expansion during recombinational DNA break repair in *S. cerevisiae*. *Mol Cell*.
- Piazza et al. (2021). Cohesin regulates homology search during recombinational DNA repair. *Nat Cell Biol*.
- Liu et al. (2023). In vivo tracking of functionally tagged Rad51 unveils a robust strategy of homology search. *Nat Struct Mol Biol*.
- Agmon et al. (2013). Effect of nuclear architecture on the efficiency of double-strand break repair. *Nat Cell Biol*.
- Renkawitz et al. (2013). Monitoring homology search during DNA double-strand break repair in vivo. *Mol Cell*.
- Lee et al. (2016). Chromosome position determines the success of double-strand break repair. *PNAS*.
- Hoang et al. (2010). Competitive repair by naturally dispersed repetitive DNA during non-allelic homologous recombination. *PLoS Genet*.

**Onset and resection** (`tau_cut`, `v_resec`)
- Zhu et al. (2008). Sgs1 helicase and two nucleases Dna2 and Exo1 resect DNA double-strand break ends. *Cell*.
- Fishman-Lobell et al. (1992). Two alternative pathways of double-strand break repair that are kinetically separable and independently modulated. *Mol Cell Biol*.
- Wolner et al. (2003). Recruitment of the recombinational repair machinery to a DNA double-strand break in yeast. *Mol Cell*.
- Sugawara et al. (2003). In vivo roles of Rad52, Rad54, and Rad55 proteins in Rad51-mediated recombination. *Mol Cell*.

**Assays** (calibration targets)
- Piazza et al. (2018). A proximity ligation-based method for quantitative measurement of D-loop extension in *S. cerevisiae*. *Methods Enzymol*.
- Piazza et al. (2019) and Dumont et al. (2024), above.

**Numerics and analysis** (time step, designs, importance, software)
- Gillespie (2001). Approximate accelerated stochastic simulation of chemically reacting systems. *J Chem Phys*.
- Tian & Burrage (2004). Binomial leap methods for simulating stochastic chemical kinetics. *J Chem Phys*.
- Sobol' (1967). On the distribution of points in a cube and the approximate evaluation of integrals. *USSR Comput Math Math Phys*.
- Owen (1998). Scrambling Sobol' and Niederreiter–Xing points. *J Complex*.
- Owen (2003). Quasi-Monte Carlo sampling. *SIGGRAPH 2003 Course 44*.
- Breiman (2001). Random forests. *Mach Learn*.
- Pedregosa et al. (2011). Scikit-learn: machine learning in Python. *J Mach Learn Res*.
- Harris et al. (2020). Array programming with NumPy. *Nature*.
- Dalcin et al. (2011). Parallel distributed computing using Python. *Adv Water Resour*.
- Abdennur & Mirny (2020). Cooler: scalable storage for Hi-C data and other genomically labeled arrays. *Bioinformatics*.
- Matthey-Doret et al. (2020). hicstuff: simple library/pipeline to generate and handle Hi-C data.
- Mendiboure et al. (2026). ssHiCstuff: a package for the design and analysis of ssDNA-specific Hi-C experiments. *Bioinformatics*.

## License, citation, credits

[AGPLv3](LICENSE). Cite as: Mendiboure N., sherpa (2026), https://github.com/nmendiboure/sherpa.

Genome Mechanics team, LBMC, ENS de Lyon. Computing resources: PSMN (ENS de Lyon), CC-IN2P3, IFB.
