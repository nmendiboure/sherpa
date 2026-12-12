![strip](img/logos/strip.png)

# SHERPA — Stochastic Homology Exploration and Recognition Pathway Analysis

SHERPA simulates the homology search of one Rad51–ssDNA filament in one budding-yeast cell, from the
double-strand break (DSB) to D-loop extension, at nucleotide resolution. Inputs: a genome and a Hi-C
map. Outputs: thousands of single-cell trajectories pooled into DLC, DLE and 4C-like profiles, scored
against the measured ones.

Reference system: a DSB at *ura3Δ* (chr V) exposes 2,069 nt homologous to the *LYS2* donor on chr II.
Branch `feature` is the main line; `reduced` is an experimental remake, not described here.

| See also | |
|---|---|
| [docs/changes_1.2.0.md](docs/changes_1.2.0.md) | what changed since 1.0 (tag `v1.0.0`): parameters, model, outputs |
| [test_data/README.md](test_data/README.md) | input files and their naming |
| [bash/README.md](bash/README.md) | local and Slurm runs |
| [docs/references.md](docs/references.md) | literature behind each part of the model |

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

Extras: `.[test]` (pytest), `.[profile]` (snakeviz, tuna), `.[hic]` (hicstuff).

Tests take a few seconds on a synthetic genome:

```bash
python -m pytest
```

`tests/test_run.py` compares a seeded run with `tests/golden/tiny_run.json`. After a deliberate change of
the model, regenerate it with `SHERPA_UPDATE_GOLDEN=1 python -m pytest tests/test_run.py`.

## Quick start

Unpack the genomes and the Hi-C outside the repository:

```bash
7z x test_data/S288c_genomes.7z -o$HOME/sherpa-data && 7z x test_data/AD265_AD266_mcool.7z -o$HOME/sherpa-data/hic
```

Build the k-mer index once:

```bash
sherpa kmerize -b 5kb -k 8 -g ~/sherpa-data/S288c_genomes/S288c-Lys2.fa -m ~/sherpa-data/hic/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool -o ~/sherpa-data/kmerus/
```

Run the reference configuration (6,000 cells; lower `n_cells` in a copy for a quick try):

```bash
sherpa run -f ~/sherpa-data/S288c_genomes/S288c-Lys2.fa -k ~/sherpa-data/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw -y yaml/Lys2_LY.yaml -o ~/sherpa-data/outputs/ -N test -A
```

## Repository

| Path | Content |
|---|---|
| `src/sherpa/` | the package: `cli/` (commands), `model/` (one cell), `run/` (a study), `records/` (outputs), `plots/`, `analysis/` |
| `yaml/` | run configurations |
| `test_data/` | genomes, Hi-C, measured DLC / DLE / 4C |
| `tests/` | pytest suite |
| `bash/` | local and Slurm run scripts |
| `docs/` | release notes, references, design notes |
| `scratch/` | one-off scripts, not part of the package |

## Pipeline

```
genome .fa + Hi-C .mcool ──kmerize──> kmerus/         once per genome × resolution
yaml + kmerus ─────────────run──────> OUT/NAME/<uid>/  one uid per parameter set
                           aggregate  <uid>/records/aggregated/ + plots   (or run -A)
on a cluster: run -C → extract → merge ──> one batch
batch ────importance──> what the parameters do (no data)
batch ────calibrate───> fit to DLC / DLE / 4C, posteriors
calib-* ──compare─────> a calibration chain (X1 → X2 → …)
calib-* ──combine─────> parameter sets that fit several constructs
```

## Commands

`sherpa <command> -h` lists every option.

| Command | Typical call | Does |
|---|---|---|
| `kmerize` | `sherpa kmerize -b 5kb -k 8 -g G.fa -m H.mcool -o kmerus/` | k-mer index of the genome on the Hi-C bins |
| `run` | `sherpa run -f G.fa -k KMERUS -y CONF.yaml -o OUT -N NAME -A` | simulates every parameter set of the yaml |
| `profile` | `sherpa profile -f G.fa -k KMERUS -y CONF.yaml -o OUT` | one run under the profiler |
| `aggregate` | `sherpa aggregate -s OUT/NAME/<uid> -k KMERUS` | pools the cells of one uid, draws the figures |
| `compress` / `extract` | `sherpa extract -b OUT/STUDY` | `<uid>/` ↔ `<uid>.tar` |
| `merge` | `sherpa merge -o OUT/STUDY_merged -b OUT/STUDY` | one batch from many shards or parts |
| `importance` | `sherpa importance -b BATCH -t 16` | random forest + permutation importance per observable |
| `calibrate` | `sherpa calibrate -b BATCH -n NAME --dlc DLC.tsv --dle DLE.tsv -t 16` | fit → noise floor → joint fit → posterior → figures |
| `compare` | `sherpa compare -o OUT/cmp -c X1/calib-A -c X2/calib-A` | calibrations of a chain of batches |
| `combine` | `sherpa combine -o OUT -n NAME -c L/calib-A -c LY/calib-A` | parameter sets accepted by several constructs |

### `run`

| Option | Meaning |
|---|---|
| `-m sequential` (default) | one parameter set per position of the yaml lists |
| `-m factorial` | every combination; split over jobs with `--part-id P --n-parts M` |
| `-m qmc -B 1000` | Sobol design on the yaml grids; shards with `--shard-id k --n-shards K` |
| `-w N` | worker processes (default: one per physical core); `-w 1` runs in one process |
| `-A` / `-C` / `-K` | aggregate at the end / one `.tar` per uid / keep per-cell files |
| `-T TMPDIR` | write on the node's local disk, move at the end (implies `-C`) |
| `-E params.tsv` | skip the parameter sets already done |

A parameter set is identified by its **uid**, a hash of the model parameters (`n_cells` and seeds
excluded).

### Calibration data

| Option | Format | Files |
|---|---|---|
| `--dlc`, `--dle` | TSV `time_hour time_frac mean sd n` | `test_data/dlc`, `test_data/dle` |
| `--4c2h`, `--4c4h` | TSV `chr chr_bins genome_bins frequency` | `test_data/4c` |

## The model

One resected end, haploid cell, no sister chromatid. Time step 2 s, horizon 8 h. A rate `k` (min⁻¹)
fires in one step with probability `1 − exp(−k·dt)`; each object has at most one event per step.

| Step | What happens |
|---|---|
| 1. Onset | HO cut after `Exp(tau_cut)`; a resection front then exposes the tract from its 3′ end at `v_resec` |
| 2. Mobility | the filament leaves the DSB bin at `k_jump1(t)` for a random bin, and returns at `k_jump2` |
| 3. Association | each free 8-mer site pairs at `k_on` with a genomic copy, weighted by Hi-C contact |
| 4. Fragment | it grows at once to a fixed wall, then dissociates (koff1) or invades (kdloop) |
| 5. D-loop | Rad54 opens it 5′ of the fragment, up to the first roadblock |
| 6. D-loop fate | reversal (koff2) against extension (kdext); internal joints are clipped first (kclip) |
| 7. Stop | the search ends after the first extension, at `k_stop` |

**Mobility.** Departure opens with time since the cut:

    k_jump1(t) = k_jump1_max · t² / (tau_open² + t²)

What a jump does to what the filament holds:

| Key | `drop` | `keep` | `anchor` |
|---|---|---|---|
| `frags_on_move` | fragments dissociate | they stay on their donor | – |
| `dloops_on_move` | D-loops dissociate | they stay and go on | no jump while a D-loop exists |

Default: `drop`, `anchor`. Dropping the D-loops while keeping the fragments is refused.

**Association.** With the filament in bin v, a word κ and its copy in bin b are drawn with weight
`N(κ, b) · C(v, b)`: copies of κ in b times the Hi-C contact. Zero contacts get the floor `hic_epsilon`.

**Fragment.** Its wall is the first of: a second mismatch within `mm_gap_rad51` nt of the previous one,
the end of the donor or filament, an Rdh54 (if `rdh54_blocks_elongation`). A neighbour in the way stops
it until it leaves.

    koff1  = k_off1 · koff1_adj^n      n = Rad51 triplets past the seed, capped at l_commit
    kdloop = k_dloop                   only once the matched length reaches l_commit

**D-loop.** It extends 5′ with the same mismatch rule, up to an Rdh54 (`rdh54_per_kb`, one map per
cell), another D-loop, the donor start, the resection front or the filament start.

    koff2 = k_dext · 2^(−(L − l_mid) / l_half) · S^mm      L matched nt, mm mismatches

A clean joint of `l_mid` nt extends with probability 1/2. A joint whose 3′ tail is ≥ `l_flap` nt is
**internal**: Rad1-Rad10 clips it at `k_clip` before it can extend. Shorter tails are **terminal**.

**Readouts.** DLC: a cell with L bp of D-loop on the donor counts with probability `1 − exp(−L / xc)`,
for crosslink spacings `xc` of 250–2,000 bp. DLE: ECDF of the first extension. 4C: filament contacts per
bin.

### Parameters

Values of [yaml/Lys2_LY.yaml](yaml/Lys2_LY.yaml). Rates in min⁻¹, lengths in nt. A list in the yaml is
swept (`run -m`).

| Name | Value | Sets |
|---|---|---|
| `k_on` | 1.2 | association per free site |
| `k_off1` | 0.7 | basal fragment dissociation |
| `koff1_adj` | 0.7 | koff1 factor per matched triplet |
| `mm_gap_rad51` | 4 | a second mismatch closer than this stops pairing |
| `l_commit` | 20 | koff1 plateau and length needed to invade |
| `k_dloop` | 0.2 | invasion |
| `rdh54_per_kb` | 5 | Rdh54 density; 0 = *rdh54Δ* |
| `rdh54_blocks_elongation` | true | an Rdh54 also stops fragment growth |
| `k_dext` | 0.2 | D-loop extension |
| `k_clip` | 0.05 | 3′ flap clipping of internal joints; 0 = *rad1Δ* (placeholder) |
| `l_flap` | 30 | shortest tail that needs a clip (fixed) |
| `l_mid` | 93 | joint length extended with probability 1/2 |
| `l_half` | 25 | koff2 halves every `l_half` nt |
| `reject_stringency_S` | 1.3 | koff2 factor per mismatch; 1 = off |
| `k_stop` | 0.01 | end of the search after the first extension; 0 = never |
| `k_jump1_max` | 0.16 | departure from the DSB bin, once open |
| `tau_open` | 180 | half-opening time of departure, min |
| `k_jump2` | 0.05 | return to the DSB bin |
| `frags_on_move`, `dloops_on_move` | drop, anchor | effect of a jump (see above) |
| `tau_cut` | 22 | mean HO cut time, min |
| `v_resec` | 65 | resection speed, nt/min |
| `hic_epsilon` | 0.01 | floor of zero Hi-C contacts |
| `kmer_spacing` | 1 | margin around occupied tracts |
| `n_hours`, `dt`, `capture_every_min` | 8, 2 s, 2 | horizon, time step, recording interval |
| `n_cells`, `seed_zero` | 6000, 1999 | cells per set, design seed |

### Naming

| Form | Kind | Unit | Examples |
|---|---|---|---|
| `k_X` | rate of an event | min⁻¹ | `k_on`, `k_dext` |
| `v_X` | speed | nt/min | `v_resec` |
| `tau_X` | time constant | min | `tau_cut` |
| `l_X` | length | nt | `l_commit`, `l_flap` |
| `X_on_Y` | named options | – | `frags_on_move` |
| `p_X` | per-step probability (internal) | – | `p_on`, `p_stop` |
| `kX` | an event or a derived rate (internal) | – | `koff1`, `kdext`, counter `n_kdext` |

Figure symbols are in `PARAM_LABELS` (`analysis/figures/style.py`).

| Term | Meaning | Keys |
|---|---|---|
| on-target | on a donor of the configuration | `n_bp_ontarget`, `LYS2_…`, `donor__LYS2__…` |
| off-target | anywhere else in the genome | `n_bp_offtarget`, `offtarget__…` |
| D-loop extension | the last modelled step (never "recombination") | `t_1st_dext` per cell (its ECDF is the DLE), `t_dext` per D-loop |

### Scope

| Modelled | Not modelled |
|---|---|
| Hi-C-weighted search with a cis/trans telegraph | second end, sister chromatid, SDSA, crossovers |
| exact 8-mer capture, per-triplet stabilisation | Rad52 mediation, Rad51 loading, filament mechanics |
| several fragments and D-loops per filament | Srs2, Mph1, STR as actors (folded into koff1, koff2, `k_stop`) |
| Rad54 sweep bounded by Rdh54 | mismatch repair beyond the gap rule and `S` |
| length- and mismatch-dependent reversal | new DNA synthesis, 3D trajectories (one population Hi-C) |
| terminal vs internal joints | seeds with a mismatch |

Known limit: the LY / L / L500 ranking is reproduced, but the simulated DLC of L500 stays high at 8 h.

## Configurations

A yaml has four blocks: `parameters`, `plots`, `filament` (`name`, `sequence`, `dsb_pos: chr:pos`) and
`donors` (`name`, `chr`, `strand`, `start`, `end`). The genome must carry the donors.

| Folder | Content |
|---|---|
| `yaml/Lys2_LY.yaml` | reference: LY filament, LYS2 donor |
| `yaml/variants/` | other filaments and donors |
| `yaml/X/` | calibration designs, run with `-m qmc` |
| `yaml/F/` | mechanistic grids `<Donors>_<Filament>__<p1>__<p2>.yaml`, run with `-m factorial` |
| `yaml/lee2016/` | the 24-donor panel of Lee et al. 2016 |

| Filament | Length | What it is |
|---|---|---|
| `LY` | 2,069 | reference, homologous to LYS2 |
| `L`, `L500` | 1,045, 500 | first 1 kb / 500 nt of LY |
| `Ty1LTR-LY` | 2,469 | LY with a 0.4 kb Ty1 LTR on its 5′ side |
| `LY<B>x<n>` | 2,105–3,305 | LY in n blocks of B nt separated by 40-nt inserts |
| `L2R` | 1,321 | LEU2 filament at a CAN1 DSB (Lee 2016) |

| Donor | Locus | Genome |
|---|---|---|
| `LYS2` | chr II 339,258–341,327 | `S288c-Lys2.fa` (= R64) |
| `CAN1` | chr V 33,026–35,095 | `S288c-Can1.fa`, `S288c-Lys2-Can1.fa` |
| `L200`, `L600` | chr V from 33,026 | `S288c-Lys2-L200.fa`, `S288c-Lys2-L600.fa` |
| `LEU2_1` … `LEU2_24` | across the genome | `S288c-Leu2-*.fa` |

## Kmerus

`kmerize` writes `<genome>_kmerus_k<k>_<bin>bp_<raw|balanced>/`, `.npy` files read by memory map. About
230 MB at 5 kb, a few seconds to build.

| File | Content |
|---|---|
| `kmer_ptr.npy` | occurrences of k-mer code c are rows `ptr[c]:ptr[c+1]` |
| `occ_chr`, `occ_strand`, `occ_pos`, `occ_bin` | chromosome, strand, start, Hi-C column (−1 = none) |
| `hic.npy`, `bin_chr.npy`, `bin_start.npy` | the Hi-C at that resolution and its bins |
| `meta.json` | k, bin size, raw or balanced, fasta name and sha1 |

## Outputs

```
OUT/NAME/
  parameters_space.tsv        every parameter set, by uid
  completed_datasets.tsv      the finished ones
  <uid>/
    records/trajectories/     per cell (removed after -A unless -K)
    records/statistics/       per cell
    records/aggregated/       DLC, DLE, 4C, contacts, D-loop tables, summary stats
    plots/
```

After `run -C` each `<uid>/` is a `<uid>.tar`; `extract` restores it.

## License, citation, credits

[AGPLv3](LICENSE). Cite as: Mendiboure N., sherpa (2026), https://github.com/nmendiboure/sherpa.

Genome Mechanics team, LBMC, ENS de Lyon. Computing resources: PSMN (ENS de Lyon), CC-IN2P3, IFB.
