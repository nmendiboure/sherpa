# Architecture (version 1.2)

```
src/sherpa/
  __init__.py          __version__, and a one-line map of the package
  __main__.py          `python -m sherpa`, same as the `sherpa` command
  cli/                 the `sherpa` command
    __init__.py          the parser: one subcommand per class of COMMANDS
    base.py              what every command shares: help formatter, base class, exit codes
    simulate.py          kmerize, run, profile
    records.py           aggregate, compress, extract, merge
    analyse.py           importance, calibrate, compare, combine
  design.py            which parameter sets a study simulates (sequential, factorial, Sobol),
                       their uids and seeds
  kmerization.py       the kmerus: k-mer index of a genome on the bins of one Hi-C resolution

  model/               one cell
    simulation.py        Simu: one cell from the cut to the end; the time loop
    filament.py          Filament: the state of one cell's filament and its events
                         (kon, koff1, kdloop, koff2, kclip, kdext, moves)
    joints.py            Fragment, Dloop: what the filament forms on the genome
    sites.py             SiteMap: which k-mer sites are free, the resection front
    pairs.py             PairTable: every (filament site, genomic copy) pair kon draws from
    rates.py             Rates: koff1(n), koff2(L, m) and the per-step probabilities of one set
    homology.py          how far a joint pairs: 3′ wall, 3′ tail, 5′ bound
    genome.py            Genome, Donor: the sequences, the Hi-C bins, the donors
    kinetics.py          TimeGrid (rate → probability), crosslink capture of the DLC
    tracker.py           Tracker, Occupancy: what a cell records
    indexset.py          IndexedSet: a set that can be sampled by index

  run/                 a study on disk
    prepare.py           parameters, genome, kmerus, filament and donors, before the first cell
    executor.py          how many workers, and their process pool
    orchestrator.py      the queue of cells, then the pooling of each parameter set

  records/             what a simulation leaves
    aggregate.py         pools the cells of one parameter set: DLC, DLE, 4C, D-loop tables, figures
    layout.py            where the simulations of a batch are: <uid>/, <uid>.tar, shards, parts
    archive.py           compress, extract, delete
    merge.py             one batch from several (shards, parts, reruns)
    position.py          donor position against Hi-C contact (Lee et al. 2016)

  plots/               figures of one cell or one parameter set
    cell.py              trajectories, occupancy
    simulation/          pooled figures, one family per module: occupancy, events, ratios,
                         contacts, dloops
    hic.py               the Hi-C map of a kmerus
    style.py             font, colours, chromosome names, set in one place

  analysis/            analyses of a batch of many parameter sets (docs/analysis.md)
    pipeline/            the stages of `importance` and `calibrate`, their config and scoring
    io/                  reading batches and measured curves
    figures/             calibration and posterior figures, and their style
    compare/             `compare`: calibrations along a chain of designs
    combine/             `combine`: θ accepted by several constructs
    sweep/<grid>/        figure scripts of the factorial grids (run with python)
```

## Where to look

| To change… | Look at |
|---|---|
| an event of the model | `model/filament.py` (what it does), `model/simulation.py` (when) |
| a rate formula | `model/rates.py` |
| how far a fragment grows, where a D-loop stops | `model/homology.py` |
| what a cell records | `model/tracker.py` |
| a pooled readout (DLC, DLE, 4C) | `records/aggregate.py`, `model/kinetics.py` (DLC capture) |
| a figure of a simulation | `plots/` |
| a command-line option | the class of that command in `cli/` |
| a new parameter | the yaml, `design.py` (its type), then the class that reads it |
| how cells are spread over cores | `run/executor.py`, `run/orchestrator.py` |

## Flow of a run

```
sherpa run | scan | grid
  cli/simulate.Run, Scan, Grid   the sets of the yaml, Sobol points, or every combination
                                 (design.py), one uid each
  run/prepare               Genome, Filament (+ its pair table and Hi-C), Donors
  run/orchestrator          one queue of (parameter set, cell), shared by the workers:
    model/simulation.Simu     onset, then one loop per time step:
                                resection → move → growth → kon, kdloop, koff1, koff2, kclip, kdext
                              writes the cell's records
    records/aggregate         (-A) when a set's last cell is back: pools it, writes
                              records/aggregated/ and plots/, then cleans (-K) and archives (-C)
```

## Rules the code follows

- **One module, one concept.** A reader looks for a concept (the genome, the D-loops, archiving),
  not for a kind of object. A large class keeps its file (`Filament`); small classes of one concept
  share one (`Genome` and `Donor`). Aim for 200 to 800 lines per module.
- **No `utils.py`.** Each piece lives where it serves: uids in `design.py`, archives in `records/`,
  figure style in `plots/style.py`.
- **Imports go one way.** `cli` depends on everything and nothing depends on `cli`; `run` depends
  on `model`, `records` and `plots`; `analysis` only reads `design`, `records`, `model.kinetics` and
  `plots.style`. Absolute imports with a stable alias: `import sherpa.model.genome as gn`.
- **Same records whatever the parallelism.** A cell's seed depends on (`seed_zero`, uid, cell) only.
  `tests/test_run.py` checks it against a golden run.

## Still too large

| Where | Lines | Next step |
|---|---|---|
| `analysis/pipeline/stages.py` | 1,260 | one module per stage in `stages/`: importance, fit, noisefloor, jointfit, posterior, figures |
| `Simu._run`, `Tracker.summarize` | ~270, ~300 | cut into named steps; a method problem, not a file problem |
| `analysis/sweep/<grid>/` | – | folder names with dashes cannot be imported: these are paper figure scripts, their place is a `studies/` folder outside the package |

## Tests

`tests/` runs on a synthetic genome of three 30 kb chromosomes, without the files of `resources/`:

| File | Checks |
|---|---|
| `test_run.py` | a seeded run against `tests/golden/tiny_run.json`; 1 and 3 workers give the same records; failures, killed workers, `-E` reruns; run → extract → merge |
| `test_cli.py` | every command parses its options and has a help; the old `-P` (MPI) is refused |
| `test_design.py`, `test_uid.py` | sequential, factorial and Sobol designs, shards and parts, uids |
| `test_kinetics.py`, `test_kmerus.py` | rate → probability, crosslinks, the kmerus layout |
