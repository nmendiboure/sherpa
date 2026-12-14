# Architecture (version 1.0)

```
src/sherpa/
  main.py              the `sherpa` command: reads the subcommand, calls its class in commands.py
  commands.py          one class per subcommand; builds the parameter sets (sequential, factorial,
                       Sobol) and loads genome, kmerus, filament and donors before a run
  kmerization.py       `kmerize`: 8-mer index of a genome joined to its Hi-C map (.npz)
  utils.py             parameter table and types, uid hash, archives, extract, merge
  aggregate.py         pools the cells of one parameter set: DLC, DLE, 4C, D-loop tables
  plot.py              every figure of a simulation (single cell and pooled)
  position.py          donor position against Hi-C contact (Lee et al. 2016 reading)

  classes/             one cell
    simulation.py      Simu: one cell from onset to its end; the time loop and event counts
    filament.py        Filament: fragments and D-loops on the filament, every event (kon,
                       elongation, koff1, kdloop, koff2, kdext, jumps)
    fragment.py        Fragment: a paired, not yet invaded tract
    dloop.py           Dloop: an invaded tract
    genome.py          Genome: sequences and Hi-C bins
    donor.py           Donor: a locus of the configuration; tells homologous from heterologous
    kinetics.py        TimeGrid: time step, horizon, rate → per-step probability
    tracker.py         Tracker: what a cell records (bp per donor, D-loops, contacts, summary)
    occupancy.py       state of each filament nucleotide over time
    indexset.py        IndexedSet: a set that can be sampled by index
    orchestrator.py    distributes cells or parameter sets over MPI ranks, then aggregates

  analysis/            analyses of a batch of many parameter sets
    pipeline/          the stages of `importance` and `calibrate` (fit, noise floor, joint fit,
                       posterior, figures)
    io/                reading batches and experimental files
    figures/           calibration and posterior figures, and their style
    compare/           `compare`: calibrations along a chain of designs
    combine/           `combine`: parameter sets accepted by several constructs
    sweep/<grid>/      figure scripts for the factorial grids of yaml/F/ (run with python)
```

## Where to look

| To change… | Look at |
|---|---|
| an event of the model | `classes/filament.py` (what it does), `classes/simulation.py` (how often) |
| how a rate becomes a probability | `classes/kinetics.py` |
| what a cell records | `classes/tracker.py` |
| a pooled readout (DLC, DLE, 4C) | `aggregate.py` |
| a figure of a simulation | `plot.py` |
| a command-line option | the class of that command in `commands.py` |
| a new parameter | the yaml, `utils.DF_PARAMS` (type), then the class that reads it |

## Flow of a run

```
sherpa run
  commands.Run            parameter sets from the yaml, one uid each
  commands.prepare_simulation_data
                          Genome (FASTA + bins of the kmerus), Filament (+ k-mer pairs, Hi-C), Donors
  orchestrator            for each set, for each cell (spread over MPI ranks):
    simulation.Simu.run     onset, then one loop per time step:
                              jump → elongation → event counts → kon, kdloop, koff1, koff2, kdext
                            writes the cell's trajectories and statistics
  aggregate.main          (-A) pools the cells, writes records/aggregated/ and plots/
```
