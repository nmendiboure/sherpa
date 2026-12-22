"""The compiled engine: one cell, in numba.

    compiler.py   how the code is compiled, and when the cache is still good
    genome.py     the filament and the genome, base by base
    pairs.py      the (site, locus) pairs a fragment can be born from
    contacts.py   the Hi-C map, seen from where the filament stands
    params.py     the rates and lengths of one parameter set
    pool.py       a set of numbers: who is alive
    sites.py      which places of the filament are free
    homology.py   how far a joint can pair
    fragment.py   a fragment: birth, growth, death
    dloop.py      a D-loop: birth, clipping, death
    cell.py       the state of one cell: all of the above, put together
    records.py    what a cell leaves: counts, curves, snapshots
    events.py     what happens during one step: jump, growth, kon, koff1, kdloop, ...
    loop.py       run_cell: one cell from start to end. Start reading here
    bridge.py     Python objects <-> the arrays above (ordinary Python, not compiled)

There are no classes with methods here, only data and functions:

    np.dtype      one row of a table, like a C struct: a fragment, a D-loop. `f = rows[i]` is a
                  view: writing `f.end = 42` writes into the table.
    NamedTuple    a bundle of arrays or settings passed together. Its fields cannot be
                  replaced, the content of its arrays can. A number that changes is therefore an
                  array of one cell: `n[0]`.

All the numba code must stay in this folder: the cache only watches these files (compiler.py).
"""
