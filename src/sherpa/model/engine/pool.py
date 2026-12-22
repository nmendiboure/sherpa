"""A set of numbers from 0 to capacity - 1: who is alive.

Same trick as indexset.IndexedSet: add, discard, look up and pick at random all cost O(1).

    keys    [5, 20, 7, ...]     the members, side by side; only the first n[0] count
    where   where[20] = 1       the place of each number in `keys`, -1 if absent
"""

from typing import NamedTuple

import numpy as np

from sherpa.model.engine.compiler import allocates, inline


class Pool(NamedTuple):
    keys: np.ndarray
    where: np.ndarray
    n: np.ndarray            # [0]: how many members


@allocates
def new_pool(capacity):
    return Pool(keys=np.zeros(capacity, np.int32), where=np.full(capacity, -1, np.int32),
                n=np.zeros(1, np.int64))


@inline
def contains(pool, key):
    return pool.where[key] >= 0


@inline
def add(pool, key):
    if pool.where[key] < 0:
        pool.where[key] = pool.n[0]
        pool.keys[pool.n[0]] = key
        pool.n[0] += 1


@inline
def discard(pool, key):
    """The last member takes the place left. To discard while looping, loop backwards."""
    place = pool.where[key]
    if place >= 0:
        pool.n[0] -= 1
        last = pool.keys[pool.n[0]]
        pool.keys[place] = last
        pool.where[last] = place
        pool.where[key] = -1


@inline
def clear(pool):
    for i in range(pool.n[0]):
        pool.where[pool.keys[i]] = -1
    pool.n[0] = 0


@inline
def sample(pool, k, out):
    """Write k distinct members into `out`, every choice equally likely. Returns how many
    (all of them if k is larger than the pool).

    Floyd's algorithm: k draws whatever the size of the pool, none rejected."""
    n = pool.n[0]
    if k >= n:
        for i in range(n):
            out[i] = pool.keys[i]
        return n
    for i in range(k):                          # k distinct places...
        last = n - k + i
        place = int(np.random.random() * (last + 1))
        for j in range(i):
            if out[j] == place:                 # already taken: `last` cannot be
                place = last
                break
        out[i] = place
    for i in range(k):                          # ...then who is there
        out[i] = pool.keys[out[i]]
    return k
