"""Simulation UIDs and seeds.

A UID names a simulation folder and feeds its random seed, so a change here would
orphan every batch already on disk. The literal values below must never move.
"""

import sherpa.utils as ut


def test_uid_is_pinned():
    assert ut.get_unique_hashuid({"k_on": 1.2, "k_off1": 0.7, "seed_zero": 1999}) == "459e1287c23be91d"


def test_uid_ignores_key_order_and_force_seed():
    a = ut.get_unique_hashuid({"k_on": 1.2, "k_off1": 0.7})
    b = ut.get_unique_hashuid({"k_off1": 0.7, "k_on": 1.2, "force_seed": 42})
    assert a == b


def test_uid_depends_on_values():
    assert ut.get_unique_hashuid({"k_on": 1.2}) != ut.get_unique_hashuid({"k_on": 1.3})


def test_uid_size():
    assert len(ut.get_unique_hashuid({"x": 1})) == 16
    assert len(ut.get_unique_hashuid({"x": 1}, size=8)) == 8


def test_uid_unique_within_used_set():
    used = set()
    first = ut.get_unique_hashuid({"x": 1}, used=used)
    second = ut.get_unique_hashuid({"x": 1}, used=used)
    assert first != second
    assert used == {first, second}


def test_uid_to_seed_int():
    assert ut.uid_to_seed_int("ffffffff00000000") == 2**32 - 1
    assert ut.uid_to_seed_int("0000000a12345678") == 10
