from __future__ import annotations


class IndexedSet:
    """
    O(1) add, discard, membership test, and integer-index access.

    Combines a list (random access) with a dict (position lookup) using the
    swap-and-pop idiom for O(1) removal without shifting elements:

        remove uid at index i
        → move last element into slot i
        → update its recorded index
        → pop the now-duplicate tail

    All four operations — add, discard, __contains__, __getitem__ — are O(1).
    """

    __slots__ = ('_keys', '_pos', '_size')

    def __init__(self) -> None:
        self._keys: list[int]       = []
        self._pos:  dict[int, int]  = {}   # uid -> current index in _keys
        self._size: int              = 0

    def add(self, uid: int) -> None:
        """Add uid if not already present. No-op otherwise."""
        if uid not in self._pos:
            self._pos[uid] = self._size
            self._keys.append(uid)
            self._size += 1

    def discard(self, uid: int) -> None:
        """Remove uid if present. No-op otherwise."""
        if uid not in self._pos:
            return
        i = self._pos.pop(uid)
        last = self._keys[-1]
        self._keys[i] = last
        self._keys.pop()
        self._size -= 1
        if i < self._size:  # uid was not the tail element
            self._pos[last] = i

    def __contains__(self, uid: int) -> bool:
        return uid in self._pos

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index: int) -> int:
        return self._keys[index]

    def __iter__(self):
        """Iterate over uids in insertion-survived order.

        The iterator does NOT snapshot: callers that mutate the set
        (add/discard) during iteration should wrap with ``list(...)``.
        """
        return iter(self._keys)

    def clear(self) -> None:
        self._keys.clear()
        self._pos.clear()
        self._size = 0
