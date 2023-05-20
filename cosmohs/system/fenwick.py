
"""
The core idea of the Fenwick Tree is that each node maintains a sum of weights
from a certain range in the original list, and these ranges are chosen such that any
prefix sum can be computed by summing just O(log n) ranges.

The Fenwick tree represents an array of n numbers. It has two main operations: update and query.
The update operation adds a value to an element of the array. The query operation can calculate
the sum of the first b elements, or the sum of the elements between a and b (inclusive).

The tree is built by an initial array with 1-based index. The size of the array is n + 1,
where n is the number of elements in the input list. Each node of the tree at index i
maintains the cumulative sum from index (i - 2^r + 1) to index i,
where r represents the last set bit in the binary representation of i.
"""


class FenwickTree:
    def __init__(self, size):
        self.size = size
        self.tree = [0] * (size + 1)

    def update(self, i, val):
        """
        Update the value at position i with val.
        """
        i += 1  # adjust from 0-based to 1-based index
        while i <= self.size:
            self.tree[i] += val
            i += i & -i  # move to the next index

    def query(self, i):
        """
        Query the cumulative sum up to position i.
        """
        i += 1  # adjust from 0-based to 1-based index
        result = 0
        while i > 0:
            result += self.tree[i]
            i -= i & -i  # move to the parent
        return result

    def range_query(self, i, j):
        """
        Query the cumulative sum between positions i and j (inclusive).
        """
        return self.query(j) - self.query(i - 1)

    def get_total_weight(self):
        """
        Get the total weight of the cumulative sum
        """
        return self.query(self.size - 1)

    def weighted_choice(self):
        """
        Returns a position chosen randomly, where positions with higher weights are more likely to be chosen.
        """
        x = random.random() * self.query(self.size - 1)
        # binary search to find the index where cumulative weight >= x
        left, right = 0, self.size - 1
        while left < right:
            mid = (left + right) // 2
            if self.query(mid) < x:
                left = mid + 1
            else:
                right = mid
        return left


if __name__ == '__main__':
    # Create Fenwick Tree
    import random
    fenwick_tree = FenwickTree(2000)
    weights = [random.uniform(0, 0.0001) for _ in range(2000)]
    positions = [i for i in range(2000)]

    # Initially all positions are active. Assume weights are in a list weights.
    pos = 1
    for i in range(2000):
        fenwick_tree.update(i, weights[i])

    # To make a position inactive, subtract its weight.
    fenwick_tree.update(pos, -weights[pos])
    random_pos = fenwick_tree.weighted_choice()
