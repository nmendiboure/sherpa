import timeit
import numpy as np
from cosmohs.cython.utils import cy_varange
from utils.tools import varange


"""
Test for varange vs. cy_varange
"""
x = np.random.randint(0, 1000, size=(1000,))
n = 5

python_time = timeit.timeit('varange(x, n)', globals=globals(), number=1000)
print(f"Execution time for varange pure python function: {python_time:.5f} s")

cython_time = timeit.timeit('cy_varange(x, n)', globals=globals(), number=1000)
print(f"Execution time for cy_varange cython function: {cython_time:.5f} s")

performance_improvement = (python_time - cython_time) / python_time * 100
print(f"Performance improvement : {performance_improvement:.2f}%")
