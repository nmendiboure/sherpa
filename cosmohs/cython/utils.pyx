# distutils: language=c++
# distutils: extra_compile_args=-O3

import numpy as np
cimport numpy as np

ctypedef np.int_t DTYPE_t

cpdef np.ndarray[DTYPE_t, ndim=1] cy_varange(np.ndarray[DTYPE_t, ndim=1] x, int n):
    cdef int i, j, k = 0
    cdef np.ndarray[DTYPE_t, ndim=1] res = np.empty(len(x) * (2 * n + 1), dtype=int)
    for i in range(len(x)):
        for j in range(-n, n + 1):
            res[k] = x[i] + j
            k += 1
    return res