from mpi4py import MPI
import time
import os
import pydevd_pycharm

size = MPI.COMM_WORLD.Get_size()
rank = MPI.COMM_WORLD.Get_rank()
port_mapping = [65117, 65118, 65119, 65115]
pydevd_pycharm.settrace('localhost', port=port_mapping[rank], stdoutToServer=True, stderrToServer=True)

print(os.getpid())

if(rank==0):
    print(size, rank)
    print('go boy go !!!')
else:
    print(size, rank)
    print('run Forrest...')