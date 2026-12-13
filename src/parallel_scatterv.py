"""
Параллельное умножение матрицы на вектор через Scatterv/Gatherv.
Студентка: Omarova Juma
"""

import time
import numpy as np
from mpi4py import MPI

from sequential import read_params, read_matrix, read_vector
from mpi_common import auxiliary_arrays_determination


def scatterv_mat_vec_mult(A, x, comm):
    """Параллельное умножение: Scatterv для матрицы, Bcast для вектора, Gatherv для результата."""
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Рассылка размеров матрицы
    dims = np.zeros(2, dtype=np.int64)
    if rank == 0:
        dims[0], dims[1] = A.shape
    comm.Bcast(dims, root=0)
    M, N = int(dims[0]), int(dims[1])

    # Распределение строк
    rcounts, displs = auxiliary_arrays_determination(M, size)
    local_rows = int(rcounts[rank])

    # Локальная часть матрицы
    local_A = np.empty((local_rows, N), dtype=np.float64)
    if rank != 0:
        x = np.empty(N, dtype=np.float64)

    # Рассылка частей матрицы через Scatterv
    if rank == 0:
        sendbuf = [A, rcounts * N, displs * N, MPI.DOUBLE]
    else:
        sendbuf = None
    comm.Scatterv(sendbuf, local_A, root=0)

    # Рассылка вектора
    comm.Bcast(x, root=0)

    # Локальное умножение
    if local_rows > 0:
        local_b = np.dot(local_A, x)
    else:
        local_b = np.empty(0, dtype=np.float64)

    # Сбор результата через Gatherv
    if rank == 0:
        b = np.empty(M, dtype=np.float64)
        recvbuf = [b, rcounts, displs, MPI.DOUBLE]
    else:
        b = None
        recvbuf = None
    comm.Gatherv(local_b, recvbuf, root=0)

    return b


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    A, x = None, None

    if rank == 0:
        N, M = read_params()
        A = read_matrix(M=M, N=N)
        x = read_vector()

    comm.Barrier()
    start_time = MPI.Wtime()

    result = scatterv_mat_vec_mult(A, x, comm)

    end_time = MPI.Wtime()
    elapsed = comm.reduce(end_time - start_time, op=MPI.MAX, root=0)

    if rank == 0:
        np.savetxt("Results_parallel.dat", result, fmt="%.16e")
        print("Execution time: {:.9f} seconds".format(elapsed))


if __name__ == "__main__":
    main()