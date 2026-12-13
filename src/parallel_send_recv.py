"""
Параллельное умножение матрицы на вектор через Send/Recv.
Студентка: Omarova Juma
"""

import time
import numpy as np
from mpi4py import MPI

from sequential import read_params, read_matrix, read_vector
from mpi_common import auxiliary_arrays_determination


def parallel_mat_vec_mult(A, x, comm):
    """Параллельное умножение: ручная рассылка через Send/Recv."""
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

    # Выделяем память только если есть строки
    if local_rows > 0:
        local_A = np.empty((local_rows, N), dtype=np.float64)
    else:
        local_A = None

    if rank != 0:
        x = np.empty(N, dtype=np.float64)

    # Рассылка частей матрицы
    if rank == 0:
        if local_rows > 0:
            local_A[:] = A[:int(rcounts[0])]
        for dest in range(1, size):
            cnt = int(rcounts[dest])
            if cnt > 0:
                start = int(displs[dest])
                end = start + cnt
                comm.Send(A[start:end].flatten(), dest=dest, tag=10)
    else:
        if local_rows > 0:
            received = np.empty(local_rows * N, dtype=np.float64)
            comm.Recv(received, source=0, tag=10)
            local_A = received.reshape(local_rows, N)

    # Рассылка вектора всем процессам
    comm.Bcast(x, root=0)

    # Локальное умножение
    if local_rows > 0:
        local_b = np.dot(local_A, x)
    else:
        local_b = np.empty(0, dtype=np.float64)

    # Сбор результата
    if rank == 0:
        b = np.empty(M, dtype=np.float64)
        if local_rows > 0:
            b[:int(rcounts[0])] = local_b
        for source in range(1, size):
            cnt = int(rcounts[source])
            if cnt > 0:
                start = int(displs[source])
                end = start + cnt
                recv_buf = np.empty(cnt, dtype=np.float64)
                comm.Recv(recv_buf, source=source, tag=20)
                b[start:end] = recv_buf
        return b
    else:
        if local_rows > 0:
            comm.Send(local_b, dest=0, tag=20)
        return None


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

    result = parallel_mat_vec_mult(A, x, comm)

    end_time = MPI.Wtime()
    elapsed = comm.reduce(end_time - start_time, op=MPI.MAX, root=0)

    if rank == 0:
        np.savetxt("Results_parallel.dat", result, fmt="%.16e")
        print("Execution time: {:.9f} seconds".format(elapsed))


if __name__ == "__main__":
    main()