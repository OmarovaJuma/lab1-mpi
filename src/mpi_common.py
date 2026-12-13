"""Вспомогательные функции для MPI-версий."""

import numpy as np


def auxiliary_arrays_determination(M, numprocs):
    """
    Расчёт rcounts и displs для разбиения строк матрицы
    между numprocs процессами.
    """
    if M < 0 or numprocs <= 0:
        raise ValueError("M >= 0, numprocs > 0")
    base, rem = divmod(M, numprocs)
    rcounts = np.full(numprocs, base, dtype=np.int32)
    rcounts[:rem] += 1
    displs = np.zeros(numprocs, dtype=np.int32)
    for i in range(1, numprocs):
        displs[i] = displs[i - 1] + rcounts[i - 1]
    return rcounts, displs