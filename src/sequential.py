"""
Лабораторная работа №1.
Последовательная версия: умножение матрицы на вектор.
Студентка: Omarova Juma
"""

import time
from pathlib import Path

import numpy as np


def get_data_path(filename):
    """Возвращает абсолютный путь к файлу данных."""
    path = Path(filename)
    if not path.exists() and not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    return path


def read_params(filename="data/in.dat"):
    """Читает размеры матрицы из in.dat. Возвращает (N, M)."""
    content = get_data_path(filename).read_text(encoding="utf-8")
    values = content.split()
    if len(values) != 2:
        raise ValueError("Файл должен содержать ровно 2 числа")
    N, M = int(values[0]), int(values[1])
    if N <= 0 or M <= 0:
        raise ValueError("Размеры должны быть положительными")
    return N, M


def read_matrix(filename="data/AData.dat", M=None, N=None):
    """Загружает матрицу A размера M×N из файла."""
    if M is None or N is None:
        raise ValueError("Необходимо задать M и N")
    flat = np.loadtxt(get_data_path(filename), dtype=np.float64).reshape(-1)
    if flat.size != M * N:
        raise ValueError("Количество элементов матрицы не совпадает с M*N")
    return flat.reshape(M, N)


def read_vector(filename="data/xData.dat"):
    """Загружает вектор x длины N из файла."""
    return np.loadtxt(get_data_path(filename), dtype=np.float64).reshape(-1)


def read_input():
    """Считывает все входные данные. Возвращает (A, x)."""
    N, M = read_params()
    A = read_matrix(M=M, N=N)
    x = read_vector()
    if x.size != N:
        raise ValueError("Длина вектора не совпадает с N")
    return A, x


def sequential_mat_vec_mult(A, x):
    """Последовательное умножение матрицы A на вектор x."""
    M, N = A.shape
    if x.shape != (N,):
        raise ValueError("Размер вектора не совпадает с матрицей")
    b = np.zeros(M, dtype=np.float64)
    for row in range(M):
        acc = 0.0
        for col in range(N):
            acc += A[row, col] * x[col]
        b[row] = acc
    return b


def main():
    """Точка входа в программу."""
    print("Запуск последовательной версии...")
    A, x = read_input()
    print("Матрица A: {}x{}, вектор x: длина {}".format(A.shape[0], A.shape[1], x.size))

    start = time.perf_counter()
    result = sequential_mat_vec_mult(A, x)
    end = time.perf_counter()

    np.savetxt("Results_sequential.dat", result, fmt="%.16e")
    print("Время выполнения: {:.9f} сек".format(end - start))


if __name__ == "__main__":
    main()