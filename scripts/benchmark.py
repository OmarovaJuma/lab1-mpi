"""Замеры производительности для ЛР №1. Матрица 200x100."""

import subprocess
import sys
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Корень проекта (на уровень выше scripts/)
ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"


def run_timed(cmd, repeats=5):
    """Запускает команду несколько раз, возвращает медианное время."""
    times = []
    for _ in range(repeats):
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=60,
            cwd=ROOT
        )
        for line in result.stdout.splitlines():
            if "Execution time:" in line or "Время выполнения:" in line:
                part = line.split(":")[-1].strip()
                t_str = part.split()[0]
                times.append(float(t_str))
                break
    if not times:
        print(f"Ошибка запуска: {cmd}", file=sys.stderr)
        print("stdout:", result.stdout, file=sys.stderr)
        print("stderr:", result.stderr, file=sys.stderr)
        return None
    times.sort()
    return times[len(times) // 2]


def main():
    # 1. Генерируем данные 200x100
    print("Генерация данных 200x100...")
    gen_script = ROOT / "scripts" / "generate_data.py"
    gen_code = gen_script.read_text(encoding="utf-8")
    gen_script.write_text(
        gen_code.replace("generate_test_data(5, 3, 42", "generate_test_data(200, 100, 42"),
        encoding="utf-8"
    )
    subprocess.run([sys.executable, str(gen_script)], cwd=ROOT, check=True)

    # 2. Замеры
    print("\n=== Замеры (медиана из 5 запусков) ===\n")

    t_seq = run_timed(f"{sys.executable} src/sequential.py")
    print(f"Последовательная: {t_seq:.6f} сек\n")

    rows = []
    for np in [1, 2, 4, 8]:
        t_sr = run_timed(f"mpirun --oversubscribe -np {np} {sys.executable} src/parallel_send_recv.py")
        t_sc = run_timed(f"mpirun --oversubscribe -np {np} {sys.executable} src/parallel_scatterv.py")

        speedup_sr = t_seq / t_sr if t_sr else 0
        speedup_sc = t_seq / t_sc if t_sc else 0

        rows.append({
            "processes": np,
            "sequential": t_seq,
            "send_recv": t_sr,
            "scatterv": t_sc,
            "speedup_sr": speedup_sr,
            "speedup_sc": speedup_sc,
        })

        print(f"{np} процессов: Send/Recv={t_sr:.6f}с  Scatterv={t_sc:.6f}с  "
              f"Speedup S/R={speedup_sr:.2f}  Speedup Sc={speedup_sc:.2f}")

    # 3. Сохраняем CSV
    REPORT_DIR.mkdir(exist_ok=True)
    csv_path = REPORT_DIR / "performance.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["processes", "sequential", "send_recv",
                                                "scatterv", "speedup_sr", "speedup_sc"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV сохранён: {csv_path}")

    # 4. Сохраняем JSON
    json_path = REPORT_DIR / "raw_timings.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"shape": [200, 100], "seed": 42, "repeats": 5, "rows": rows}, f, indent=2)
    print(f"JSON сохранён: {json_path}")

    # 5. Строим график
    draw_chart(rows)

    # 6. Возвращаем данные 5x3
    gen_script.write_text(gen_code, encoding="utf-8")
    subprocess.run([sys.executable, str(gen_script)], cwd=ROOT, check=True)
    print("Данные возвращены к 5x3.")


def draw_chart(rows):
    processes = [r["processes"] for r in rows]
    speedup_sr = [r["speedup_sr"] for r in rows]
    speedup_sc = [r["speedup_sc"] for r in rows]
    time_sr = [r["send_recv"] * 1e6 for r in rows]
    time_sc = [r["scatterv"] * 1e6 for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(processes, speedup_sr, "bo-", label="Send/Recv", linewidth=2, markersize=7)
    axes[0].plot(processes, speedup_sc, "rs-", label="Scatterv/Gatherv", linewidth=2, markersize=7)
    axes[0].plot(processes, processes, "g--", label="Идеальное", linewidth=1)
    axes[0].set_xlabel("Число процессов")
    axes[0].set_ylabel("Ускорение (Speedup)")
    axes[0].set_title("Ускорение относительно последовательной версии")
    axes[0].set_xticks(processes)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(processes, time_sr, "bo-", label="Send/Recv", linewidth=2, markersize=7)
    axes[1].plot(processes, time_sc, "rs-", label="Scatterv/Gatherv", linewidth=2, markersize=7)
    axes[1].set_xlabel("Число процессов")
    axes[1].set_ylabel("Время, мкс")
    axes[1].set_title("Время выполнения")
    axes[1].set_xticks(processes)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.suptitle("Умножение матрицы 200×100 на вектор", fontsize=13)
    fig.tight_layout()

    plot_path = REPORT_DIR / "speedup.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"График сохранён: {plot_path}")


if __name__ == "__main__":
    main()