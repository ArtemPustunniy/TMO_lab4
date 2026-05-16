
import csv
import math
from dataclasses import dataclass, field
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


# =========================================
# Параметры экспериментов
# =========================================
BASE_LAMBDA_HIGH = 3.0   # λ1
BASE_LAMBDA_LOW = 5.0    # λ2
MU_VALUE = 10.0          # μ

SIMULATION_TIME = 1000.0
REPLICATIONS = 20
SEED = 42

# Коэффициент старения для динамического приоритета:
# приоритет_эффективный = base_priority + AGING_RATE * время_ожидания
# Для класса 1: base_priority = 1.0 (высокий), для класса 2: base_priority = 0.0 (низкий)
AGING_RATE = 0.5  # скорость роста приоритета с ожиданием (заявки класса 2 "догоняют" класс 1)

# Серии экспериментов
LAMBDA_HIGH_VALUES = [1.0, 2.0, 3.0, 4.0]
LAMBDA_LOW_VALUES = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

OUTPUT_DIR = Path("lab4_dynamic_priority_output")
OUTPUT_README = OUTPUT_DIR / "README.md"
BASE_RESULTS_CSV = OUTPUT_DIR / "base_case_results.csv"
HIGH_SWEEP_CSV = OUTPUT_DIR / "lambda_high_sweep.csv"
LOW_SWEEP_CSV = OUTPUT_DIR / "lambda_low_sweep.csv"

PLOT_WAIT_VS_LAMBDA_HIGH = OUTPUT_DIR / "waiting_time_vs_lambda_high.png"
PLOT_WAIT_VS_LAMBDA_LOW = OUTPUT_DIR / "waiting_time_vs_lambda_low.png"


@dataclass
class Job:
    """Заявка в системе с динамическим приоритетом."""
    cls: int            # 1 = высокий базовый приоритет, 2 = низкий базовый приоритет
    arrival_time: float
    remaining_service: float
    total_wait: float = 0.0
    queue_enter_time: float = 0.0   # момент последнего входа в очередь

    def effective_priority(self, current_time: float) -> float:
        """
        Динамический (aging) приоритет.
        Класс 1: база 1.0, класс 2: база 0.0.
        С каждой единицей ожидания приоритет растёт на AGING_RATE.
        Это обеспечивает, что долго ожидающая заявка класса 2
        в конечном счёте обгоняет свежеприбывшую заявку класса 1.
        """
        base = 1.0 if self.cls == 1 else 0.0
        wait_so_far = current_time - self.queue_enter_time
        return base + AGING_RATE * wait_so_far


@dataclass
class SimMetrics:
    total_high: float
    total_low: float
    served_high: float
    served_low: float

    p_wait_high: float
    p_wait_low: float

    wq_high: float
    wq_low: float

    ws_high: float
    ws_low: float

    load_factor: float
    mean_number_system: float
    mean_number_high: float
    mean_number_low: float


def fmt_value(value: float, digits: int = 4) -> str:
    if isinstance(value, (float, np.floating)) and math.isinf(value):
        return "∞"
    if isinstance(value, (float, np.floating)) and math.isnan(value):
        return "—"
    return f"{value:.{digits}f}"


def theoretical_metrics_dynamic(lambda_high: float, lambda_low: float, mu: float) -> Dict[str, float]:
    """
    Приближённые теоретические характеристики M/M/1 с динамическим приоритетом (aging).

    При динамическом приоритете строгих замкнутых формул для произвольного AGING_RATE
    не существует. Используем оценку через non-preemptive absolute priority (HOL)
    как верхнюю границу для класса 1 и нижнюю для класса 2:

    Non-preemptive (HOL):
      w0 = ρ / (μ * (1 - ρ))   — среднее остаточное время обслуживания заявки в системе
      Wq1 = w0 / (1 - ρ1)
      Wq2 = w0 / ((1 - ρ1) * (1 - ρ1 - ρ2))

    При старении динамический приоритет сглаживает разницу между классами:
    - Wq1 будет немного выше, чем в non-preemptive (заявки класса 1 иногда ждут «подросшие» класса 2)
    - Wq2 будет ниже, чем в non-preemptive (класс 2 в итоге не бесконечно долго ждёт)

    Теоретические формулы используются как справочные (HOL).
    """
    if lambda_high <= 0 or lambda_low <= 0 or mu <= 0:
        raise ValueError("lambda_high, lambda_low и mu должны быть > 0")

    rho_high = lambda_high / mu
    rho_low = lambda_low / mu
    rho = rho_high + rho_low

    if rho >= 1.0:
        return {
            "rho_high": rho_high,
            "rho_low": rho_low,
            "rho": rho,
            "wq_high": float("inf"),
            "wq_low": float("inf"),
            "ws_high": float("inf"),
            "ws_low": float("inf"),
            "p_wait_high": min(1.0, rho),
            "p_wait_low": min(1.0, rho),
            "mean_number_system": float("inf"),
            "mean_number_high": float("inf"),
            "mean_number_low": float("inf"),
            "load_factor": 1.0,
        }

    # Среднее остаточное время обслуживания (для M/M/1 это ρ/μ / (1-ρ) -- через PASTA)
    # Используем классическую формулу HOL (Head-Of-Line, non-preemptive)
    w0 = rho / (mu * (1.0 - rho))

    sigma1 = 1.0 - rho_high
    sigma2 = 1.0 - rho_high - rho_low  # = 1 - rho

    wq_high_hol = w0 / sigma1
    wq_low_hol = w0 / (sigma1 * sigma2)

    ws_high = wq_high_hol + 1.0 / mu
    ws_low = wq_low_hol + 1.0 / mu

    p_wait_high = rho          # вероятность застать занятый сервер (оба класса)
    p_wait_low = rho

    mean_number_high = lambda_high * ws_high
    mean_number_low = lambda_low * ws_low
    mean_number_system = mean_number_high + mean_number_low

    return {
        "rho_high": rho_high,
        "rho_low": rho_low,
        "rho": rho,
        "wq_high": wq_high_hol,
        "wq_low": wq_low_hol,
        "ws_high": ws_high,
        "ws_low": ws_low,
        "p_wait_high": p_wait_high,
        "p_wait_low": p_wait_low,
        "mean_number_system": mean_number_system,
        "mean_number_high": mean_number_high,
        "mean_number_low": mean_number_low,
        "load_factor": rho,
    }


def simulate_dynamic_priority_mm1(
    lambda_high: float,
    lambda_low: float,
    mu: float,
    simulation_time: float,
    rng: np.random.Generator,
    aging_rate: float = AGING_RATE,
) -> SimMetrics:
    """
    Дискретно-событийная имитация M/M/1 с двумя классами заявок и
    ДИНАМИЧЕСКИМ (aging) приоритетом без прерывания обслуживания (non-preemptive).

    Механизм:
    - Приоритет заявки = base_priority + aging_rate * время_ожидания_в_очереди
      Класс 1: base = 1.0, Класс 2: base = 0.0
    - Прерывания отсутствуют: начатое обслуживание всегда доводится до конца.
    - При освобождении сервера из объединённой очереди выбирается заявка
      с максимальным текущим эффективным приоритетом.
    - Таким образом, заявка класса 2, долго ожидающая в очереди, в итоге
      получает приоритет выше, чем только что прибывшая заявка класса 1.

    Ключевое отличие от абсолютного приоритета:
    1. НЕТ прерывания: если сервер занят классом 2, класс 1 встаёт в очередь.
    2. Выбор следующей заявки — по максимальному динамическому приоритету,
       а не по классу.

    Замечание: симуляция будет работать несколько дольше, чем с абсолютным
    приоритетом, поскольку при каждом завершении обслуживания необходимо
    пересчитать приоритеты всех заявок в очереди (O(N)).
    """
    if lambda_high <= 0 or lambda_low <= 0 or mu <= 0 or simulation_time <= 0:
        raise ValueError("Все параметры моделирования должны быть > 0")

    current_time = 0.0

    next_high_arrival = float(rng.exponential(1.0 / lambda_high))
    next_low_arrival = float(rng.exponential(1.0 / lambda_low))
    next_departure = float("inf")

    current_job: Optional[Job] = None
    # Единая очередь — при выборе следующей заявки сортируем по эффективному приоритету
    queue: List[Job] = []

    total_high = 0
    total_low = 0
    served_high = 0
    served_low = 0

    total_wait_high = 0.0
    total_wait_low = 0.0
    total_system_high = 0.0
    total_system_low = 0.0

    waited_high = 0
    waited_low = 0

    area_system = 0.0
    busy_area = 0.0

    def update_time_areas(new_time: float) -> None:
        nonlocal current_time, area_system, busy_area

        start = min(current_time, simulation_time)
        end = min(new_time, simulation_time)
        if end > start:
            dt = end - start
            jobs_in_system = len(queue) + (1 if current_job is not None else 0)
            area_system += jobs_in_system * dt
            if current_job is not None:
                busy_area += dt
        current_time = new_time

    def pick_next_from_queue(now: float) -> Optional[Job]:
        """Выбрать из очереди заявку с наибольшим эффективным приоритетом."""
        if not queue:
            return None
        # Выбираем индекс максимума
        best_idx = max(range(len(queue)), key=lambda i: queue[i].effective_priority(now))
        return queue.pop(best_idx)

    def start_service(job: Job, now: float) -> Tuple[Job, float]:
        job.total_wait += now - job.queue_enter_time
        departure_time = now + job.remaining_service
        return job, departure_time

    while (
        next_high_arrival <= simulation_time
        or next_low_arrival <= simulation_time
        or current_job is not None
        or queue
    ):
        effective_high_arrival = next_high_arrival if next_high_arrival <= simulation_time else float("inf")
        effective_low_arrival = next_low_arrival if next_low_arrival <= simulation_time else float("inf")

        next_event_time = min(effective_high_arrival, effective_low_arrival, next_departure)
        if math.isinf(next_event_time):
            break

        update_time_areas(next_event_time)

        # 1) Завершение обслуживания
        if next_departure <= effective_high_arrival and next_departure <= effective_low_arrival:
            finished = current_job
            current_job = None
            next_departure = float("inf")

            if finished is None:
                raise RuntimeError("Логическая ошибка: завершение обслуживания без текущей заявки")

            if finished.cls == 1:
                served_high += 1
                total_wait_high += finished.total_wait
                total_system_high += current_time - finished.arrival_time
                if finished.total_wait > 1e-12:
                    waited_high += 1
            else:
                served_low += 1
                total_wait_low += finished.total_wait
                total_system_low += current_time - finished.arrival_time
                if finished.total_wait > 1e-12:
                    waited_low += 1

            # Выбираем следующую заявку по динамическому приоритету
            next_job = pick_next_from_queue(current_time)
            if next_job is not None:
                current_job, next_departure = start_service(next_job, current_time)

        # 2) Приход высокоприоритетной заявки
        elif effective_high_arrival <= effective_low_arrival:
            total_high += 1
            new_job = Job(
                cls=1,
                arrival_time=current_time,
                remaining_service=float(rng.exponential(1.0 / mu)),
                total_wait=0.0,
                queue_enter_time=current_time,
            )

            if current_job is None:
                # Сервер свободен — сразу в обслуживание
                current_job, next_departure = start_service(new_job, current_time)
            else:
                # Сервер занят — БЕЗ прерывания встаём в очередь
                # (ключевое отличие от абсолютного приоритета)
                queue.append(new_job)

            next_high_arrival += float(rng.exponential(1.0 / lambda_high))

        # 3) Приход низкоприоритетной заявки
        else:
            total_low += 1
            new_job = Job(
                cls=2,
                arrival_time=current_time,
                remaining_service=float(rng.exponential(1.0 / mu)),
                total_wait=0.0,
                queue_enter_time=current_time,
            )

            if current_job is None:
                current_job, next_departure = start_service(new_job, current_time)
            else:
                queue.append(new_job)

            next_low_arrival += float(rng.exponential(1.0 / lambda_low))

    p_wait_high = waited_high / served_high if served_high else 0.0
    p_wait_low = waited_low / served_low if served_low else 0.0

    wq_high = total_wait_high / served_high if served_high else 0.0
    wq_low = total_wait_low / served_low if served_low else 0.0

    ws_high = total_system_high / served_high if served_high else 0.0
    ws_low = total_system_low / served_low if served_low else 0.0

    mean_number_system = area_system / simulation_time
    load_factor = busy_area / simulation_time

    mean_number_high = lambda_high * ws_high
    mean_number_low = lambda_low * ws_low

    return SimMetrics(
        total_high=float(total_high),
        total_low=float(total_low),
        served_high=float(served_high),
        served_low=float(served_low),
        p_wait_high=p_wait_high,
        p_wait_low=p_wait_low,
        wq_high=wq_high,
        wq_low=wq_low,
        ws_high=ws_high,
        ws_low=ws_low,
        load_factor=load_factor,
        mean_number_system=mean_number_system,
        mean_number_high=mean_number_high,
        mean_number_low=mean_number_low,
    )


def average_metrics(metrics_list: List[SimMetrics]) -> Dict[str, float]:
    return {
        field: float(np.mean([getattr(item, field) for item in metrics_list]))
        for field in SimMetrics.__dataclass_fields__
    }


def run_replicated_experiment(
    lambda_high: float,
    lambda_low: float,
    mu: float,
    simulation_time: float,
    replications: int,
    rng_master: np.random.Generator,
) -> Dict[str, float]:
    samples: List[SimMetrics] = []

    for _ in range(replications):
        local_seed = int(rng_master.integers(0, 1_000_000_000))
        rng = np.random.default_rng(local_seed)
        samples.append(
            simulate_dynamic_priority_mm1(
                lambda_high=lambda_high,
                lambda_low=lambda_low,
                mu=mu,
                simulation_time=simulation_time,
                rng=rng,
            )
        )

    experimental = average_metrics(samples)
    theoretical = theoretical_metrics_dynamic(lambda_high, lambda_low, mu)

    return {
        "lambda_high": lambda_high,
        "lambda_low": lambda_low,
        "mu": mu,
        "replications": float(replications),
        "aging_rate": float(AGING_RATE),

        "rho": theoretical["rho"],
        "rho_high": theoretical["rho_high"],
        "rho_low": theoretical["rho_low"],

        "exp_total_high": experimental["total_high"],
        "exp_total_low": experimental["total_low"],
        "exp_served_high": experimental["served_high"],
        "exp_served_low": experimental["served_low"],

        "exp_p_wait_high": experimental["p_wait_high"],
        "theory_p_wait_high": theoretical["p_wait_high"],
        "exp_p_wait_low": experimental["p_wait_low"],
        "theory_p_wait_low": theoretical["p_wait_low"],

        "exp_wq_high": experimental["wq_high"],
        "theory_wq_high": theoretical["wq_high"],
        "exp_wq_low": experimental["wq_low"],
        "theory_wq_low": theoretical["wq_low"],

        "exp_ws_high": experimental["ws_high"],
        "theory_ws_high": theoretical["ws_high"],
        "exp_ws_low": experimental["ws_low"],
        "theory_ws_low": theoretical["ws_low"],

        "exp_mean_number_system": experimental["mean_number_system"],
        "theory_mean_number_system": theoretical["mean_number_system"],

        "exp_mean_number_high": experimental["mean_number_high"],
        "theory_mean_number_high": theoretical["mean_number_high"],
        "exp_mean_number_low": experimental["mean_number_low"],
        "theory_mean_number_low": theoretical["mean_number_low"],

        "exp_load_factor": experimental["load_factor"],
        "theory_load_factor": theoretical["load_factor"],
    }


def run_lambda_high_series() -> List[Dict[str, float]]:
    rng_master = np.random.default_rng(SEED)
    rows: List[Dict[str, float]] = []
    for lambda_high in LAMBDA_HIGH_VALUES:
        rows.append(
            run_replicated_experiment(
                lambda_high=lambda_high,
                lambda_low=BASE_LAMBDA_LOW,
                mu=MU_VALUE,
                simulation_time=SIMULATION_TIME,
                replications=REPLICATIONS,
                rng_master=rng_master,
            )
        )
    return rows


def run_lambda_low_series() -> List[Dict[str, float]]:
    rng_master = np.random.default_rng(SEED + 1)
    rows: List[Dict[str, float]] = []
    for lambda_low in LAMBDA_LOW_VALUES:
        rows.append(
            run_replicated_experiment(
                lambda_high=BASE_LAMBDA_HIGH,
                lambda_low=lambda_low,
                mu=MU_VALUE,
                simulation_time=SIMULATION_TIME,
                replications=REPLICATIONS,
                rng_master=rng_master,
            )
        )
    return rows


def save_csv(rows: List[Dict[str, float]], filename: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def make_waiting_plot(
    x_values: List[float],
    exp_high_values: List[float],
    theory_high_values: List[float],
    exp_low_values: List[float],
    theory_low_values: List[float],
    x_label: str,
    title: str,
    filename: Path,
) -> None:
    plt.figure(figsize=(10, 6))
    plt.plot(x_values, exp_high_values, marker="o", label="Высокий приоритет (эксп.)")
    plt.plot(x_values, theory_high_values, linestyle="--", marker="s", label="Высокий приоритет (HOL теор.)")
    plt.plot(x_values, exp_low_values, marker="o", label="Низкий приоритет (эксп.)")
    plt.plot(x_values, theory_low_values, linestyle="--", marker="s", label="Низкий приоритет (HOL теор.)")
    plt.xlabel(x_label)
    plt.ylabel("Среднее время ожидания Wq")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def rows_to_markdown(
    rows: List[Dict[str, float]],
    columns: List[Tuple[str, str, int]],
    integer_columns: Tuple[str, ...] = (),
) -> str:
    header = "| " + " | ".join(title for title, _, _ in columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body_lines = []

    for row in rows:
        values = []
        for _, key, digits in columns:
            value = row[key]
            if key in integer_columns:
                values.append(str(int(round(value))))
            else:
                values.append(fmt_value(value, digits))
        body_lines.append("| " + " | ".join(values) + " |")

    return "\n".join([header, divider] + body_lines)


def build_readme(
    base_row: Dict[str, float],
    high_rows: List[Dict[str, float]],
    low_rows: List[Dict[str, float]],
) -> str:
    base_table = rows_to_markdown(
        [base_row],
        [
            ("λ1", "lambda_high", 1),
            ("λ2", "lambda_low", 1),
            ("μ", "mu", 1),
            ("ρ", "rho", 4),
            ("Pwait1 (эксп.)", "exp_p_wait_high", 4),
            ("Pwait1 (теор.)", "theory_p_wait_high", 4),
            ("Wq1 (эксп.)", "exp_wq_high", 4),
            ("Wq1 (HOL теор.)", "theory_wq_high", 4),
            ("Ws1 (эксп.)", "exp_ws_high", 4),
            ("Ws1 (HOL теор.)", "theory_ws_high", 4),
            ("Pwait2 (эксп.)", "exp_p_wait_low", 4),
            ("Pwait2 (теор.)", "theory_p_wait_low", 4),
            ("Wq2 (эксп.)", "exp_wq_low", 4),
            ("Wq2 (HOL теор.)", "theory_wq_low", 4),
            ("Ws2 (эксп.)", "exp_ws_low", 4),
            ("Ws2 (HOL теор.)", "theory_ws_low", 4),
            ("L (эксп.)", "exp_mean_number_system", 4),
            ("L (теор.)", "theory_mean_number_system", 4),
            ("Загрузка (эксп.)", "exp_load_factor", 4),
            ("Загрузка (теор.)", "theory_load_factor", 4),
        ],
    )

    high_table = rows_to_markdown(
        high_rows,
        [
            ("λ1", "lambda_high", 1),
            ("ρ", "rho", 4),
            ("Wq1 (эксп.)", "exp_wq_high", 4),
            ("Wq1 (HOL теор.)", "theory_wq_high", 4),
            ("Wq2 (эксп.)", "exp_wq_low", 4),
            ("Wq2 (HOL теор.)", "theory_wq_low", 4),
            ("Ws1 (эксп.)", "exp_ws_high", 4),
            ("Ws1 (HOL теор.)", "theory_ws_high", 4),
            ("Ws2 (эксп.)", "exp_ws_low", 4),
            ("Ws2 (HOL теор.)", "theory_ws_low", 4),
        ],
    )

    low_table = rows_to_markdown(
        low_rows,
        [
            ("λ2", "lambda_low", 1),
            ("ρ", "rho", 4),
            ("Wq1 (эксп.)", "exp_wq_high", 4),
            ("Wq1 (HOL теор.)", "theory_wq_high", 4),
            ("Wq2 (эксп.)", "exp_wq_low", 4),
            ("Wq2 (HOL теор.)", "theory_wq_low", 4),
            ("Ws1 (эксп.)", "exp_ws_high", 4),
            ("Ws1 (HOL теор.)", "theory_ws_high", 4),
            ("Ws2 (эксп.)", "exp_ws_low", 4),
            ("Ws2 (HOL теор.)", "theory_ws_low", 4),
        ],
    )

    return f"""# Практическая работа №4 (динамический приоритет)
## Анализ системы с динамическим (aging) приоритетом

## 1. Цель работы
Исследовать характеристики системы массового обслуживания с двумя классами заявок
при использовании **динамического приоритета** (метод aging / старение).

## 2. Исходные данные
Базовый сценарий:
- интенсивность высокоприоритетного потока: `λ1 = {BASE_LAMBDA_HIGH}` заявок/час;
- интенсивность низкоприоритетного потока: `λ2 = {BASE_LAMBDA_LOW}` заявок/час;
- интенсивность обслуживания: `μ = {MU_VALUE}` заявок/час;
- коэффициент старения: `aging_rate = {AGING_RATE}`;
- время моделирования одного прогона: `T = {SIMULATION_TIME}`;
- число независимых прогонов: `{REPLICATIONS}`.

## 3. Описание модели — динамический приоритет

В работе используется **динамический приоритет с эффектом старения** (*aging priority*):

- Каждой заявке при входе в очередь назначается базовый приоритет:
  - Класс 1 (высокоприоритетные): `base = 1.0`
  - Класс 2 (низкоприоритетные): `base = 0.0`
- Эффективный приоритет растёт со временем ожидания:
  ```
  P_eff(t) = base + aging_rate * (t - t_queue_enter)
  ```
- При освобождении сервера из очереди выбирается заявка с **максимальным текущим** `P_eff`.
- **Прерывания отсутствуют** (non-preemptive): начатое обслуживание завершается без вытеснения.

### Отличие от абсолютного (статического) приоритета
| Свойство | Абсолютный (preemptive) | Динамический (aging) |
|---|---|---|
| Вытеснение | Да: класс 1 прерывает класс 2 | Нет: обслуживание не прерывается |
| Приоритет | Фиксированный (статический) | Растёт с ожиданием |
| Класс 2 голодает | Возможно при высокой λ1 | Нет: старение гарантирует обслуживание |
| Время имитации | Быстрее (O(1) выбор из двух очередей) | Немного дольше (O(N) поиск максимума) |

## 4. Теоретические формулы (справочные, HOL non-preemptive)
Для динамического приоритета строгих замкнутых формул при произвольном aging_rate нет.
В качестве справочных используются формулы для **non-preemptive** (Head-Of-Line):

```text
w0 = ρ / (μ * (1 - ρ))
Wq1_hol = w0 / (1 - ρ1)
Wq2_hol = w0 / ((1 - ρ1) * (1 - ρ))
```

При малом `aging_rate` реальные значения стремятся к HOL; при большом — к M/M/1 FCFS.

## 5. Алгоритм имитационного моделирования
При поступлении заявки:
- если сервер свободен — сразу в обслуживание;
- иначе — в единую очередь (фиксируется время входа в очередь).

При освобождении сервера:
- перебираем все заявки в очереди, вычисляем `P_eff(t_now)`;
- выбираем заявку с максимальным `P_eff`.

## 6. Результаты для базового сценария
Файл с таблицей: [`{BASE_RESULTS_CSV.name}`]({BASE_RESULTS_CSV.name})

{base_table}

## 7. Серия экспериментов по λ1
Файл с таблицей: [`{HIGH_SWEEP_CSV.name}`]({HIGH_SWEEP_CSV.name})

{high_table}

График зависимости среднего времени ожидания от `λ1`:

![waiting_time_vs_lambda_high]({PLOT_WAIT_VS_LAMBDA_HIGH.name})

## 8. Серия экспериментов по λ2
Файл с таблицей: [`{LOW_SWEEP_CSV.name}`]({LOW_SWEEP_CSV.name})

{low_table}

График зависимости среднего времени ожидания от `λ2`:

![waiting_time_vs_lambda_low]({PLOT_WAIT_VS_LAMBDA_LOW.name})

## 9. Анализ результатов
1. Класс 1 по-прежнему обслуживается быстрее класса 2, но разрыв меньше, чем при абсолютном приоритете — отсутствие прерываний означает, что класс 1 иногда ждёт завершения обслуживания класса 2.
2. Класс 2 не испытывает «голодания»: благодаря старению заявки класса 2 рано или поздно обгоняют по приоритету свежеприбывшие заявки класса 1.
3. Время ожидания класса 2 при динамическом приоритете ниже, чем при абсолютном (нет прерываний — нет «лишнего» времени ожидания из-за вытеснений).
4. Время ожидания класса 1 несколько выше, чем при абсолютном приоритете — он «платит» за справедливость.

## 10. Выводы
Динамический приоритет с aging обеспечивает баланс между:
- обслуживанием VIP-заявок в первую очередь (за счёт более высокого base);
- защитой обычных заявок от неограниченного голодания (за счёт старения).
Параметр `aging_rate` позволяет плавно настраивать компромисс: чем выше — тем ближе к FCFS.

## 11. Запуск программы
```bash
python lab4_dynamic_priority_system.py
```

После запуска автоматически создаются:
- `{OUTPUT_DIR.name}/base_case_results.csv`
- `{OUTPUT_DIR.name}/lambda_high_sweep.csv`
- `{OUTPUT_DIR.name}/lambda_low_sweep.csv`
- `{OUTPUT_DIR.name}/waiting_time_vs_lambda_high.png`
- `{OUTPUT_DIR.name}/waiting_time_vs_lambda_low.png`
- `{OUTPUT_DIR.name}/README.md`
"""


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Динамический приоритет (aging_rate={AGING_RATE}), non-preemptive")
    print(f"λ1={BASE_LAMBDA_HIGH}, λ2={BASE_LAMBDA_LOW}, μ={MU_VALUE}")
    print(f"ρ = {(BASE_LAMBDA_HIGH + BASE_LAMBDA_LOW) / MU_VALUE:.3f}")
    print()

    rng_master = np.random.default_rng(SEED + 100)
    base_row = run_replicated_experiment(
        lambda_high=BASE_LAMBDA_HIGH,
        lambda_low=BASE_LAMBDA_LOW,
        mu=MU_VALUE,
        simulation_time=SIMULATION_TIME,
        replications=REPLICATIONS,
        rng_master=rng_master,
    )
    save_csv([base_row], BASE_RESULTS_CSV)

    print("Базовый сценарий:")
    print(f"  Wq1 эксп = {base_row['exp_wq_high']:.4f}  |  HOL теор = {base_row['theory_wq_high']:.4f}")
    print(f"  Wq2 эксп = {base_row['exp_wq_low']:.4f}  |  HOL теор = {base_row['theory_wq_low']:.4f}")
    print(f"  Загрузка эксп = {base_row['exp_load_factor']:.4f}  |  теор = {base_row['theory_load_factor']:.4f}")
    print()

    high_rows = run_lambda_high_series()
    low_rows = run_lambda_low_series()

    save_csv(high_rows, HIGH_SWEEP_CSV)
    save_csv(low_rows, LOW_SWEEP_CSV)

    make_waiting_plot(
        x_values=[row["lambda_high"] for row in high_rows],
        exp_high_values=[row["exp_wq_high"] for row in high_rows],
        theory_high_values=[row["theory_wq_high"] for row in high_rows],
        exp_low_values=[row["exp_wq_low"] for row in high_rows],
        theory_low_values=[row["theory_wq_low"] for row in high_rows],
        x_label="Интенсивность входящего потока высокого приоритета λ1",
        title=f"Динам. приоритет: Wq от λ1 при λ2={BASE_LAMBDA_LOW}, μ={MU_VALUE}",
        filename=PLOT_WAIT_VS_LAMBDA_HIGH,
    )

    make_waiting_plot(
        x_values=[row["lambda_low"] for row in low_rows],
        exp_high_values=[row["exp_wq_high"] for row in low_rows],
        theory_high_values=[row["theory_wq_high"] for row in low_rows],
        exp_low_values=[row["exp_wq_low"] for row in low_rows],
        theory_low_values=[row["theory_wq_low"] for row in low_rows],
        x_label="Интенсивность входящего потока низкого приоритета λ2",
        title=f"Динам. приоритет: Wq от λ2 при λ1={BASE_LAMBDA_HIGH}, μ={MU_VALUE}",
        filename=PLOT_WAIT_VS_LAMBDA_LOW,
    )

    OUTPUT_README.write_text(
        build_readme(base_row=base_row, high_rows=high_rows, low_rows=low_rows),
        encoding="utf-8",
    )

    print("Файлы успешно созданы:")
    for filename in [
        BASE_RESULTS_CSV,
        HIGH_SWEEP_CSV,
        LOW_SWEEP_CSV,
        PLOT_WAIT_VS_LAMBDA_HIGH,
        PLOT_WAIT_VS_LAMBDA_LOW,
        OUTPUT_README,
    ]:
        print(f" - {filename}")


if __name__ == "__main__":
    main()
