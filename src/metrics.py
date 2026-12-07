
"""
Модуль расчёта метрик качества прогнозирования.

Автор: Полыця Т. Е.
Тема ВКР: Разработка интеллектуальной системы
прогнозирования цен на недвижимость.
"""

import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)


def calculate_accuracy_at_threshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.15
) -> float:
    """
    Рассчитывает долю прогнозов,
    относительная ошибка которых не превышает
    заданного порогового значения.
    """

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if np.any(y_true <= 0):
        raise ValueError(
            "Фактические цены должны быть положительными."
        )

    relative_errors = (
        np.abs(y_true - y_pred) / y_true
    )

    accuracy = np.mean(
        relative_errors <= threshold
    )

    return float(accuracy * 100)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> dict:
    """Рассчитывает основные метрики регрессии."""

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if y_true.shape != y_pred.shape:
        raise ValueError(
            "Размерности фактических и прогнозных "
            "значений не совпадают."
        )

    if not np.all(np.isfinite(y_pred)):
        raise ValueError(
            "Прогноз содержит некорректные значения."
        )

    return {
        "MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),

        "MAPE": float(
            mean_absolute_percentage_error(
                y_true, y_pred
            ) * 100
        ),

        "R2": float(
            r2_score(y_true, y_pred)
        ),

        "Acc@10": calculate_accuracy_at_threshold(
            y_true, y_pred, 0.10
        ),

        "Acc@15": calculate_accuracy_at_threshold(
            y_true, y_pred, 0.15
        ),

        "Acc@20": calculate_accuracy_at_threshold(
            y_true, y_pred, 0.20
        )
    }


def print_metrics(
    model_name: str,
    metrics: dict
) -> None:
    """Выводит результаты оценки модели."""

    print(f"\nРезультаты модели: {model_name}")
    print("-" * 50)

    for name, value in metrics.items():

        if name in ["MAE", "RMSE"]:
            print(f"{name}: {value:,.2f} руб.")

        elif name == "R2":
            print(f"{name}: {value:.4f}")

        else:
            print(f"{name}: {value:.2f}%")


def main() -> None:
    """Проверяет корректность расчёта метрик."""

    y_true = np.array([
        5_000_000,
        10_000_000,
        20_000_000
    ])

    y_pred = np.array([
        5_500_000,
        9_000_000,
        23_000_000
    ])

    metrics = calculate_metrics(y_true, y_pred)

    assert np.isclose(metrics["MAPE"], 35 / 3)
    assert np.isclose(metrics["Acc@15"], 100)
    assert np.isclose(metrics["MAE"], 1_500_000)

    print_metrics("Проверочный пример", metrics)
    print("\nПроверка метрик пройдена.")


if __name__ == "__main__":
    main()
