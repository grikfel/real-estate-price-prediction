
"""
Модуль формирования и оптимизации взвешенного
ансамбля моделей прогнозирования недвижимости.

Тема ВКР:
Разработка интеллектуальной системы прогнозирования
цен на недвижимость.

Автор: Полыця Т. Е.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from metrics import (
    calculate_metrics,
    print_metrics
)

from analyze_errors import (
    MODEL_FILES,
    load_predictions
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORTS_DIR = PROJECT_ROOT / "reports" / "ensemble"

MODELS_DIR = PROJECT_ROOT / "models" / "ensemble"

MODEL_NAMES = [
    "HistGradientBoosting",
    "MLP v1",
    "MLP v2"
]

WEIGHT_COLUMNS = [
    "weight_hgb",
    "weight_mlp_v1",
    "weight_mlp_v2"
]

WEIGHT_STEPS = 20

TARGET_MAPE = 20.0

TARGET_R2 = 0.85

TARGET_ACCURACY = 70.0


def load_validation_predictions():
    """
    Загрузка прогнозов ранее обученных моделей.
    """

    validation_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "validation.csv"
    )

    actual_prices = pd.read_csv(
        validation_path
    )["Price"].to_numpy(dtype=np.float64)

    predictions = []

    for model_name in MODEL_NAMES:

        dataframe = load_predictions(
            model_name,
            MODEL_FILES[model_name]
        )

        actual = dataframe[
            "actual_price"
        ].to_numpy(dtype=np.float64)

        if (
            actual.shape != actual_prices.shape
            or not np.allclose(
                actual,
                actual_prices,
                rtol=1e-8,
                atol=0.01
            )
        ):

            raise ValueError(
                f"Несовпадение выборок: {model_name}"
            )

        predicted = dataframe[
            "predicted_price"
        ].to_numpy(dtype=np.float64)

        predictions.append(predicted)

        print(
            f"{model_name}: "
            f"{len(predicted)} прогнозов загружено"
        )

    prediction_matrix = np.column_stack(
        predictions
    )

    return actual_prices, prediction_matrix


def generate_weight_combinations(
    steps=WEIGHT_STEPS
):
    """
    Формирование всех допустимых комбинаций
    неотрицательных весов с заданным шагом.

    Использование целочисленных счетчиков
    исключает накопление ошибок округления.
    """

    if steps <= 0:

        raise ValueError(
            "Количество шагов должно быть положительным."
        )

    combinations = []

    for first in range(steps + 1):

        for second in range(
            steps - first + 1
        ):

            third = steps - first - second

            weights = np.array([
                first / steps,
                second / steps,
                third / steps
            ], dtype=np.float64)

            combinations.append(weights)

    return combinations


def predict_ensemble(
    prediction_matrix,
    weights
):
    """
    Вычисление взвешенного прогноза ансамбля.
    """

    prediction_matrix = np.asarray(
        prediction_matrix,
        dtype=np.float64
    )

    weights = np.asarray(
        weights,
        dtype=np.float64
    )

    if prediction_matrix.ndim != 2:

        raise ValueError(
            "Матрица прогнозов должна быть двумерной."
        )

    if weights.shape != (
        prediction_matrix.shape[1],
    ):

        raise ValueError(
            "Количество весов не соответствует "
            "количеству моделей."
        )

    if not np.isfinite(weights).all():

        raise ValueError(
            "Некорректные значения весов."
        )

    if np.any(weights < 0):

        raise ValueError(
            "Веса должны быть неотрицательными."
        )

    if not np.isclose(weights.sum(), 1.0):

        raise ValueError(
            "Сумма весов должна быть равна единице."
        )

    predictions = prediction_matrix @ weights

    if not np.isfinite(predictions).all():

        raise ValueError(
            "Обнаружены некорректные прогнозы."
        )

    return np.maximum(predictions, 0)


def meets_requirements(metrics):
    """
    Проверка соответствия целевым метрикам.
    """

    return bool(
        metrics["MAPE"] <= TARGET_MAPE
        and metrics["R2"] >= TARGET_R2
        and metrics["Acc@15"] >= TARGET_ACCURACY
    )


def calculate_requirement_penalty(metrics):
    """
    Расчет нормированного отклонения
    от целевых значений метрик.

    Штраф равен нулю, если все требования
    к качеству выполнены.
    """

    mape_penalty = max(
        0.0,
        (metrics["MAPE"] - TARGET_MAPE)
        / TARGET_MAPE
    )

    r2_penalty = max(
        0.0,
        (TARGET_R2 - metrics["R2"])
        / TARGET_R2
    )

    accuracy_penalty = max(
        0.0,
        (TARGET_ACCURACY - metrics["Acc@15"])
        / TARGET_ACCURACY
    )

    return (
        mape_penalty
        + r2_penalty
        + accuracy_penalty
    )


def evaluate_weight_combination(
    actual_prices,
    prediction_matrix,
    weights
):
    """
    Оценка качества заданной комбинации весов.
    """

    predictions = predict_ensemble(
        prediction_matrix,
        weights
    )

    metrics = calculate_metrics(
        actual_prices,
        predictions
    )

    result = {
        column: float(weight)
        for column, weight in zip(
            WEIGHT_COLUMNS,
            weights
        )
    }

    result.update(metrics)

    result["meets_requirements"] = (
        meets_requirements(metrics)
    )

    result["requirement_penalty"] = (
        calculate_requirement_penalty(metrics)
    )

    return result


def optimize_weights(
    actual_prices,
    prediction_matrix
):
    """
    Перебор комбинаций весов ансамбля.
    """

    combinations = generate_weight_combinations()

    print(
        f"\nКоличество комбинаций весов: "
        f"{len(combinations)}"
    )

    start_time = time.perf_counter()

    results = []

    for index, weights in enumerate(
        combinations,
        start=1
    ):

        result = evaluate_weight_combination(
            actual_prices,
            prediction_matrix,
            weights
        )

        results.append(result)

        if (
            index % 50 == 0
            or index == len(combinations)
        ):

            print(
                f"Обработано комбинаций: "
                f"{index}/{len(combinations)}"
            )

    optimization_time = (
        time.perf_counter() - start_time
    )

    results_df = pd.DataFrame(results)

    print(
        f"\nВремя оптимизации: "
        f"{optimization_time:.4f} с"
    )

    return results_df, optimization_time


def select_best_configurations(results_df):
    """
    Определение лучших конфигураций
    по различным критериям качества.
    """

    best_mape = results_df.sort_values(
        ["MAPE", "R2"],
        ascending=[True, False]
    ).iloc[0]

    best_r2 = results_df.sort_values(
        ["R2", "MAPE"],
        ascending=[False, True]
    ).iloc[0]

    best_accuracy = results_df.sort_values(
        ["Acc@15", "MAPE"],
        ascending=[False, True]
    ).iloc[0]

    valid_results = results_df[
        results_df["meets_requirements"]
    ]

    best_compromise = results_df.sort_values(
        ["requirement_penalty", "MAPE"],
        ascending=[True, True]
    ).iloc[0]

    # Выбираем конфигурацию ансамбля по MAPE.
    # Модель с максимальным R2 сохраняется
    # как самостоятельная модель HistGradientBoosting.
    selected = best_mape

    selection_reason = (
        "Для ансамблевой модели выбрана конфигурация "
        "с минимальным MAPE. Конфигурация с максимальным "
        "R2 соответствует самостоятельной модели "
        "HistGradientBoosting. Одновременное выполнение "
        "всех целевых требований оценивается отдельно."
    )

    configurations = {
        "best_mape": best_mape,
        "best_r2": best_r2,
        "best_accuracy": best_accuracy,
        "best_compromise": best_compromise,
        "selected": selected
    }

    return (
        configurations,
        selection_reason,
        len(valid_results)
    )


def print_configuration(name, configuration):
    """
    Вывод весов и метрик конфигурации.
    """

    print("\n" + "-" * 60)

    print(name)

    print("-" * 60)

    for model_name, column in zip(
        MODEL_NAMES,
        WEIGHT_COLUMNS
    ):

        print(
            f"{model_name}: "
            f"{configuration[column]:.2f}"
        )

    metric_names = [
        "MAE",
        "RMSE",
        "MAPE",
        "R2",
        "Acc@10",
        "Acc@15",
        "Acc@20"
    ]

    metrics = {
        name: float(configuration[name])
        for name in metric_names
    }

    print_metrics(
        "Weighted Ensemble",
        metrics
    )

    print(
        "Соответствие требованиям: "
        + (
            "ДА"
            if configuration["meets_requirements"]
            else "НЕТ"
        )
    )


def save_selected_model(
    configuration,
    selection_reason,
    optimization_time
):
    """
    Сохранение параметров ансамблевой модели.

    Ансамбль использует ранее сохраненные
    модели, поэтому дублирование их весов
    не требуется.
    """

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metric_names = [
        "MAE",
        "RMSE",
        "MAPE",
        "R2",
        "Acc@10",
        "Acc@15",
        "Acc@20"
    ]

    metadata = {
        "model_name": "Weighted Ensemble",
        "ensemble_type": "weighted_arithmetic_mean",
        "weights": {
            name: float(configuration[column])
            for name, column in zip(
                MODEL_NAMES,
                WEIGHT_COLUMNS
            )
        },
        "component_models": {
            "HistGradientBoosting": (
                "models/histgradientboosting/model.joblib"
            ),
            "MLP v1": "models/mlp_v1/model.pt",
            "MLP v2": "models/mlp_v2/model.pt"
        },
        "validation_metrics": {
            name: float(configuration[name])
            for name in metric_names
        },
        "target_requirements": {
            "MAPE_max": TARGET_MAPE,
            "R2_min": TARGET_R2,
            "Acc@15_min": TARGET_ACCURACY
        },
        "meets_requirements": bool(
            configuration["meets_requirements"]
        ),
        "requirement_penalty": float(
            configuration["requirement_penalty"]
        ),
        "selection_reason": selection_reason,
        "weight_step": 1 / WEIGHT_STEPS,
        "optimization_time_seconds": optimization_time
    }

    path = MODELS_DIR / "metadata.json"

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(
        f"\nКонфигурация ансамбля сохранена: {path}"
    )


def save_predictions(
    actual_prices,
    prediction_matrix,
    configuration
):
    """
    Сохранение прогнозов ансамблевой модели.
    """

    weights = configuration[
        WEIGHT_COLUMNS
    ].to_numpy(dtype=np.float64)

    predicted_prices = predict_ensemble(
        prediction_matrix,
        weights
    )

    absolute_errors = np.abs(
        actual_prices - predicted_prices
    )

    relative_errors = (
        absolute_errors / actual_prices * 100
    )

    dataframe = pd.DataFrame({
        "actual_price": actual_prices,
        "predicted_price": predicted_prices,
        "absolute_error": absolute_errors,
        "relative_error_percent": relative_errors,
        "accurate_at_15": relative_errors <= 15
    })

    dataframe.to_csv(
        REPORTS_DIR / "best_predictions.csv",
        index=False
    )


def plot_metric_tradeoff(
    results_df,
    selected
):
    """
    Визуализация зависимости между MAPE
    и коэффициентом детерминации.
    """

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    scatter = ax.scatter(
        results_df["MAPE"],
        results_df["R2"],
        c=results_df["Acc@15"],
        cmap="viridis",
        s=35,
        alpha=0.8
    )

    ax.scatter(
        selected["MAPE"],
        selected["R2"],
        color="red",
        marker="*",
        s=220,
        label="Выбранная конфигурация",
        zorder=5
    )

    ax.axhline(
        TARGET_R2,
        linestyle="--",
        color="gray",
        label="Целевое R²"
    )

    ax.set_xlabel("MAPE, %")

    ax.set_ylabel("R²")

    ax.set_title(
        "Сравнение конфигураций ансамблевой модели"
    )

    fig.colorbar(
        scatter,
        ax=ax,
        label="Acc@15, %"
    )

    ax.grid(alpha=0.3)

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        REPORTS_DIR / "01_metric_tradeoff.png",
        dpi=200
    )

    plt.close(fig)


def plot_selected_weights(configuration):
    """
    Визуализация весов выбранного ансамбля.
    """

    weights = configuration[
        WEIGHT_COLUMNS
    ].to_numpy(dtype=np.float64)

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bars = ax.bar(
        MODEL_NAMES,
        weights * 100
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=3
    )

    ax.set_ylim(0, 110)

    ax.set_ylabel("Вес модели, %")

    ax.set_title(
        "Веса компонентов ансамблевой модели"
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(
        REPORTS_DIR / "02_selected_weights.png",
        dpi=200
    )

    plt.close(fig)


def verify_saved_ensemble(
    prediction_matrix,
    selected
):
    """
    Проверка сохранения и загрузки
    параметров ансамбля.
    """

    with open(
        MODELS_DIR / "metadata.json",
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    restored_weights = np.array([
        metadata["weights"][name]
        for name in MODEL_NAMES
    ], dtype=np.float64)

    original_weights = selected[
        WEIGHT_COLUMNS
    ].to_numpy(dtype=np.float64)

    original_predictions = predict_ensemble(
        prediction_matrix,
        original_weights
    )

    restored_predictions = predict_ensemble(
        prediction_matrix,
        restored_weights
    )

    assert np.allclose(
        original_weights,
        restored_weights
    )

    assert np.allclose(
        original_predictions,
        restored_predictions
    )

    assert np.isclose(
        restored_weights.sum(),
        1.0
    )

    print("\nПроверка сохраненного ансамбля:")

    print("Загрузка весов: OK")

    print("Сумма весов: OK")

    print("Совпадение прогнозов: OK")


def main():
    """
    Основной сценарий оптимизации ансамбля.
    """

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)

    print("ОПТИМИЗАЦИЯ АНСАМБЛЕВОЙ МОДЕЛИ")

    print("=" * 70)

    actual_prices, prediction_matrix = (
        load_validation_predictions()
    )

    results_df, optimization_time = (
        optimize_weights(
            actual_prices,
            prediction_matrix
        )
    )

    results_df.to_csv(
        REPORTS_DIR / "all_combinations.csv",
        index=False
    )

    (
        configurations,
        selection_reason,
        valid_count
    ) = select_best_configurations(
        results_df
    )

    summary_rows = []

    configuration_names = {
        "best_mape": "ЛУЧШАЯ КОНФИГУРАЦИЯ ПО MAPE",
        "best_r2": "ЛУЧШАЯ КОНФИГУРАЦИЯ ПО R2",
        "best_compromise": "ЛУЧШАЯ КОМПРОМИССНАЯ КОНФИГУРАЦИЯ",
        "best_accuracy": (
            "ЛУЧШАЯ КОНФИГУРАЦИЯ ПО ACC@15"
        ),
        "selected": "ВЫБРАННАЯ КОНФИГУРАЦИЯ"
    }

    for name, configuration in (
        configurations.items()
    ):

        print_configuration(
            configuration_names[name],
            configuration
        )

        summary_rows.append({
            "selection_criterion": name,
            **configuration.to_dict()
        })

    pd.DataFrame(summary_rows).to_csv(
        REPORTS_DIR / "best_configurations.csv",
        index=False
    )

    selected = configurations["selected"]

    print("\n" + "=" * 70)

    print("РЕЗУЛЬТАТ ОПТИМИЗАЦИИ")

    print("=" * 70)

    print(
        f"Всего комбинаций: {len(results_df)}"
    )

    print(
        f"Комбинаций, удовлетворяющих "
        f"всем требованиям: {valid_count}"
    )

    print(selection_reason)

    save_selected_model(
        selected,
        selection_reason,
        optimization_time
    )

    save_predictions(
        actual_prices,
        prediction_matrix,
        selected
    )

    plot_metric_tradeoff(
        results_df,
        selected
    )

    plot_selected_weights(selected)

    verify_saved_ensemble(
        prediction_matrix,
        selected
    )

    print("\n" + "=" * 70)

    print("ОПТИМИЗАЦИЯ АНСАМБЛЯ ЗАВЕРШЕНА")

    print("=" * 70)


if __name__ == "__main__":
    main()
