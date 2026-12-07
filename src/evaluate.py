
"""
Модуль итогового тестирования моделей
прогнозирования стоимости недвижимости.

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

from features import FEATURES, TARGET

from metrics import (
    calculate_metrics,
    print_metrics
)

from predict import (
    RealEstatePredictor,
    MODEL_NAMES
)

from analyze_errors import (
    calculate_errors,
    analyze_price_segments,
    calculate_error_concentration
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports"

OUTPUT_DIR = REPORTS_DIR / "evaluation"

TARGET_MAPE = 20.0

TARGET_R2 = 0.85

TARGET_ACCURACY = 70.0

METRIC_NAMES = [
    "MAE",
    "RMSE",
    "MAPE",
    "R2",
    "Acc@10",
    "Acc@15",
    "Acc@20"
]

VALIDATION_FILES = {
    "Ridge": (
        REPORTS_DIR
        / "baseline"
        / "ridge_predictions.csv"
    ),
    "HistGradientBoosting": (
        REPORTS_DIR
        / "baseline"
        / "histgradientboosting_predictions.csv"
    ),
    "MLP v1": (
        REPORTS_DIR
        / "mlp_v1"
        / "best_predictions.csv"
    ),
    "MLP v2": (
        REPORTS_DIR
        / "mlp_v2"
        / "best_predictions.csv"
    ),
    "Weighted Ensemble": (
        REPORTS_DIR
        / "ensemble"
        / "best_predictions.csv"
    )
}


def load_datasets():
    """
    Загрузка ранее сформированных выборок.
    """

    datasets = {}

    for name in [
        "train",
        "validation",
        "test"
    ]:

        path = DATA_DIR / f"{name}.csv"

        if not path.exists():

            raise FileNotFoundError(
                f"Выборка не найдена: {path}"
            )

        dataframe = pd.read_csv(path)

        required_columns = FEATURES + [TARGET]

        missing_columns = [
            column
            for column in required_columns
            if column not in dataframe.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Отсутствуют столбцы: "
                f"{missing_columns}"
            )

        if dataframe.empty:

            raise ValueError(
                f"Выборка {name} пуста."
            )

        if dataframe[
            required_columns
        ].isna().any().any():

            raise ValueError(
                f"В выборке {name} есть пропуски."
            )

        prices = dataframe[
            TARGET
        ].to_numpy(dtype=np.float64)

        if (
            not np.isfinite(prices).all()
            or np.any(prices <= 0)
        ):

            raise ValueError(
                f"Некорректные цены: {name}"
            )

        datasets[name] = dataframe

        print(
            f"{name}: "
            f"{len(dataframe):,} объектов"
        )

    return datasets


def get_row_hashes(dataframe, columns):
    """
    Формирование хешей строк для проверки
    совпадений между выборками.
    """

    hashes = pd.util.hash_pandas_object(
        dataframe[columns],
        index=False
    )

    return set(hashes.tolist())


def verify_dataset_independence(datasets):
    """
    Проверка отсутствия полных совпадений
    записей между выборками.

    Проверка не гарантирует отсутствия
    повторных объявлений с измененными ценами.
    """

    columns = FEATURES + [TARGET]

    pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test")
    ]

    hashes = {
        name: get_row_hashes(
            dataframe,
            columns
        )
        for name, dataframe in datasets.items()
    }

    feature_hashes = {
        name: get_row_hashes(
            dataframe,
            FEATURES
        )
        for name, dataframe in datasets.items()
    }

    rows = []

    print("\nПроверка независимости выборок:")

    for first, second in pairs:

        overlap = len(
            hashes[first]
            & hashes[second]
        )

        feature_overlap = len(
            feature_hashes[first]
            & feature_hashes[second]
        )

        rows.append({
            "first_dataset": first,
            "second_dataset": second,
            "full_row_overlap": overlap,
            "feature_overlap": feature_overlap
        })

        print(
            f"{first} / {second}: "
            f"полных совпадений — {overlap}; "
            f"совпадений признаков — "
            f"{feature_overlap}"
        )

        if overlap > 0:

            raise ValueError(
                "Обнаружены полные совпадения "
                "между выборками."
            )

    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / "dataset_overlap.csv",
        index=False
    )

    print(
        "Проверка полных дубликатов: OK"
    )


def check_requirements(metrics):
    """
    Проверка соответствия целевым метрикам.
    """

    mape_passed = (
        metrics["MAPE"] <= TARGET_MAPE
    )

    r2_passed = (
        metrics["R2"] >= TARGET_R2
    )

    accuracy_passed = (
        metrics["Acc@15"] >= TARGET_ACCURACY
    )

    return {
        "MAPE_passed": bool(mape_passed),
        "R2_passed": bool(r2_passed),
        "Acc@15_passed": bool(accuracy_passed),
        "all_requirements_passed": bool(
            mape_passed
            and r2_passed
            and accuracy_passed
        )
    }


def create_prediction_dataframe(
    actual_prices,
    predicted_prices,
    model_name
):
    """
    Формирование таблицы прогнозов и ошибок.
    """

    dataframe = pd.DataFrame({
        "actual_price": actual_prices,
        "predicted_price": predicted_prices,
        "model": model_name
    })

    dataframe = calculate_errors(
        dataframe
    )

    dataframe["accurate_at_15"] = (
        dataframe["relative_error_percent"] <= 15
    )

    return dataframe


def get_model_filename(model_name):
    """
    Формирование имени файла модели.
    """

    return (
        model_name.lower()
        .replace(" ", "_")
    )


def evaluate_single_model(
    model_name,
    actual_prices,
    predicted_prices,
    prediction_time
):
    """
    Расчет итоговых метрик одной модели.
    """

    metrics = calculate_metrics(
        actual_prices,
        predicted_prices
    )

    requirements = check_requirements(
        metrics
    )

    print_metrics(
        model_name,
        metrics
    )

    print(
        f"Время пакетного прогнозирования: "
        f"{prediction_time:.4f} с"
    )

    print(
        "Все требования выполнены: "
        + (
            "ДА"
            if requirements[
                "all_requirements_passed"
            ]
            else "НЕТ"
        )
    )

    predictions_df = (
        create_prediction_dataframe(
            actual_prices,
            predicted_prices,
            model_name
        )
    )

    filename = get_model_filename(
        model_name
    )

    predictions_df.to_csv(
        OUTPUT_DIR
        / f"{filename}_predictions.csv",
        index=False
    )

    segment_metrics = analyze_price_segments(
        predictions_df
    )

    concentration = (
        calculate_error_concentration(
            predictions_df
        )
    )

    result = {
        "model": model_name,
        "sample_size": len(actual_prices),
        "prediction_time_seconds": (
            prediction_time
        ),
        **metrics,
        **requirements
    }

    return (
        result,
        predictions_df,
        segment_metrics,
        concentration
    )


def evaluate_test_dataset(
    predictor,
    datasets
):
    """
    Оценка всех моделей на тестовой выборке.
    """

    test_df = datasets["test"]

    train_df = datasets["train"]

    actual_prices = test_df[
        TARGET
    ].to_numpy(dtype=np.float64)

    results = []

    all_predictions = {}

    all_segments = []

    all_concentration = []

    model_names = [
        "Median baseline",
        *MODEL_NAMES
    ]

    for model_name in model_names:

        print("\n" + "=" * 70)

        print(f"МОДЕЛЬ: {model_name}")

        print("=" * 70)

        start = time.perf_counter()

        if model_name == "Median baseline":

            median_price = float(
                train_df[TARGET].median()
            )

            predicted_prices = np.full(
                len(test_df),
                median_price,
                dtype=np.float64
            )

        else:

            predicted_prices = predictor.predict(
                test_df,
                model_name
            )

        prediction_time = (
            time.perf_counter() - start
        )

        (
            result,
            predictions,
            segments,
            concentration
        ) = evaluate_single_model(
            model_name,
            actual_prices,
            predicted_prices,
            prediction_time
        )

        results.append(result)

        all_predictions[model_name] = (
            predictions
        )

        all_segments.append(segments)

        all_concentration.append(
            concentration
        )

    results_df = pd.DataFrame(results)

    segments_df = pd.concat(
        all_segments,
        ignore_index=True
    )

    concentration_df = pd.concat(
        all_concentration,
        ignore_index=True
    )

    results_df.to_csv(
        OUTPUT_DIR / "test_metrics.csv",
        index=False
    )

    segments_df.to_csv(
        OUTPUT_DIR / "test_segment_metrics.csv",
        index=False
    )

    concentration_df.to_csv(
        OUTPUT_DIR / "test_error_concentration.csv",
        index=False
    )

    return results_df, all_predictions


def calculate_validation_metrics(datasets):
    """
    Восстановление метрик валидационной
    выборки из сохраненных прогнозов.
    """

    actual_prices = datasets[
        "validation"
    ][TARGET].to_numpy(dtype=np.float64)

    median_price = float(
        datasets["train"][TARGET].median()
    )

    median_predictions = np.full(
        len(actual_prices),
        median_price,
        dtype=np.float64
    )

    rows = [{
        "model": "Median baseline",
        **calculate_metrics(
            actual_prices,
            median_predictions
        )
    }]

    for model_name, path in (
        VALIDATION_FILES.items()
    ):

        dataframe = pd.read_csv(path)

        reference_actual = dataframe[
            "actual_price"
        ].to_numpy(dtype=np.float64)

        if (
            reference_actual.shape
            != actual_prices.shape
            or not np.allclose(
                reference_actual,
                actual_prices,
                rtol=1e-8,
                atol=0.01
            )
        ):

            raise ValueError(
                f"Несовпадение валидационных "
                f"данных: {model_name}"
            )

        predicted_prices = dataframe[
            "predicted_price"
        ].to_numpy(dtype=np.float64)

        metrics = calculate_metrics(
            actual_prices,
            predicted_prices
        )

        rows.append({
            "model": model_name,
            **metrics
        })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT_DIR / "validation_metrics.csv",
        index=False
    )

    return result


def compare_validation_and_test(
    validation_results,
    test_results
):
    """
    Сопоставление качества моделей
    на валидационной и тестовой выборках.
    """

    comparison = validation_results.merge(
        test_results[
            ["model"] + METRIC_NAMES
        ],
        on="model",
        suffixes=(
            "_validation",
            "_test"
        )
    )

    for metric in METRIC_NAMES:

        comparison[
            f"{metric}_difference"
        ] = (
            comparison[f"{metric}_test"]
            - comparison[
                f"{metric}_validation"
            ]
        )

    comparison.to_csv(
        OUTPUT_DIR
        / "validation_test_comparison.csv",
        index=False
    )

    return comparison


def configure_visualization():
    """
    Настройка параметров графиков.
    """

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.dpi": 120,
        "axes.grid": True,
        "grid.alpha": 0.25
    })


def plot_metric_comparison(
    comparison,
    metric,
    ylabel,
    filename,
    target=None
):
    """
    Сравнение метрик на двух выборках.
    """

    names = comparison["model"].tolist()

    positions = np.arange(len(names))

    width = 0.36

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.bar(
        positions - width / 2,
        comparison[
            f"{metric}_validation"
        ],
        width,
        label="Валидационная выборка"
    )

    ax.bar(
        positions + width / 2,
        comparison[
            f"{metric}_test"
        ],
        width,
        label="Тестовая выборка"
    )

    if target is not None:

        ax.axhline(
            target,
            color="red",
            linestyle="--",
            label="Целевое значение"
        )

    ax.set_xticks(
        positions,
        names,
        rotation=20
    )

    ax.set_ylabel(ylabel)

    ax.set_title(
        f"Сравнение моделей по метрике {metric}"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=200
    )

    plt.close(fig)


def plot_r2_comparison(comparison):
    """
    Визуализация R2.

    Отрицательные значения сохраняются,
    применяется симметричная логарифмическая
    шкала для отображения всего диапазона.
    """

    names = comparison["model"].tolist()

    positions = np.arange(len(names))

    width = 0.36

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.bar(
        positions - width / 2,
        comparison["R2_validation"],
        width,
        label="Валидационная выборка"
    )

    ax.bar(
        positions + width / 2,
        comparison["R2_test"],
        width,
        label="Тестовая выборка"
    )

    ax.axhline(
        TARGET_R2,
        color="red",
        linestyle="--",
        label="Целевое значение"
    )

    ax.set_yscale(
        "symlog",
        linthresh=1
    )

    ax.set_xticks(
        positions,
        names,
        rotation=20
    )

    ax.set_ylabel("R²")

    ax.set_title(
        "Сравнение коэффициентов детерминации"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "03_r2_comparison.png",
        dpi=200
    )

    plt.close(fig)


def plot_actual_vs_predicted(
    predictions,
    model_name
):
    """
    Сопоставление фактических и
    прогнозируемых цен на тестовой выборке.
    """

    actual = np.log1p(
        predictions["actual_price"]
    )

    predicted = np.log1p(
        predictions["predicted_price"]
    )

    minimum = min(
        actual.min(),
        predicted.min()
    )

    maximum = max(
        actual.max(),
        predicted.max()
    )

    fig, ax = plt.subplots(
        figsize=(8, 8)
    )

    ax.scatter(
        actual,
        predicted,
        alpha=0.35,
        s=12
    )

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        color="red",
        linestyle="--",
        label="Идеальный прогноз"
    )

    ax.set_xlabel(
        "ln(1 + фактическая цена)"
    )

    ax.set_ylabel(
        "ln(1 + прогнозируемая цена)"
    )

    ax.set_title(
        f"Тестовая выборка: {model_name}"
    )

    ax.legend()

    filename = get_model_filename(
        model_name
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / f"scatter_{filename}.png",
        dpi=200
    )

    plt.close(fig)


def save_summary(
    test_results,
    comparison
):
    """
    Сохранение итогового отчета
    в машиночитаемом формате.
    """

    best_mape = test_results.loc[
        test_results["MAPE"].idxmin()
    ]

    best_r2 = test_results.loc[
        test_results["R2"].idxmax()
    ]

    best_accuracy = test_results.loc[
        test_results["Acc@15"].idxmax()
    ]

    passed = test_results.loc[
        test_results[
            "all_requirements_passed"
        ],
        "model"
    ].tolist()

    summary = {
        "evaluation_type": (
            "independent_holdout_test"
        ),
        "test_sample_size": int(
            test_results[
                "sample_size"
            ].iloc[0]
        ),
        "evaluated_models": (
            test_results["model"].tolist()
        ),
        "target_requirements": {
            "MAPE_max": TARGET_MAPE,
            "R2_min": TARGET_R2,
            "Acc@15_min": TARGET_ACCURACY
        },
        "best_test_mape": {
            "model": str(best_mape["model"]),
            "value": float(best_mape["MAPE"])
        },
        "best_test_r2": {
            "model": str(best_r2["model"]),
            "value": float(best_r2["R2"])
        },
        "best_test_accuracy": {
            "model": str(
                best_accuracy["model"]
            ),
            "value": float(
                best_accuracy["Acc@15"]
            )
        },
        "models_meeting_requirements": passed,
        "model_parameters_changed": False,
        "selection_note": (
            "Тестовые результаты предназначены "
            "для итоговой оценки, а не для "
            "повторного подбора параметров."
        )
    }

    with open(
        OUTPUT_DIR / "evaluation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 70)

    print("ЛУЧШИЕ РЕЗУЛЬТАТЫ НА ТЕСТОВОЙ ВЫБОРКЕ")

    print("=" * 70)

    print(
        f"MAPE: {best_mape['model']} — "
        f"{best_mape['MAPE']:.4f}%"
    )

    print(
        f"R2: {best_r2['model']} — "
        f"{best_r2['R2']:.4f}"
    )

    print(
        f"Acc@15: {best_accuracy['model']} — "
        f"{best_accuracy['Acc@15']:.4f}%"
    )

    print(
        "\nМодели, выполнившие "
        "все целевые требования:"
    )

    if passed:

        for model_name in passed:

            print(model_name)

    else:

        print("Отсутствуют")


def main():
    """
    Основной сценарий итогового тестирования.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    configure_visualization()

    print("=" * 70)

    print(
        "ИТОГОВОЕ ТЕСТИРОВАНИЕ "
        "НА НЕЗАВИСИМОЙ ВЫБОРКЕ"
    )

    print("=" * 70)

    print("\nЗагрузка данных:")

    datasets = load_datasets()

    verify_dataset_independence(
        datasets
    )

    print("\nЗагрузка сохраненных моделей:")

    predictor = RealEstatePredictor()

    predictor.load_all_models()

    (
        test_results,
        all_predictions
    ) = evaluate_test_dataset(
        predictor,
        datasets
    )

    validation_results = (
        calculate_validation_metrics(
            datasets
        )
    )

    comparison = compare_validation_and_test(
        validation_results,
        test_results
    )

    print("\n" + "=" * 70)

    print("ИТОГОВОЕ СРАВНЕНИЕ МОДЕЛЕЙ")

    print("=" * 70)

    print(
        test_results[
            [
                "model",
                "MAE",
                "RMSE",
                "MAPE",
                "R2",
                "Acc@15",
                "all_requirements_passed"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("СРАВНЕНИЕ ВАЛИДАЦИИ И ТЕСТА")

    print("=" * 70)

    print(
        comparison[
            [
                "model",
                "MAPE_validation",
                "MAPE_test",
                "MAPE_difference",
                "R2_validation",
                "R2_test",
                "Acc@15_validation",
                "Acc@15_test"
            ]
        ].round(4).to_string(index=False)
    )

    plot_metric_comparison(
        comparison,
        "MAPE",
        "MAPE, %",
        "01_mape_comparison.png",
        target=TARGET_MAPE
    )

    plot_metric_comparison(
        comparison,
        "Acc@15",
        "Acc@15, %",
        "02_accuracy_comparison.png",
        target=TARGET_ACCURACY
    )

    plot_r2_comparison(
        comparison
    )

    plot_metric_comparison(
        comparison,
        "MAE",
        "MAE, руб.",
        "04_mae_comparison.png"
    )

    plot_metric_comparison(
        comparison,
        "RMSE",
        "RMSE, руб.",
        "05_rmse_comparison.png"
    )

    for model_name, predictions in (
        all_predictions.items()
    ):

        plot_actual_vs_predicted(
            predictions,
            model_name
        )

    save_summary(
        test_results,
        comparison
    )

    print("\n" + "=" * 70)

    print("ИТОГОВОЕ ТЕСТИРОВАНИЕ ЗАВЕРШЕНО")

    print("=" * 70)

    print(
        f"\nРезультаты сохранены: "
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
