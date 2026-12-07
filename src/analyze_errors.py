
"""
Модуль сравнительного анализа ошибок прогнозирования
стоимости недвижимости.

Тема ВКР:
Разработка интеллектуальной системы прогнозирования
цен на недвижимость.

Автор: Полыця Т. Е.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from metrics import calculate_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORTS_DIR = PROJECT_ROOT / "reports"

OUTPUT_DIR = REPORTS_DIR / "error_analysis"

MODEL_FILES = {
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
    )
}

PRICE_BINS = [
    0,
    5_000_000,
    10_000_000,
    20_000_000,
    50_000_000,
    100_000_000,
    np.inf
]

PRICE_LABELS = [
    "До 5 млн",
    "5–10 млн",
    "10–20 млн",
    "20–50 млн",
    "50–100 млн",
    "От 100 млн"
]


def load_predictions(model_name, path):
    """
    Загрузка сохраненных прогнозов модели.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Файл не найден: {path}"
        )

    dataframe = pd.read_csv(path)

    required_columns = [
        "actual_price",
        "predicted_price"
    ]

    for column in required_columns:

        if column not in dataframe.columns:

            raise ValueError(
                f"{model_name}: отсутствует столбец "
                f"{column}. "
                f"Доступные столбцы: "
                f"{dataframe.columns.tolist()}"
            )

    dataframe = dataframe[
        required_columns
    ].copy()

    if dataframe.empty:
        raise ValueError(
            f"{model_name}: файл прогнозов пуст."
        )

    for column in required_columns:

        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="raise"
        )

    if not np.isfinite(
        dataframe.to_numpy()
    ).all():

        raise ValueError(
            f"{model_name}: некорректные значения."
        )

    if (dataframe["actual_price"] <= 0).any():

        raise ValueError(
            "Фактические цены должны быть положительными."
        )

    dataframe["model"] = model_name

    return dataframe


def calculate_errors(dataframe):
    """
    Расчет абсолютных, относительных
    и квадратичных ошибок.
    """

    result = dataframe.copy()

    result["signed_error"] = (
        result["predicted_price"]
        - result["actual_price"]
    )

    result["absolute_error"] = (
        result["signed_error"].abs()
    )

    result["relative_error_percent"] = (
        result["absolute_error"]
        / result["actual_price"]
        * 100
    )

    result["signed_relative_error_percent"] = (
        result["signed_error"]
        / result["actual_price"]
        * 100
    )

    result["squared_error"] = (
        result["signed_error"] ** 2
    )

    result["price_segment"] = pd.cut(
        result["actual_price"],
        bins=PRICE_BINS,
        labels=PRICE_LABELS,
        right=False
    )

    return result


def analyze_price_segments(dataframe):
    """
    Анализ качества прогнозирования
    в различных ценовых сегментах.
    """

    rows = []

    total_squared_error = (
        dataframe["squared_error"].sum()
    )

    for segment in PRICE_LABELS:

        group = dataframe[
            dataframe["price_segment"] == segment
        ]

        if group.empty:
            continue

        actual = group[
            "actual_price"
        ].to_numpy()

        predicted = group[
            "predicted_price"
        ].to_numpy()

        if len(group) >= 2:

            metrics = calculate_metrics(
                actual,
                predicted
            )

        else:

            errors = actual - predicted

            relative_errors = (
                np.abs(errors) / actual
            )

            metrics = {
                "MAE": float(
                    np.mean(np.abs(errors))
                ),
                "RMSE": float(
                    np.sqrt(np.mean(errors ** 2))
                ),
                "MAPE": float(
                    np.mean(relative_errors) * 100
                ),
                "R2": np.nan,
                "Acc@10": float(
                    np.mean(relative_errors <= 0.10)
                    * 100
                ),
                "Acc@15": float(
                    np.mean(relative_errors <= 0.15)
                    * 100
                ),
                "Acc@20": float(
                    np.mean(relative_errors <= 0.20)
                    * 100
                )
            }

        squared_error_share = (
            group["squared_error"].sum()
            / total_squared_error
            * 100
            if total_squared_error > 0
            else 0.0
        )

        rows.append({
            "model": group["model"].iloc[0],
            "price_segment": segment,
            "object_count": len(group),
            "object_share_percent": (
                len(group)
                / len(dataframe)
                * 100
            ),
            "mean_actual_price": (
                group["actual_price"].mean()
            ),
            "mean_predicted_price": (
                group["predicted_price"].mean()
            ),
            "mean_signed_error": (
                group["signed_error"].mean()
            ),
            "mean_signed_relative_error_percent": (
                group[
                    "signed_relative_error_percent"
                ].mean()
            ),
            "squared_error_share_percent": (
                squared_error_share
            ),
            **metrics
        })

    return pd.DataFrame(rows)


def analyze_largest_errors(dataframe):
    """
    Выявление объектов с наибольшими
    абсолютными и относительными ошибками.
    """

    largest_absolute = dataframe.nlargest(
        20,
        "absolute_error"
    )

    largest_relative = dataframe.nlargest(
        20,
        "relative_error_percent"
    )

    return largest_absolute, largest_relative


def calculate_error_concentration(dataframe):
    """
    Определение доли квадратичной ошибки,
    приходящейся на наиболее проблемные объекты.
    """

    sorted_errors = dataframe.sort_values(
        "squared_error",
        ascending=False
    )

    total_squared_error = (
        sorted_errors["squared_error"].sum()
    )

    rows = []

    for percent in [1, 5, 10, 20]:

        count = max(
            1,
            int(
                np.ceil(
                    len(dataframe) * percent / 100
                )
            )
        )

        selected = sorted_errors.head(count)

        error_share = (
            selected["squared_error"].sum()
            / total_squared_error
            * 100
            if total_squared_error > 0
            else 0.0
        )

        rows.append({
            "model": dataframe["model"].iloc[0],
            "top_objects_percent": percent,
            "object_count": count,
            "squared_error_share_percent": error_share
        })

    return pd.DataFrame(rows)


def configure_visualization():
    """
    Настройка параметров визуализации.
    """

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.dpi": 120,
        "axes.grid": True,
        "grid.alpha": 0.3
    })


def plot_segment_metric(
    statistics,
    metric,
    title,
    ylabel,
    filename
):
    """
    Построение сравнительного графика
    метрики по ценовым сегментам.
    """

    pivot = statistics.pivot(
        index="price_segment",
        columns="model",
        values=metric
    )

    pivot = pivot.reindex(PRICE_LABELS)

    ax = pivot.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    ax.set_title(title)
    ax.set_xlabel("Ценовой сегмент")
    ax.set_ylabel(ylabel)

    ax.tick_params(
        axis="x",
        rotation=20
    )

    ax.legend(title="Модель")

    if metric == "MAPE":

        ax.axhline(
            20,
            linestyle="--",
            color="red",
            label="Целевое значение"
        )

    if metric == "Acc@15":

        ax.axhline(
            70,
            linestyle="--",
            color="red",
            label="Целевое значение"
        )

    ax.legend()

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=200
    )

    plt.close(fig)


def plot_actual_vs_predicted(
    dataframe,
    model_name,
    filename
):
    """
    Сопоставление фактических
    и прогнозируемых цен.
    """

    fig, ax = plt.subplots(
        figsize=(8, 8)
    )

    actual = dataframe[
        "actual_price"
    ].to_numpy()

    predicted = dataframe[
        "predicted_price"
    ].to_numpy()

    # Используем log1p для отображения
    # всего диапазона цен, включая нулевые прогнозы.
    actual_log = np.log1p(actual)

    predicted_log = np.log1p(
        np.maximum(predicted, 0)
    )

    ax.scatter(
        actual_log,
        predicted_log,
        alpha=0.35,
        s=12
    )

    minimum = min(
        actual_log.min(),
        predicted_log.min()
    )

    maximum = max(
        actual_log.max(),
        predicted_log.max()
    )

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        color="red",
        label="Идеальный прогноз"
    )

    ax.set_title(
        f"Фактические и прогнозируемые цены: "
        f"{model_name}"
    )

    ax.set_xlabel(
        "ln(1 + фактическая цена)"
    )

    ax.set_ylabel(
        "ln(1 + прогнозируемая цена)"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=200
    )

    plt.close(fig)


def plot_error_distribution(
    all_predictions
):
    """
    Сравнение распределений
    относительных ошибок.
    """

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    models = list(
        all_predictions["model"].unique()
    )

    values = [
        all_predictions.loc[
            all_predictions["model"] == model,
            "signed_relative_error_percent"
        ].to_numpy()
        for model in models
    ]

    ax.boxplot(
        values,
        tick_labels=models,
        showfliers=False
    )

    ax.axhline(
        0,
        linestyle="--",
        color="gray"
    )

    ax.set_title(
        "Распределение относительных ошибок"
    )

    ax.set_ylabel(
        "Относительная ошибка, %"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "05_relative_error_distribution.png",
        dpi=200
    )

    plt.close(fig)


def main():
    """
    Основной сценарий анализа ошибок.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    configure_visualization()

    print("=" * 70)
    print("СРАВНИТЕЛЬНЫЙ АНАЛИЗ ОШИБОК МОДЕЛЕЙ")
    print("=" * 70)

    all_statistics = []
    all_concentration = []
    all_predictions = []

    reference_actual = pd.read_csv(
        PROJECT_ROOT
        / "data"
        / "processed"
        / "validation.csv"
    )["Price"].to_numpy(dtype=np.float64)

    for index, (model_name, path) in enumerate(
        MODEL_FILES.items(),
        start=1
    ):

        print("\n" + "=" * 70)
        print(f"МОДЕЛЬ: {model_name}")
        print("=" * 70)

        dataframe = load_predictions(
            model_name,
            path
        )

        actual = dataframe[
            "actual_price"
        ].to_numpy()

        # Проверяем сопоставимость выборок.
        if (
            actual.shape != reference_actual.shape
            or not np.allclose(
                actual,
                reference_actual,
                rtol=1e-8,
                atol=0.01
            )
        ):

            raise ValueError(
                f"{model_name}: фактические цены "
                "не совпадают с валидационной выборкой."
            )

        dataframe = calculate_errors(
            dataframe
        )

        statistics = analyze_price_segments(
            dataframe
        )

        concentration = (
            calculate_error_concentration(
                dataframe
            )
        )

        absolute, relative = (
            analyze_largest_errors(dataframe)
        )

        model_filename = (
            model_name.lower()
            .replace(" ", "_")
        )

        absolute.to_csv(
            OUTPUT_DIR
            / f"{model_filename}_largest_absolute.csv",
            index=False
        )

        relative.to_csv(
            OUTPUT_DIR
            / f"{model_filename}_largest_relative.csv",
            index=False
        )

        all_statistics.append(statistics)

        all_concentration.append(concentration)

        all_predictions.append(dataframe)

        print(
            f"Количество объектов: "
            f"{len(dataframe):,}"
        )

        display_columns = [
            "price_segment",
            "object_count",
            "MAPE",
            "Acc@15",
            "mean_signed_relative_error_percent",
            "squared_error_share_percent"
        ]

        print("\nОшибки по ценовым сегментам:")

        print(
            statistics[display_columns]
            .round(2)
            .to_string(index=False)
        )

        print(
            "\nКонцентрация квадратичной ошибки:"
        )

        print(
            concentration.round(2)
            .to_string(index=False)
        )

        print("\nОбъекты с наибольшими ошибками:")

        print(
            absolute[
                [
                    "actual_price",
                    "predicted_price",
                    "absolute_error",
                    "relative_error_percent"
                ]
            ]
            .head(5)
            .round(2)
            .to_string(index=False)
        )

        plot_actual_vs_predicted(
            dataframe,
            model_name,
            f"0{5 + index}_{model_filename}.png"
        )

    statistics_df = pd.concat(
        all_statistics,
        ignore_index=True
    )

    concentration_df = pd.concat(
        all_concentration,
        ignore_index=True
    )

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    statistics_df.to_csv(
        OUTPUT_DIR / "segment_metrics.csv",
        index=False
    )

    concentration_df.to_csv(
        OUTPUT_DIR / "error_concentration.csv",
        index=False
    )

    plot_segment_metric(
        statistics_df,
        "MAPE",
        "Средняя относительная ошибка по сегментам",
        "MAPE, %",
        "01_segment_mape.png"
    )

    plot_segment_metric(
        statistics_df,
        "Acc@15",
        "Точность прогнозирования по сегментам",
        "Acc@15, %",
        "02_segment_accuracy.png"
    )

    plot_segment_metric(
        statistics_df,
        "squared_error_share_percent",
        "Вклад ценовых сегментов в квадратичную ошибку",
        "Доля квадратичной ошибки, %",
        "03_squared_error_share.png"
    )

    plot_segment_metric(
        statistics_df,
        "mean_signed_relative_error_percent",
        "Систематическое отклонение прогнозов",
        "Средняя знаковая относительная ошибка, %",
        "04_prediction_bias.png"
    )

    plot_error_distribution(
        predictions_df
    )

    print("\n" + "=" * 70)
    print("АНАЛИЗ ОШИБОК ЗАВЕРШЕН")
    print("=" * 70)

    print(
        f"\nРезультаты сохранены: "
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
