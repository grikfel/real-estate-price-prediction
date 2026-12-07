
"""
Модуль разведочного анализа данных (EDA).

Автор: Полыця Т. Е.
Тема ВКР: Разработка интеллектуальной системы
прогнозирования цен на недвижимость.
"""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from data import load_dataset


# Пути к файлам проекта
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "data.csv"
REPORTS_DIR = PROJECT_ROOT / "reports" / "eda"

# Числовые признаки
NUMERIC_COLUMNS = [
    "Price",
    "Minutes to metro",
    "Number of rooms",
    "Area",
    "Living area",
    "Kitchen area",
    "Floor",
    "Number of floors"
]

# Категориальные признаки
CATEGORICAL_COLUMNS = [
    "Apartment type",
    "Metro station",
    "Region",
    "Renovation"
]

# Русскоязычные названия признаков для графиков
COLUMN_NAMES = {
    "Price": "Стоимость",
    "Minutes to metro": "Время до метро",
    "Number of rooms": "Количество комнат",
    "Area": "Общая площадь",
    "Living area": "Жилая площадь",
    "Kitchen area": "Площадь кухни",
    "Floor": "Этаж",
    "Number of floors": "Этажность",
    "Apartment type": "Тип квартиры",
    "Metro station": "Станция метро",
    "Region": "Регион",
    "Renovation": "Тип ремонта"
}


def configure_visualization() -> None:
    """Настраивает единый стиль визуализации."""

    sns.set_theme(style="whitegrid")

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["figure.dpi"] = 120


def save_figure(filename: str) -> None:
    """Сохраняет график в директорию отчёта."""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"График сохранён: {filename}")


def analyze_numeric_features(df: pd.DataFrame) -> None:
    """Вычисляет описательные статистики."""

    statistics = df[NUMERIC_COLUMNS].describe().T

    statistics["median"] = df[NUMERIC_COLUMNS].median()
    statistics["skewness"] = df[NUMERIC_COLUMNS].skew()

    print("\nОПИСАТЕЛЬНАЯ СТАТИСТИКА")
    print(statistics.round(2).to_string())

    statistics.to_csv(
        REPORTS_DIR / "descriptive_statistics.csv",
        encoding="utf-8-sig"
    )


def analyze_categorical_features(
    df: pd.DataFrame
) -> None:
    """Исследует значения категориальных признаков."""

    print("\nКАТЕГОРИАЛЬНЫЕ ПРИЗНАКИ")

    for column in CATEGORICAL_COLUMNS:
        counts = df[column].value_counts()

        print(f"\nПризнак: {column}")
        print(f"Уникальных значений: {df[column].nunique()}")

        print(counts.head(15).to_string())

        counts.to_csv(
            REPORTS_DIR /
            f"{column.lower().replace(' ', '_')}_counts.csv",
            encoding="utf-8-sig"
        )


def analyze_data_quality(df: pd.DataFrame) -> None:
    """Проверяет логическую корректность данных."""

    checks = {
        "Неположительная стоимость":
            df["Price"] <= 0,

        "Неположительная общая площадь":
            df["Area"] <= 0,

        "Неположительная жилая площадь":
            df["Living area"] <= 0,

        "Неположительная площадь кухни":
            df["Kitchen area"] <= 0,

        "Жилая площадь больше общей":
            df["Living area"] > df["Area"],

        "Площадь кухни больше общей":
            df["Kitchen area"] > df["Area"],

        "Сумма жилой площади и кухни больше общей":
            df["Living area"] + df["Kitchen area"]
            > df["Area"],

        "Этаж выше этажности здания":
            df["Floor"] > df["Number of floors"],

        "Неположительный этаж":
            df["Floor"] <= 0,

        "Неположительная этажность":
            df["Number of floors"] <= 0,

        "Отрицательное время до метро":
            df["Minutes to metro"] < 0,

        "Отрицательное количество комнат":
            df["Number of rooms"] < 0
    }

    results = {
        name: int(mask.sum())
        for name, mask in checks.items()
    }

    quality_report = pd.Series(
        results,
        name="Количество записей"
    )

    print("\nПРОВЕРКА КАЧЕСТВА ДАННЫХ")
    print(quality_report.to_string())

    quality_report.to_csv(
        REPORTS_DIR / "data_quality.csv",
        encoding="utf-8-sig"
    )


def analyze_outliers(df: pd.DataFrame) -> None:
    """Определяет потенциальные выбросы методом IQR."""

    results = []

    for column in NUMERIC_COLUMNS:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        mask = (
            (df[column] < lower_bound)
            | (df[column] > upper_bound)
        )

        count = int(mask.sum())

        results.append({
            "Признак": column,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "Нижняя граница": lower_bound,
            "Верхняя граница": upper_bound,
            "Количество выбросов": count,
            "Доля, %": count / len(df) * 100
        })

    result_df = pd.DataFrame(results)

    print("\nАНАЛИЗ ПОТЕНЦИАЛЬНЫХ ВЫБРОСОВ")
    print(result_df.round(2).to_string(index=False))

    result_df.to_csv(
        REPORTS_DIR / "outliers.csv",
        index=False,
        encoding="utf-8-sig"
    )


def plot_price_distribution(df: pd.DataFrame) -> None:
    """Строит распределение стоимости квартир."""

    plt.figure(figsize=(10, 6))

    sns.histplot(
        df["Price"] / 1_000_000,
        bins=70,
        kde=True,
        color="#4472C4"
    )

    plt.title("Распределение стоимости квартир")
    plt.xlabel("Стоимость, млн руб.")
    plt.ylabel("Количество объектов")

    save_figure("01_price_distribution.png")


def plot_log_price_distribution(
    df: pd.DataFrame
) -> None:
    """Строит логарифмическое распределение цен."""

    positive_prices = df.loc[
        df["Price"] > 0, "Price"
    ]

    plt.figure(figsize=(10, 6))

    sns.histplot(
        np.log1p(positive_prices),
        bins=60,
        kde=True,
        color="#4472C4"
    )

    plt.title("Логарифмическое распределение стоимости")
    plt.xlabel("ln(1 + стоимость)")
    plt.ylabel("Количество объектов")

    save_figure("02_log_price_distribution.png")


def plot_correlation_matrix(df: pd.DataFrame) -> None:
    """Вычисляет и визуализирует корреляции Пирсона."""

    correlation = df[NUMERIC_COLUMNS].corr()

    print("\nКОРРЕЛЯЦИЯ ПРИЗНАКОВ СО СТОИМОСТЬЮ")

    print(
        correlation["Price"]
        .sort_values(ascending=False)
        .round(4)
        .to_string()
    )

    correlation.to_csv(
        REPORTS_DIR / "correlation_matrix.csv",
        encoding="utf-8-sig"
    )

    correlation = correlation.rename(
        index=COLUMN_NAMES,
        columns=COLUMN_NAMES
    )

    plt.figure(figsize=(11, 8))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True
    )

    plt.title("Матрица корреляций числовых признаков")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    save_figure("03_correlation_matrix.png")


def plot_area_price_relationship(
    df: pd.DataFrame
) -> None:
    """Исследует зависимость цены от площади."""

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x="Area",
        y=df["Price"] / 1_000_000,
        alpha=0.3,
        s=15,
        color="#4472C4"
    )

    plt.title("Зависимость стоимости от общей площади")
    plt.xlabel("Общая площадь, м²")
    plt.ylabel("Стоимость, млн руб.")

    save_figure("04_area_price_relationship.png")


def plot_price_by_region(df: pd.DataFrame) -> None:
    """Сравнивает стоимость квартир по регионам."""

    plot_data = df.copy()

    plot_data["Цена, млн руб."] = (
        plot_data["Price"] / 1_000_000
    )

    plot_data["Регион"] = (
        plot_data["Region"].replace({
            "Moscow": "Москва",
            "Moscow region": "Московская область"
        })
    )

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=plot_data,
        x="Регион",
        y="Цена, млн руб.",
        showfliers=False,
        color="#4472C4"
    )

    plt.title("Распределение стоимости по регионам")

    save_figure("05_price_by_region.png")


def plot_price_by_rooms(df: pd.DataFrame) -> None:
    """Сравнивает медианную цену по числу комнат."""

    median_prices = (
        df.groupby("Number of rooms")["Price"]
        .median()
        .sort_index()
        / 1_000_000
    )

    plt.figure(figsize=(10, 6))

    median_prices.plot(
        kind="bar",
        color="#4472C4"
    )

    plt.title("Медианная стоимость по количеству комнат")
    plt.xlabel("Количество комнат")
    plt.ylabel("Медианная стоимость, млн руб.")
    plt.xticks(rotation=0)

    save_figure("06_price_by_rooms.png")


def plot_price_by_renovation(df: pd.DataFrame) -> None:
    """Сравнивает медианную цену по типу ремонта."""

    median_prices = (
        df.groupby("Renovation")["Price"]
        .median()
        .sort_values()
        / 1_000_000
    )

    median_prices.index = median_prices.index.map(
        lambda value: {
            "Cosmetic": "Косметический",
            "European-style renovation": "Евроремонт",
            "Without renovation": "Без ремонта",
            "Designer": "Дизайнерский"
        }.get(value, value)
    )

    plt.figure(figsize=(10, 6))

    median_prices.plot(
        kind="barh",
        color="#4472C4"
    )

    plt.title("Медианная стоимость по типу ремонта")
    plt.xlabel("Медианная стоимость, млн руб.")
    plt.ylabel("Тип ремонта")

    save_figure("07_price_by_renovation.png")


def plot_numeric_distributions(df: pd.DataFrame) -> None:
    """Строит распределения числовых признаков."""

    axes = df[NUMERIC_COLUMNS].hist(
        bins=40,
        figsize=(14, 12),
        color="#4472C4",
        edgecolor="white"
    )

    for axis, column in zip(
        axes.flatten(), NUMERIC_COLUMNS
    ):
        axis.set_title(COLUMN_NAMES[column])
        axis.set_ylabel("Количество объектов")

    plt.suptitle(
        "Распределения числовых признаков",
        fontsize=16
    )

    save_figure("08_numeric_distributions.png")


def main() -> None:
    """Выполняет полный разведочный анализ данных."""

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    configure_visualization()

    raw_df = load_dataset(DATA_PATH)

    # Исключаем полные дубликаты из анализа
    df = raw_df.drop_duplicates().reset_index(drop=True)

    print("=" * 60)
    print("РАЗВЕДОЧНЫЙ АНАЛИЗ ДАННЫХ")
    print("=" * 60)

    print(f"Исходное количество записей: {len(raw_df)}")
    print(f"Удалено дубликатов: {len(raw_df) - len(df)}")
    print(f"Уникальных записей: {len(df)}")

    analyze_numeric_features(df)
    analyze_categorical_features(df)
    analyze_data_quality(df)
    analyze_outliers(df)

    print("\nПОСТРОЕНИЕ ГРАФИКОВ")

    plot_price_distribution(df)
    plot_log_price_distribution(df)
    plot_correlation_matrix(df)
    plot_area_price_relationship(df)
    plot_price_by_region(df)
    plot_price_by_rooms(df)
    plot_price_by_renovation(df)
    plot_numeric_distributions(df)

    print("\nАнализ завершён.")
    print(f"Результаты сохранены в: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
