
"""
Модуль предварительной обработки данных.

Автор: Полыця Т. Е.
Тема ВКР: Разработка интеллектуальной системы
прогнозирования цен на недвижимость.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder

from data import load_dataset


# Пути к директориям проекта
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "data.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports" / "preprocessing"

# Фиксированное начальное состояние генератора
RANDOM_STATE = 42

# Допустимая погрешность при проверке площадей
AREA_TOLERANCE = 1.0

# Целевая переменная
TARGET = "Price"

# Числовые входные признаки
NUMERIC_FEATURES = [
    "Minutes to metro",
    "Number of rooms",
    "Area",
    "Living area",
    "Kitchen area",
    "Floor",
    "Number of floors"
]

# Категориальные входные признаки
CATEGORICAL_FEATURES = [
    "Apartment type",
    "Metro station",
    "Region",
    "Renovation"
]

# Полный список входных признаков
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def validate_columns(df: pd.DataFrame) -> None:
    """Проверяет наличие обязательных столбцов."""

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Отсутствуют обязательные столбцы: "
            f"{missing_columns}"
        )


def normalize_categories(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Нормализует текстовые категориальные признаки."""

    result = df.copy()

    for column in CATEGORICAL_FEATURES:
        result[column] = (
            result[column]
            .astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .replace("", pd.NA)
        )

    return result


def convert_numeric_columns(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Преобразует числовые признаки в числовой формат."""

    result = df.copy()

    for column in NUMERIC_FEATURES + [TARGET]:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce"
        )

    result[NUMERIC_FEATURES + [TARGET]] = (
        result[NUMERIC_FEATURES + [TARGET]]
        .replace([np.inf, -np.inf], np.nan)
    )

    return result


def get_invalid_masks(
    df: pd.DataFrame
) -> dict:
    """Формирует условия логической проверки данных."""

    return {
        "invalid_price":
            df[TARGET] <= 0,

        "invalid_area":
            df["Area"] <= 0,

        "invalid_living_area":
            df["Living area"] <= 0,

        "invalid_kitchen_area":
            df["Kitchen area"] <= 0,

        "living_area_exceeds_total":
            df["Living area"] > df["Area"],

        "kitchen_area_exceeds_total":
            df["Kitchen area"] > df["Area"],

        "sum_of_areas_exceeds_total":
            df["Living area"] + df["Kitchen area"]
            > df["Area"] + AREA_TOLERANCE,

        "invalid_floor":
            df["Floor"] <= 0,

        "invalid_number_of_floors":
            df["Number of floors"] <= 0,

        "floor_exceeds_number_of_floors":
            df["Floor"] > df["Number of floors"],

        "invalid_metro_time":
            df["Minutes to metro"] < 0,

        "invalid_number_of_rooms":
            df["Number of rooms"] < 0
    }


def clean_dataset(
    df: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Очищает данные и формирует отчёт об обработке."""

    validate_columns(df)

    result = df[FEATURES + [TARGET]].copy()

    report = {
        "initial_rows": len(result)
    }

    # Удаление полных дубликатов
    before = len(result)

    result = result.drop_duplicates()

    report["exact_duplicates_removed"] = (
        before - len(result)
    )

    # Нормализация категориальных признаков
    report["metro_categories_before"] = int(
        result["Metro station"].nunique()
    )

    result = normalize_categories(result)
    result = convert_numeric_columns(result)

    report["metro_categories_after_normalization"] = int(
        result["Metro station"].nunique()
    )

    # Удаление записей с отсутствующими значениями
    before = len(result)

    result = result.dropna(
        subset=FEATURES + [TARGET]
    )

    report["missing_rows_removed"] = (
        before - len(result)
    )

    # Повторная проверка дубликатов после нормализации
    before = len(result)

    result = result.drop_duplicates()

    report["normalized_duplicates_removed"] = (
        before - len(result)
    )

    # Проверка логической корректности
    invalid_masks = get_invalid_masks(result)

    invalid_mask = pd.Series(
        False,
        index=result.index
    )

    violations = {}

    for name, mask in invalid_masks.items():
        violations[name] = int(mask.sum())

        invalid_mask = invalid_mask | mask

    report["quality_violations"] = violations

    report["invalid_rows_removed"] = int(
        invalid_mask.sum()
    )

    result = result.loc[
        ~invalid_mask
    ].reset_index(drop=True)

    # Итоговая статистика
    report["final_rows"] = len(result)

    report["total_removed"] = (
        report["initial_rows"] - len(result)
    )

    report["retained_percent"] = round(
        len(result) / report["initial_rows"] * 100,
        2
    )

    report["final_metro_categories"] = int(
        result["Metro station"].nunique()
    )

    return result, report


def split_dataset(
    df: pd.DataFrame
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame
]:
    """Разделяет данные в пропорции 70/15/15."""

    train_df, temporary_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    validation_df, test_df = train_test_split(
        temporary_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    return (
        train_df.reset_index(drop=True),
        validation_df.reset_index(drop=True),
        test_df.reset_index(drop=True)
    )


def create_preprocessor() -> ColumnTransformer:
    """Создаёт преобразователь входных признаков."""

    numeric_transformer = StandardScaler()

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )

    return preprocessor


def transform_target(
    values: np.ndarray
) -> np.ndarray:
    """Выполняет логарифмирование стоимости."""

    return np.log1p(
        np.asarray(values, dtype=np.float64)
    )


def inverse_transform_target(
    values: np.ndarray
) -> np.ndarray:
    """Восстанавливает стоимость в рублях."""

    return np.expm1(
        np.asarray(values, dtype=np.float64)
    )


def save_datasets(
    clean_df: pd.DataFrame,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> None:
    """Сохраняет очищенные данные и выборки."""

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    datasets = {
        "clean.csv": clean_df,
        "train.csv": train_df,
        "validation.csv": validation_df,
        "test.csv": test_df
    }

    for filename, dataframe in datasets.items():
        path = PROCESSED_DIR / filename

        dataframe.to_csv(
            path,
            index=False,
            encoding="utf-8-sig"
        )

        print(f"Сохранён файл: {filename}")


def calculate_split_statistics(
    datasets: dict
) -> pd.DataFrame:
    """Вычисляет статистики сформированных выборок."""

    results = []

    total_rows = sum(
        len(df) for df in datasets.values()
    )

    for name, df in datasets.items():
        results.append({
            "Выборка": name,
            "Количество записей": len(df),
            "Доля, %": round(
                len(df) / total_rows * 100, 2
            ),
            "Средняя стоимость": df[TARGET].mean(),
            "Медианная стоимость": df[TARGET].median(),
            "Минимальная стоимость": df[TARGET].min(),
            "Максимальная стоимость": df[TARGET].max()
        })

    return pd.DataFrame(results)


def main() -> None:
    """Выполняет полный цикл подготовки данных."""

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    raw_df = load_dataset(RAW_PATH)

    clean_df, report = clean_dataset(raw_df)

    print("=" * 60)
    print("РЕЗУЛЬТАТЫ ПРЕДОБРАБОТКИ")
    print("=" * 60)

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        )
    )

    # Разделение данных
    train_df, validation_df, test_df = (
        split_dataset(clean_df)
    )

    datasets = {
        "Обучающая": train_df,
        "Валидационная": validation_df,
        "Тестовая": test_df
    }

    statistics = calculate_split_statistics(
        datasets
    )

    print("\nСТАТИСТИКА ВЫБОРОК")

    print(
        statistics.round(2)
        .to_string(index=False)
    )

    # Проверка преобразования входных признаков
    preprocessor = create_preprocessor()

    # Обучаем преобразователь только на train
    x_train = preprocessor.fit_transform(
        train_df[FEATURES]
    )

    x_validation = preprocessor.transform(
        validation_df[FEATURES]
    )

    x_test = preprocessor.transform(
        test_df[FEATURES]
    )

    print("\nРАЗМЕРНОСТЬ ПРИЗНАКОВ")

    print(f"X_train: {x_train.shape}")
    print(f"X_validation: {x_validation.shape}")
    print(f"X_test: {x_test.shape}")

    # Проверка логарифмического преобразования
    y_train = transform_target(
        train_df[TARGET].to_numpy()
    )

    print("\nЦЕЛЕВАЯ ПЕРЕМЕННАЯ")

    print(f"Минимум: {y_train.min():.4f}")
    print(f"Максимум: {y_train.max():.4f}")
    print(f"Среднее: {y_train.mean():.4f}")

    # Сохранение результатов
    save_datasets(
        clean_df,
        train_df,
        validation_df,
        test_df
    )

    report["split_sizes"] = {
        "train": len(train_df),
        "validation": len(validation_df),
        "test": len(test_df)
    }

    report["encoded_feature_count"] = int(
        x_train.shape[1]
    )

    with open(
        REPORTS_DIR / "preprocessing_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4
        )

    statistics.to_csv(
        REPORTS_DIR / "split_statistics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nПредобработка успешно завершена.")


if __name__ == "__main__":
    main()
