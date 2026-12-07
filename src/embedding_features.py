
"""
Модуль предобработки признаков для нейронных сетей
с обучаемыми векторными представлениями категорий.

Тема ВКР:
Разработка интеллектуальной системы прогнозирования
цен на недвижимость.

Автор: Полыця Т. Е.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import (
    StandardScaler,
    OrdinalEncoder
)

from features import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"


def validate_features(dataframe):
    """
    Проверка наличия необходимых признаков.
    """

    missing_columns = [
        column
        for column in FEATURES
        if column not in dataframe.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Отсутствуют признаки: {missing_columns}"
        )


def prepare_numeric_features(dataframe):
    """
    Подготовка числовых признаков.
    """

    numeric_data = dataframe[
        NUMERIC_FEATURES
    ].copy()

    for column in NUMERIC_FEATURES:

        numeric_data[column] = pd.to_numeric(
            numeric_data[column],
            errors="raise"
        )

    if not np.isfinite(
        numeric_data.to_numpy(dtype=np.float64)
    ).all():

        raise ValueError(
            "Числовые признаки содержат "
            "некорректные значения."
        )

    return numeric_data


def prepare_categorical_features(dataframe):
    """
    Нормализация категориальных признаков.
    """

    categorical_data = dataframe[
        CATEGORICAL_FEATURES
    ].copy()

    for column in CATEGORICAL_FEATURES:

        categorical_data[column] = (
            categorical_data[column]
            .astype("string")
            .fillna("__UNKNOWN__")
            .str.strip()
            .str.replace(
                r"\s+",
                " ",
                regex=True
            )
        )

    return categorical_data


def fit_embedding_preprocessor(train_df):
    """
    Обучение преобразователей признаков.

    Все параметры определяются исключительно
    на обучающей выборке.
    """

    validate_features(train_df)

    numeric_data = prepare_numeric_features(
        train_df
    )

    categorical_data = (
        prepare_categorical_features(train_df)
    )

    numeric_scaler = StandardScaler()

    numeric_scaler.fit(numeric_data)

    # Неизвестные категории получают индекс -1.
    # При преобразовании прибавляется единица,
    # поэтому неизвестные категории получают 0,
    # а известные — индексы от 1 до N.
    categorical_encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=np.int64
    )

    categorical_encoder.fit(
        categorical_data
    )

    cardinalities = [
        len(categories) + 1
        for categories
        in categorical_encoder.categories_
    ]

    preprocessor = {
        "numeric_scaler": numeric_scaler,
        "categorical_encoder": categorical_encoder,
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(
            CATEGORICAL_FEATURES
        ),
        "categorical_cardinalities": cardinalities,
        "unknown_category_index": 0
    }

    return preprocessor


def transform_embedding_features(
    dataframe,
    preprocessor
):
    """
    Преобразование признаков в два массива:

    числовые признаки — float32;
    категориальные индексы — int64.
    """

    validate_features(dataframe)

    numeric_data = prepare_numeric_features(
        dataframe
    )

    categorical_data = (
        prepare_categorical_features(dataframe)
    )

    x_numeric = (
        preprocessor["numeric_scaler"]
        .transform(numeric_data)
        .astype(np.float32)
    )

    x_categorical = (
        preprocessor["categorical_encoder"]
        .transform(categorical_data)
        .astype(np.int64)
        + 1
    )

    if not np.isfinite(x_numeric).all():

        raise ValueError(
            "Некорректные числовые признаки."
        )

    for index, cardinality in enumerate(
        preprocessor["categorical_cardinalities"]
    ):

        values = x_categorical[:, index]

        if np.any(values < 0):

            raise ValueError(
                "Обнаружен отрицательный "
                "индекс категории."
            )

        if np.any(values >= cardinality):

            raise ValueError(
                "Индекс категории превышает "
                "размер embedding-слоя."
            )

    return x_numeric, x_categorical


def get_category_statistics(
    preprocessor,
    x_categorical
):
    """
    Формирование статистики категориальных
    признаков и неизвестных категорий.
    """

    rows = []

    for index, feature in enumerate(
        CATEGORICAL_FEATURES
    ):

        cardinality = preprocessor[
            "categorical_cardinalities"
        ][index]

        unknown_count = int(
            np.sum(
                x_categorical[:, index] == 0
            )
        )

        unknown_percent = (
            unknown_count
            / len(x_categorical)
            * 100
        )

        rows.append({
            "feature": feature,
            "known_categories": cardinality - 1,
            "cardinality": cardinality,
            "unknown_count": unknown_count,
            "unknown_percent": unknown_percent
        })

    return pd.DataFrame(rows)


def print_preprocessing_info(
    preprocessor,
    x_train_numeric,
    x_train_categorical,
    x_validation_numeric,
    x_validation_categorical
):
    """
    Вывод результатов предобработки.
    """

    print("\nРазмерности массивов:")

    print(
        f"X_train_numeric: "
        f"{x_train_numeric.shape}"
    )

    print(
        f"X_train_categorical: "
        f"{x_train_categorical.shape}"
    )

    print(
        f"X_validation_numeric: "
        f"{x_validation_numeric.shape}"
    )

    print(
        f"X_validation_categorical: "
        f"{x_validation_categorical.shape}"
    )

    print("\nТипы данных:")

    print(
        f"Числовые признаки: "
        f"{x_train_numeric.dtype}"
    )

    print(
        f"Категориальные признаки: "
        f"{x_train_categorical.dtype}"
    )

    print("\nРазмерности категориальных признаков:")

    for feature, cardinality in zip(
        CATEGORICAL_FEATURES,
        preprocessor["categorical_cardinalities"]
    ):

        print(
            f"{feature}: "
            f"{cardinality - 1} известных категорий, "
            f"cardinality = {cardinality}"
        )

    print(
        "\nСтатистика категориальных признаков "
        "на валидационной выборке:"
    )

    statistics = get_category_statistics(
        preprocessor,
        x_validation_categorical
    )

    print(
        statistics.to_string(index=False)
    )


def test_unknown_categories(
    dataframe,
    preprocessor
):
    """
    Проверка обработки категорий,
    отсутствующих в обучающей выборке.
    """

    sample = dataframe.head(1).copy()

    for column in CATEGORICAL_FEATURES:

        sample[column] = (
            "__TECHNICAL_TEST_UNKNOWN_CATEGORY__"
        )

    x_numeric, x_categorical = (
        transform_embedding_features(
            sample,
            preprocessor
        )
    )

    assert x_numeric.shape == (
        1,
        len(NUMERIC_FEATURES)
    )

    assert x_categorical.shape == (
        1,
        len(CATEGORICAL_FEATURES)
    )

    assert np.all(x_categorical == 0)

    print(
        "\nПроверка неизвестных категорий: OK"
    )


def main():
    """
    Проверка модуля предобработки.
    """

    print("=" * 70)

    print(
        "ПРЕДОБРАБОТКА ПРИЗНАКОВ "
        "ДЛЯ MLP V2"
    )

    print("=" * 70)

    train_df = pd.read_csv(
        DATA_DIR / "train.csv"
    )

    validation_df = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    preprocessor = (
        fit_embedding_preprocessor(train_df)
    )

    (
        x_train_numeric,
        x_train_categorical
    ) = transform_embedding_features(
        train_df,
        preprocessor
    )

    (
        x_validation_numeric,
        x_validation_categorical
    ) = transform_embedding_features(
        validation_df,
        preprocessor
    )

    print_preprocessing_info(
        preprocessor,
        x_train_numeric,
        x_train_categorical,
        x_validation_numeric,
        x_validation_categorical
    )

    # Проверка отсутствия неизвестных категорий
    # в обучающей выборке.
    assert np.all(x_train_categorical > 0)

    print(
        "\nПроверка обучающей выборки: OK"
    )

    # Проверка стандартизации числовых признаков.
    numeric_means = x_train_numeric.mean(
        axis=0
    )

    assert np.allclose(
        numeric_means,
        0,
        atol=1e-5
    )

    print(
        "Проверка стандартизации: OK"
    )

    test_unknown_categories(
        validation_df,
        preprocessor
    )

    print(
        "\nВсе проверки пройдены успешно."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
