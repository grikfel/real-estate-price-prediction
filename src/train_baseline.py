
"""
Модуль обучения базовых моделей машинного обучения.

Автор: Полыця Т. Е.
Тема ВКР: Разработка интеллектуальной системы
прогнозирования цен на недвижимость.
"""

from pathlib import Path
from time import perf_counter
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

from features import (
    FEATURES,
    TARGET,
    RANDOM_STATE,
    create_preprocessor,
    transform_target,
    inverse_transform_target
)

from metrics import (
    calculate_metrics,
    print_metrics
)


# Пути к директориям проекта
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports" / "baseline"


def load_splits() -> tuple:
    """Загружает подготовленные выборки."""

    train_df = pd.read_csv(
        DATA_DIR / "train.csv"
    )

    validation_df = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    test_df = pd.read_csv(
        DATA_DIR / "test.csv"
    )

    return train_df, validation_df, test_df


def prepare_features(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame
) -> tuple:
    """Подготавливает признаки для обучения."""

    preprocessor = create_preprocessor()

    x_train = preprocessor.fit_transform(
        train_df[FEATURES]
    )

    x_validation = preprocessor.transform(
        validation_df[FEATURES]
    )

    y_train = transform_target(
        train_df[TARGET].to_numpy()
    )

    y_validation = (
        validation_df[TARGET].to_numpy()
    )

    return (
        preprocessor,
        x_train,
        x_validation,
        y_train,
        y_validation
    )


def predict_prices(
    model,
    features: np.ndarray
) -> np.ndarray:
    """Преобразует прогноз модели в стоимость."""

    predictions_log = model.predict(features)

    predictions = inverse_transform_target(
        predictions_log
    )

    return np.maximum(predictions, 0)


def get_model_configurations() -> dict:
    """Определяет исследуемые конфигурации моделей."""

    return {
        "Ridge": [
            {
                "alpha": 0.1
            },
            {
                "alpha": 1.0
            },
            {
                "alpha": 10.0
            },
            {
                "alpha": 100.0
            }
        ],

        "HistGradientBoosting": [
            {
                "learning_rate": 0.1,
                "max_iter": 200,
                "max_leaf_nodes": 31,
                "l2_regularization": 0.0
            },
            {
                "learning_rate": 0.05,
                "max_iter": 400,
                "max_leaf_nodes": 31,
                "l2_regularization": 1.0
            },
            {
                "learning_rate": 0.1,
                "max_iter": 300,
                "max_leaf_nodes": 63,
                "l2_regularization": 1.0
            }
        ]
    }


def create_model(
    model_name: str,
    parameters: dict
):
    """Создаёт экземпляр выбранной модели."""

    if model_name == "Ridge":
        return Ridge(**parameters)

    if model_name == "HistGradientBoosting":
        return HistGradientBoostingRegressor(
            random_state=RANDOM_STATE,
            early_stopping=False,
            **parameters
        )

    raise ValueError(
        f"Неизвестная модель: {model_name}"
    )


def train_and_evaluate(
    model_name: str,
    parameters: dict,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray
) -> tuple:
    """Обучает модель и оценивает её качество."""

    model = create_model(
        model_name, parameters
    )

    start_time = perf_counter()

    model.fit(x_train, y_train)

    training_time = (
        perf_counter() - start_time
    )

    start_time = perf_counter()

    predictions = predict_prices(
        model, x_validation
    )

    prediction_time = (
        perf_counter() - start_time
    )

    metrics = calculate_metrics(
        y_validation, predictions
    )

    result = {
        "model": model_name,
        "parameters": parameters,
        **metrics,
        "training_time_sec": training_time,
        "prediction_time_sec": prediction_time,
        "prediction_time_per_object_sec":
            prediction_time / len(x_validation)
    }

    return model, result


def select_best_model(
    model_name: str,
    configurations: list,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray
) -> tuple:
    """Подбирает параметры по минимуму MAPE."""

    best_model = None
    best_result = None

    experiments = []

    for index, parameters in enumerate(
        configurations, start=1
    ):

        print("\n" + "=" * 60)

        print(
            f"{model_name}: эксперимент "
            f"{index}/{len(configurations)}"
        )

        print(f"Параметры: {parameters}")

        model, result = train_and_evaluate(
            model_name,
            parameters,
            x_train,
            y_train,
            x_validation,
            y_validation
        )

        experiments.append(result)

        print(f"MAE: {result['MAE']:,.2f} руб.")
        print(f"MAPE: {result['MAPE']:.2f}%")
        print(f"R2: {result['R2']:.4f}")
        print(f"Acc@15: {result['Acc@15']:.2f}%")

        print(
            f"Время обучения: "
            f"{result['training_time_sec']:.2f} сек."
        )

        if (
            best_result is None
            or result["MAPE"] < best_result["MAPE"]
        ):
            best_model = model
            best_result = result

    return (
        best_model,
        best_result,
        experiments
    )


def save_model(
    model_name: str,
    model,
    preprocessor,
    result: dict
) -> None:
    """Сохраняет модель и параметры обработки."""

    filename = model_name.lower()

    model_directory = MODELS_DIR / filename

    model_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    artifact = {
        "model_name": model_name,
        "model": model,
        "preprocessor": preprocessor,
        "features": FEATURES,
        "target": TARGET,
        "target_transform": "log1p"
    }

    joblib.dump(
        artifact,
        model_directory / "model.joblib"
    )

    with open(
        model_directory / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(
        f"\nМодель сохранена: "
        f"{model_directory}"
    )


def save_predictions(
    model_name: str,
    model,
    x_validation: np.ndarray,
    y_validation: np.ndarray
) -> None:
    """Сохраняет прогнозы валидационной выборки."""

    predictions = predict_prices(
        model, x_validation
    )

    result = pd.DataFrame({
        "actual_price": y_validation,
        "predicted_price": predictions
    })

    result["absolute_error"] = np.abs(
        result["actual_price"]
        - result["predicted_price"]
    )

    result["relative_error_percent"] = (
        result["absolute_error"]
        / result["actual_price"]
        * 100
    )

    result.to_csv(
        REPORTS_DIR /
        f"{model_name.lower()}_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )


def main() -> None:
    """Запускает обучение классических моделей."""

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("ОБУЧЕНИЕ КЛАССИЧЕСКИХ МОДЕЛЕЙ")
    print("=" * 60)

    train_df, validation_df, _ = load_splits()

    (
        preprocessor,
        x_train,
        x_validation,
        y_train,
        y_validation
    ) = prepare_features(
        train_df,
        validation_df
    )

    print(f"Обучающая выборка: {x_train.shape}")
    print(
        f"Валидационная выборка: "
        f"{x_validation.shape}"
    )

    configurations = get_model_configurations()

    all_experiments = []
    best_results = []

    # Наивный прогноз для дополнительного сравнения
    median_price = float(
        train_df[TARGET].median()
    )

    median_predictions = np.full(
        len(y_validation),
        median_price
    )

    median_metrics = calculate_metrics(
        y_validation,
        median_predictions
    )

    best_results.append({
        "model": "Median baseline",
        **median_metrics
    })

    print_metrics(
        "Median baseline",
        median_metrics
    )

    # Обучение и подбор параметров
    for model_name, parameters in configurations.items():

        (
            best_model,
            best_result,
            experiments
        ) = select_best_model(
            model_name,
            parameters,
            x_train,
            y_train,
            x_validation,
            y_validation
        )

        all_experiments.extend(experiments)
        best_results.append(best_result)

        print_metrics(
            model_name,
            {
                key: best_result[key]
                for key in [
                    "MAE",
                    "RMSE",
                    "MAPE",
                    "R2",
                    "Acc@10",
                    "Acc@15",
                    "Acc@20"
                ]
            }
        )

        save_model(
            model_name,
            best_model,
            preprocessor,
            best_result
        )

        save_predictions(
            model_name,
            best_model,
            x_validation,
            y_validation
        )

    # Сохранение результатов экспериментов
    experiments_df = pd.DataFrame(
        all_experiments
    )

    experiments_df.to_csv(
        REPORTS_DIR / "all_experiments.csv",
        index=False,
        encoding="utf-8-sig"
    )

    results_df = pd.DataFrame(
        best_results
    )

    results_df.to_csv(
        REPORTS_DIR / "best_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("ИТОГОВОЕ СРАВНЕНИЕ МОДЕЛЕЙ")
    print("=" * 60)

    comparison_columns = [
        "model",
        "MAE",
        "RMSE",
        "MAPE",
        "R2",
        "Acc@15"
    ]

    print(
        results_df[comparison_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nОбучение успешно завершено.")

    print(
        f"Результаты сохранены в: "
        f"{REPORTS_DIR}"
    )


if __name__ == "__main__":
    main()
