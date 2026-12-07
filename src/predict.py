
"""
Универсальный модуль прогнозирования
стоимости объектов недвижимости.

Тема ВКР:
Разработка интеллектуальной системы прогнозирования
цен на недвижимость.

Автор: Полыця Т. Е.
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from features import (
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

from embedding_features import (
    transform_embedding_features
)

from model import MLPv1, MLPv2
from train import TargetScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = PROJECT_ROOT / "models"

DATA_DIR = PROJECT_ROOT / "data" / "processed"

MODEL_NAMES = [
    "Ridge",
    "HistGradientBoosting",
    "MLP v1",
    "MLP v2",
    "Weighted Ensemble"
]


class RealEstatePredictor:
    """
    Единый интерфейс загрузки моделей
    и прогнозирования стоимости недвижимости.
    """

    def __init__(self, models_dir=MODELS_DIR):

        self.models_dir = Path(models_dir)

        self.device = torch.device("cpu")

        self.loaded_models = {}

        self.ensemble_weights = None

    def validate_input(self, dataframe):
        """
        Проверка входных данных.
        """

        if not isinstance(dataframe, pd.DataFrame):

            raise TypeError(
                "Входные данные должны быть DataFrame."
            )

        if dataframe.empty:

            raise ValueError(
                "Входные данные отсутствуют."
            )

        missing = [
            feature
            for feature in FEATURES
            if feature not in dataframe.columns
        ]

        if missing:

            raise ValueError(
                f"Отсутствуют признаки: {missing}"
            )

        result = dataframe[FEATURES].copy()

        for column in NUMERIC_FEATURES:

            result[column] = pd.to_numeric(
                result[column],
                errors="raise"
            )

        if not np.isfinite(
            result[NUMERIC_FEATURES].to_numpy(
                dtype=np.float64
            )
        ).all():

            raise ValueError(
                "Некорректные числовые значения."
            )

        for column in CATEGORICAL_FEATURES:

            if result[column].isna().any():

                raise ValueError(
                    f"Не заполнен признак: {column}"
                )

            result[column] = (
                result[column]
                .astype(str)
                .str.strip()
                .str.replace(
                    r"\s+",
                    " ",
                    regex=True
                )
            )

            if (result[column] == "").any():

                raise ValueError(
                    f"Пустое значение: {column}"
                )

        self.validate_property_parameters(result)

        return result

    def validate_property_parameters(self, dataframe):
        """
        Проверка логической корректности
        характеристик недвижимости.
        """

        checks = [
            (
                dataframe["Area"] <= 0,
                "Общая площадь должна быть положительной."
            ),
            (
                dataframe["Living area"] < 0,
                "Жилая площадь не может быть отрицательной."
            ),
            (
                dataframe["Kitchen area"] < 0,
                "Площадь кухни не может быть отрицательной."
            ),
            (
                dataframe["Living area"] > dataframe["Area"],
                "Жилая площадь превышает общую."
            ),
            (
                dataframe["Kitchen area"] > dataframe["Area"],
                "Площадь кухни превышает общую."
            ),
            (
                (
                    dataframe["Living area"]
                    + dataframe["Kitchen area"]
                ) > dataframe["Area"] + 1.0,
                "Сумма площадей превышает общую площадь."
            ),
            (
                dataframe["Number of rooms"] < 0,
                "Количество комнат не может быть отрицательным."
            ),
            (
                dataframe["Minutes to metro"] < 0,
                "Время до метро не может быть отрицательным."
            ),
            (
                dataframe["Floor"] < 1,
                "Этаж должен быть не меньше единицы."
            ),
            (
                dataframe["Number of floors"] < 1,
                "Количество этажей должно быть положительным."
            ),
            (
                dataframe["Floor"] > dataframe["Number of floors"],
                "Этаж квартиры превышает этажность здания."
            )
        ]

        for mask, message in checks:

            if mask.any():

                raise ValueError(message)

    def load_classical_model(self, model_name):
        """
        Загрузка классической модели
        машинного обучения.
        """

        directories = {
            "Ridge": "ridge",
            "HistGradientBoosting": "histgradientboosting"
        }

        path = (
            self.models_dir
            / directories[model_name]
            / "model.joblib"
        )

        artifact = joblib.load(path)

        self.loaded_models[model_name] = {
            "type": "classical",
            "model": artifact["model"],
            "preprocessor": artifact["preprocessor"]
        }

    def load_neural_model(self, model_name):
        """
        Восстановление архитектуры и весов
        нейронной сети.
        """

        directories = {
            "MLP v1": "mlp_v1",
            "MLP v2": "mlp_v2"
        }

        model_dir = (
            self.models_dir
            / directories[model_name]
        )

        checkpoint = torch.load(
            model_dir / "model.pt",
            map_location=self.device,
            weights_only=True
        )

        config = checkpoint["model_config"]

        if model_name == "MLP v1":

            model = MLPv1(
                input_dim=config["input_dim"],
                hidden_dims=tuple(config["hidden_dims"]),
                dropout=config["dropout"]
            )

        else:

            model = MLPv2(
                num_numeric_features=(
                    config["num_numeric_features"]
                ),
                categorical_cardinalities=(
                    config["categorical_cardinalities"]
                ),
                embedding_dims=config["embedding_dims"],
                hidden_dims=tuple(config["hidden_dims"]),
                dropout=config["dropout"]
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model.to(self.device)

        model.eval()

        preprocessor = joblib.load(
            model_dir / "preprocessor.joblib"
        )

        target_scaler = TargetScaler()

        target_scaler.mean = checkpoint[
            "target_scaler"
        ]["mean"]

        target_scaler.std = checkpoint[
            "target_scaler"
        ]["std"]

        self.loaded_models[model_name] = {
            "type": "neural",
            "model": model,
            "preprocessor": preprocessor,
            "target_scaler": target_scaler
        }

    def load_ensemble(self):
        """
        Загрузка весовых коэффициентов ансамбля.
        """

        path = (
            self.models_dir
            / "ensemble"
            / "metadata.json"
        )

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        weights = metadata["weights"]

        expected_models = {
            "HistGradientBoosting",
            "MLP v1",
            "MLP v2"
        }

        if set(weights) != expected_models:

            raise ValueError(
                "Некорректный состав ансамбля."
            )

        values = np.array(
            list(weights.values()),
            dtype=np.float64
        )

        if not np.isfinite(values).all():

            raise ValueError(
                "Некорректные веса ансамбля."
            )

        if np.any(values < 0):

            raise ValueError(
                "Веса не могут быть отрицательными."
            )

        if not np.isclose(values.sum(), 1.0):

            raise ValueError(
                "Сумма весов должна быть равна единице."
            )

        self.ensemble_weights = weights

    def load_model(self, model_name):
        """
        Загрузка выбранной модели.
        """

        if model_name not in MODEL_NAMES:

            raise ValueError(
                f"Неизвестная модель: {model_name}"
            )

        if model_name == "Weighted Ensemble":

            if self.ensemble_weights is None:

                self.load_ensemble()

            return

        if model_name in self.loaded_models:

            return

        if model_name in [
            "Ridge",
            "HistGradientBoosting"
        ]:

            self.load_classical_model(model_name)

        else:

            self.load_neural_model(model_name)

    def load_all_models(self):
        """
        Предварительная загрузка всех доступных
        моделей из выбранной директории.
        """

        available_models = self.get_available_models()

        if not available_models:
            raise FileNotFoundError(
                "В выбранной директории "
                "не найдены сохраненные модели."
            )

        for model_name in available_models:
            self.load_model(model_name)

            print(f"{model_name}: OK")

    def predict_classical(self, dataframe, model_name):
        """
        Прогнозирование классической моделью.
        """

        artifact = self.loaded_models[model_name]

        features = artifact[
            "preprocessor"
        ].transform(dataframe)

        log_predictions = artifact[
            "model"
        ].predict(features)

        prices = np.expm1(
            np.asarray(
                log_predictions,
                dtype=np.float64
            )
        )

        return prices

    @torch.inference_mode()
    def predict_neural(self, dataframe, model_name):
        """
        Прогнозирование нейронной сетью.
        """

        artifact = self.loaded_models[model_name]

        model = artifact["model"]

        preprocessor = artifact["preprocessor"]

        if model_name == "MLP v1":

            features = preprocessor.transform(
                dataframe
            )

            features = torch.as_tensor(
                features,
                dtype=torch.float32,
                device=self.device
            )

            predictions = model(features)

        else:

            x_numeric, x_categorical = (
                transform_embedding_features(
                    dataframe,
                    preprocessor
                )
            )

            numeric_tensor = torch.as_tensor(
                x_numeric,
                dtype=torch.float32,
                device=self.device
            )

            categorical_tensor = torch.as_tensor(
                x_categorical,
                dtype=torch.long,
                device=self.device
            )

            predictions = model(
                numeric_tensor,
                categorical_tensor
            )

        prices = artifact[
            "target_scaler"
        ].inverse_transform(
            predictions.cpu().numpy()
        )

        return prices

    def predict_ensemble(self, dataframe):
        """
        Вычисление взвешенного прогноза ансамбля.
        """

        predictions = np.zeros(
            len(dataframe),
            dtype=np.float64
        )

        for model_name, weight in (
            self.ensemble_weights.items()
        ):

            if weight == 0:

                continue

            component_predictions = self.predict(
                dataframe,
                model_name
            )

            predictions += (
                weight * component_predictions
            )

        return predictions

    def predict(self, dataframe, model_name):
        """
        Получение прогнозов выбранной модели.
        """

        dataframe = self.validate_input(dataframe)

        self.load_model(model_name)

        if model_name == "Weighted Ensemble":

            predictions = self.predict_ensemble(
                dataframe
            )

        elif model_name in [
            "Ridge",
            "HistGradientBoosting"
        ]:

            predictions = self.predict_classical(
                dataframe,
                model_name
            )

        else:

            predictions = self.predict_neural(
                dataframe,
                model_name
            )

        predictions = np.asarray(
            predictions,
            dtype=np.float64
        ).reshape(-1)

        if predictions.shape != (len(dataframe),):

            raise ValueError(
                "Некорректная размерность прогнозов."
            )

        if not np.isfinite(predictions).all():

            raise ValueError(
                "Модель сформировала некорректный прогноз."
            )

        return np.maximum(predictions, 0)

    def predict_all(self, dataframe):
        """
        Получение прогнозов всех моделей.
        """

        dataframe = self.validate_input(dataframe)

        result = pd.DataFrame(
            index=dataframe.index
        )

        for model_name in self.get_available_models():

            result[model_name] = self.predict(
                dataframe,
                model_name
            )

        return result

    def predict_single(
        self,
        property_data,
        model_name="Weighted Ensemble"
    ):
        """
        Прогнозирование стоимости одного объекта.
        """

        dataframe = pd.DataFrame([
            property_data
        ])

        predictions = self.predict(
            dataframe,
            model_name
        )

        return float(predictions[0])

    def get_available_models(self):
        """
        Определение доступных моделей на основании
        сохраненных файлов в выбранной директории.
        """

        required_files = {
            "Ridge": [
                "ridge/model.joblib"
            ],
            "HistGradientBoosting": [
                "histgradientboosting/model.joblib"
            ],
            "MLP v1": [
                "mlp_v1/model.pt",
                "mlp_v1/preprocessor.joblib"
            ],
            "MLP v2": [
                "mlp_v2/model.pt",
                "mlp_v2/preprocessor.joblib"
            ]
        }

        available_models = []

        for model_name, files in required_files.items():

            if all(
                    (self.models_dir / file).is_file()
                    for file in files
            ):
                available_models.append(model_name)

        ensemble_components = {
            "HistGradientBoosting",
            "MLP v1",
            "MLP v2"
        }

        ensemble_metadata = (
                self.models_dir
                / "ensemble"
                / "metadata.json"
        )

        if (
                ensemble_metadata.is_file()
                and ensemble_components.issubset(
            available_models
        )
        ):
            available_models.append(
                "Weighted Ensemble"
            )

        return available_models


def verify_validation_predictions(predictor, dataframe):
    """
    Сопоставление прогнозов восстановленных моделей
    с ранее сохраненными прогнозами.
    """

    reports_dir = PROJECT_ROOT / "reports"

    files = {
        "Ridge": (
            reports_dir
            / "baseline"
            / "ridge_predictions.csv"
        ),
        "HistGradientBoosting": (
            reports_dir
            / "baseline"
            / "histgradientboosting_predictions.csv"
        ),
        "MLP v1": (
            reports_dir
            / "mlp_v1"
            / "best_predictions.csv"
        ),
        "MLP v2": (
            reports_dir
            / "mlp_v2"
            / "best_predictions.csv"
        ),
        "Weighted Ensemble": (
            reports_dir
            / "ensemble"
            / "best_predictions.csv"
        )
    }

    print("\nПроверка воспроизводимости прогнозов:")

    for model_name, path in files.items():

        reference = pd.read_csv(path)

        expected = reference[
            "predicted_price"
        ].to_numpy(dtype=np.float64)

        actual = predictor.predict(
            dataframe,
            model_name
        )

        if not np.allclose(
            actual,
            expected,
            rtol=1e-4,
            atol=10.0
        ):

            raise AssertionError(
                f"Прогнозы не совпадают: {model_name}"
            )

        print(f"{model_name}: OK")


def measure_prediction_time(predictor, sample):
    """
    Измерение времени прогнозирования
    одного объекта после загрузки моделей.
    """

    rows = []

    for model_name in MODEL_NAMES:

        # Предварительный прогрев.
        predictor.predict(sample, model_name)

        durations = []

        for _ in range(20):

            start = time.perf_counter()

            predictor.predict(
                sample,
                model_name
            )

            duration = (
                time.perf_counter() - start
            )

            durations.append(duration)

        rows.append({
            "model": model_name,
            "mean_time_ms": (
                np.mean(durations) * 1000
            ),
            "median_time_ms": (
                np.median(durations) * 1000
            ),
            "max_time_ms": (
                np.max(durations) * 1000
            ),
            "meets_time_requirement": bool(
                np.max(durations) <= 2.0
            )
        })

    return pd.DataFrame(rows)


def main():
    """
    Функциональное тестирование
    универсального модуля прогнозирования.
    """

    print("=" * 70)
    print("ТЕСТИРОВАНИЕ МОДУЛЯ ПРОГНОЗИРОВАНИЯ")
    print("=" * 70)

    predictor = RealEstatePredictor()

    print("\nЗагрузка моделей:")

    start = time.perf_counter()

    predictor.load_all_models()

    loading_time = (
        time.perf_counter() - start
    )

    print(
        f"\nВремя загрузки всех моделей: "
        f"{loading_time:.4f} с"
    )

    validation_df = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    sample = validation_df.head(1)

    print("\nХарактеристики объекта:")

    print(
        sample[FEATURES]
        .iloc[0]
        .to_string()
    )

    print(
        f"\nФактическая цена: "
        f"{sample['Price'].iloc[0]:,.2f} руб."
    )

    print("\nПрогнозы моделей:")

    for model_name in MODEL_NAMES:

        price = predictor.predict(
            sample,
            model_name
        )[0]

        print(
            f"{model_name}: "
            f"{price:,.2f} руб."
        )

    print("\nПроверка пакетного прогнозирования:")

    predictions = predictor.predict_all(
        validation_df.head(10)
    )

    assert predictions.shape == (10, 5)

    assert np.isfinite(
        predictions.to_numpy()
    ).all()

    print("Пакетное прогнозирование: OK")

    print("\nПроверка некорректных данных:")

    invalid_sample = sample.copy()

    invalid_sample["Area"] = -10

    try:

        predictor.predict(
            invalid_sample,
            "MLP v1"
        )

    except ValueError:

        print("Отрицательная площадь: OK")

    else:

        raise AssertionError(
            "Некорректные данные не были отклонены."
        )

    verify_validation_predictions(
        predictor,
        validation_df
    )

    timing = measure_prediction_time(
        predictor,
        sample
    )

    print("\nВремя прогнозирования одного объекта:")

    print(
        timing.round(3).to_string(index=False)
    )

    output_dir = (
        PROJECT_ROOT
        / "reports"
        / "prediction"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    timing.to_csv(
        output_dir / "prediction_time.csv",
        index=False
    )

    predictions.to_csv(
        output_dir / "sample_predictions.csv",
        index=False
    )

    print("\nВсе проверки пройдены успешно.")

    print("=" * 70)


if __name__ == "__main__":
    main()

