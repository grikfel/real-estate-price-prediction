
"""
Модуль обучения и оптимизации нейронной сети MLP v1.

Тема ВКР:
Разработка интеллектуальной системы прогнозирования
цен на недвижимость.

Автор: Полыця Т. Е.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from features import (
    FEATURES,
    TARGET,
    RANDOM_STATE,
    create_preprocessor
)

from metrics import print_metrics

from model import MLPv1

from train import (
    TrainingConfig,
    TargetScaler,
    set_random_seed,
    create_dataloader,
    train_model,
    save_training_history
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

MODELS_DIR = PROJECT_ROOT / "models" / "mlp_v1"

REPORTS_DIR = PROJECT_ROOT / "reports" / "mlp_v1"


def load_datasets():
    """
    Загрузка обучающей и валидационной выборок.

    Тестовая выборка не используется при подборе
    архитектуры и гиперпараметров.
    """

    train_path = DATA_DIR / "train.csv"

    validation_path = DATA_DIR / "validation.csv"

    for path in (train_path, validation_path):

        if not path.exists():

            raise FileNotFoundError(
                f"Файл не найден: {path}. "
                "Необходимо выполнить src/features.py."
            )

    train_df = pd.read_csv(train_path)

    validation_df = pd.read_csv(validation_path)

    required_columns = FEATURES + [TARGET]

    for name, dataframe in (
        ("Обучающая", train_df),
        ("Валидационная", validation_df)
    ):

        missing_columns = [
            column
            for column in required_columns
            if column not in dataframe.columns
        ]

        if missing_columns:

            raise ValueError(
                f"{name} выборка: отсутствуют столбцы "
                f"{missing_columns}"
            )

    print(
        f"Обучающая выборка: "
        f"{len(train_df):,} объектов"
    )

    print(
        f"Валидационная выборка: "
        f"{len(validation_df):,} объектов"
    )

    return train_df, validation_df


def prepare_data(train_df, validation_df):
    """
    Подготовка признаков и целевой переменной.

    Преобразователи обучаются исключительно
    на обучающей выборке.
    """

    preprocessor = create_preprocessor()

    x_train = preprocessor.fit_transform(
        train_df[FEATURES]
    )

    x_validation = preprocessor.transform(
        validation_df[FEATURES]
    )

    x_train = np.asarray(
        x_train,
        dtype=np.float32
    )

    x_validation = np.asarray(
        x_validation,
        dtype=np.float32
    )

    y_train_original = train_df[TARGET].to_numpy(
        dtype=np.float64
    )

    y_validation_original = (
        validation_df[TARGET].to_numpy(
            dtype=np.float64
        )
    )

    target_scaler = TargetScaler()

    y_train = target_scaler.fit_transform(
        y_train_original
    )

    y_validation = target_scaler.transform(
        y_validation_original
    )

    arrays = (
        x_train,
        x_validation,
        y_train,
        y_validation
    )

    if not all(
        np.isfinite(array).all()
        for array in arrays
    ):

        raise ValueError(
            "После предобработки обнаружены "
            "некорректные числовые значения."
        )

    print("\nРезультаты предобработки:")

    print(f"X_train: {x_train.shape}")

    print(f"X_validation: {x_validation.shape}")

    print(f"y_train: {y_train.shape}")

    print(f"y_validation: {y_validation.shape}")

    print(
        f"Количество входных признаков: "
        f"{x_train.shape[1]}"
    )

    print(
        f"Среднее логарифмированных цен: "
        f"{target_scaler.mean:.6f}"
    )

    print(
        f"Стандартное отклонение: "
        f"{target_scaler.std:.6f}"
    )

    return {
        "x_train": x_train,
        "x_validation": x_validation,
        "y_train": y_train,
        "y_validation": y_validation,
        "y_validation_original": y_validation_original,
        "preprocessor": preprocessor,
        "target_scaler": target_scaler
    }


def get_experiment_configurations():
    """
    Формирование конфигураций экспериментов.
    """

    return [
        {
            "experiment_name": "mlp_v1_exp_01",
            "hidden_dims": (256, 128, 64),
            "dropout": 0.2,
            "learning_rate": 0.001,
            "batch_size": 256
        },
        {
            "experiment_name": "mlp_v1_exp_02",
            "hidden_dims": (256, 128, 64),
            "dropout": 0.1,
            "learning_rate": 0.001,
            "batch_size": 256
        },
        {
            "experiment_name": "mlp_v1_exp_03",
            "hidden_dims": (512, 256, 128),
            "dropout": 0.2,
            "learning_rate": 0.001,
            "batch_size": 256
        },
        {
            "experiment_name": "mlp_v1_exp_04",
            "hidden_dims": (512, 256, 128),
            "dropout": 0.1,
            "learning_rate": 0.0005,
            "batch_size": 128
        }
    ]


def run_experiment(experiment, data):
    """
    Обучение нейронной сети с заданной
    конфигурацией гиперпараметров.
    """

    experiment_name = experiment["experiment_name"]

    print("\n" + "=" * 70)

    print(f"ЭКСПЕРИМЕНТ: {experiment_name}")

    print("=" * 70)

    for name, value in experiment.items():

        print(f"{name}: {value}")

    # Фиксация seed до инициализации весов модели.
    set_random_seed(RANDOM_STATE)

    model = MLPv1(
        input_dim=data["x_train"].shape[1],
        hidden_dims=experiment["hidden_dims"],
        dropout=experiment["dropout"]
    )

    config = TrainingConfig(
        learning_rate=experiment["learning_rate"],
        batch_size=experiment["batch_size"],
        weight_decay=0.0001,
        max_epochs=150,
        patience=15,
        min_delta=0.01,
        huber_delta=1.0,
        scheduler_patience=5,
        scheduler_factor=0.5,
        random_state=RANDOM_STATE
    )

    train_loader = create_dataloader(
        features=data["x_train"],
        targets=data["y_train"],
        batch_size=config.batch_size,
        shuffle=True,
        random_state=config.random_state
    )

    validation_loader = create_dataloader(
        features=data["x_validation"],
        targets=data["y_validation"],
        batch_size=config.batch_size,
        shuffle=False,
        random_state=config.random_state
    )

    print(
        f"\nКоличество обучаемых параметров: "
        f"{model.count_parameters():,}"
    )

    result = train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        target_scaler=data["target_scaler"],
        config=config
    )

    result["experiment_name"] = experiment_name

    result["experiment_config"] = experiment

    result["parameter_count"] = (
        model.count_parameters()
    )

    # Перенос модели на CPU после обучения.
    # Это освобождает память GPU для следующих
    # экспериментов и упрощает сохранение весов.
    result["model"] = model.to("cpu")

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    return result


def create_result_row(result):
    """
    Формирование строки сравнительной таблицы.
    """

    experiment = result["experiment_config"]

    return {
        "experiment_name": result["experiment_name"],
        "hidden_dims": str(
            experiment["hidden_dims"]
        ),
        "dropout": experiment["dropout"],
        "learning_rate": experiment["learning_rate"],
        "batch_size": experiment["batch_size"],
        "parameter_count": result["parameter_count"],
        "best_epoch": result["best_epoch"],
        "epochs_completed": result["epochs_completed"],
        "training_time": result["training_time"],
        "device": result["device"],
        "peak_gpu_memory_mb": (
            result["peak_gpu_memory_mb"]
        ),
        **result["metrics"]
    }


def save_predictions(result, actual_prices, path):
    """
    Сохранение прогнозов валидационной выборки.
    """

    predicted_prices = result["predictions"]

    actual_prices = np.asarray(
        actual_prices,
        dtype=np.float64
    )

    absolute_errors = np.abs(
        actual_prices - predicted_prices
    )

    relative_errors = (
        absolute_errors / actual_prices * 100
    )

    predictions_df = pd.DataFrame({
        "actual_price": actual_prices,
        "predicted_price": predicted_prices,
        "absolute_error": absolute_errors,
        "relative_error_percent": relative_errors,
        "accurate_at_15": relative_errors <= 15
    })

    predictions_df.to_csv(
        path,
        index=False
    )


def save_experiment_results(result, data):
    """
    Сохранение результатов отдельного эксперимента.
    """

    experiment_dir = (
        REPORTS_DIR
        / result["experiment_name"]
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    save_training_history(
        history=result["history"],
        output_dir=experiment_dir,
        best_epoch=result["best_epoch"]
    )

    result_row = create_result_row(result)

    pd.DataFrame([result_row]).to_csv(
        experiment_dir / "metrics.csv",
        index=False
    )

    save_predictions(
        result=result,
        actual_prices=data["y_validation_original"],
        path=experiment_dir / "predictions.csv"
    )

    print(
        f"\nРезультаты эксперимента сохранены: "
        f"{experiment_dir}"
    )


def select_best_experiment(results):
    """
    Выбор лучшей конфигурации по минимальному
    значению MAPE на валидационной выборке.
    """

    if not results:

        raise ValueError(
            "Отсутствуют результаты экспериментов."
        )

    return min(
        results,
        key=lambda result: result["metrics"]["MAPE"]
    )


def save_best_model(result, data):
    """
    Сохранение лучшей модели, преобразователей
    и метаданных для дальнейшего прогнозирования.
    """

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model = result["model"]

    model_config = model.get_config()

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "training_config": result["training_config"],
        "target_scaler": (
            data["target_scaler"].get_params()
        ),
        "features": list(FEATURES),
        "target": TARGET
    }

    model_path = MODELS_DIR / "model.pt"

    torch.save(
        checkpoint,
        model_path
    )

    preprocessor_path = (
        MODELS_DIR / "preprocessor.joblib"
    )

    joblib.dump(
        data["preprocessor"],
        preprocessor_path
    )

    metadata = {
        "model_name": "MLP v1",
        "best_experiment": result["experiment_name"],
        "model_config": model_config,
        "training_config": result["training_config"],
        "parameter_count": result["parameter_count"],
        "best_epoch": result["best_epoch"],
        "epochs_completed": result["epochs_completed"],
        "training_time_seconds": result["training_time"],
        "device": result["device"],
        "peak_gpu_memory_mb": (
            result["peak_gpu_memory_mb"]
        ),
        "validation_metrics": {
            name: float(value)
            for name, value in result["metrics"].items()
        },
        "target_scaler": (
            data["target_scaler"].get_params()
        ),
        "features": list(FEATURES),
        "target": TARGET,
        "pytorch_version": str(torch.__version__)
    }

    metadata_path = MODELS_DIR / "metadata.json"

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4
        )

    save_predictions(
        result=result,
        actual_prices=data["y_validation_original"],
        path=REPORTS_DIR / "best_predictions.csv"
    )

    print("\nСохраненные файлы модели:")

    print(model_path)

    print(preprocessor_path)

    print(metadata_path)


def verify_saved_model(data):
    """
    Проверка загрузки сохраненной нейронной сети
    и выполнения прогнозирования.
    """

    checkpoint = torch.load(
        MODELS_DIR / "model.pt",
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["model_config"]

    restored_model = MLPv1(
        input_dim=config["input_dim"],
        hidden_dims=tuple(config["hidden_dims"]),
        dropout=config["dropout"]
    )

    restored_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    restored_model.eval()

    restored_preprocessor = joblib.load(
        MODELS_DIR / "preprocessor.joblib"
    )

    validation_df = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    sample_features = (
        restored_preprocessor.transform(
            validation_df[FEATURES].head(10)
        )
    )

    sample = torch.as_tensor(
        sample_features,
        dtype=torch.float32
    )

    # Проверка сохраненного преобразователя признаков.
    assert np.allclose(
        sample.numpy(),
        data["x_validation"][:10]
    )

    with torch.no_grad():

        predictions = restored_model(sample)

    scaler = TargetScaler()

    scaler.mean = checkpoint["target_scaler"]["mean"]

    scaler.std = checkpoint["target_scaler"]["std"]

    prices = scaler.inverse_transform(
        predictions.numpy()
    )

    assert prices.shape == (10,)

    assert np.isfinite(prices).all()

    assert np.all(prices >= 0)

    print("\nПроверка сохраненной модели:")

    print("Загрузка весов: OK")

    print("Загрузка преобразователя признаков: OK")

    print("Выполнение прогнозирования: OK")

    print("\nПервые пять прогнозов:")

    for index, price in enumerate(prices[:5], start=1):

        print(
            f"Объект {index}: "
            f"{price:,.2f} руб."
        )


def main():
    """
    Основной сценарий обучения и оптимизации MLP v1.
    """

    print("=" * 70)

    print("ОБУЧЕНИЕ И ОПТИМИЗАЦИЯ MLP V1")

    print("=" * 70)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_df, validation_df = load_datasets()

    data = prepare_data(
        train_df,
        validation_df
    )

    experiments = get_experiment_configurations()

    results = []

    for experiment in experiments:

        result = run_experiment(
            experiment,
            data
        )

        results.append(result)

        save_experiment_results(
            result,
            data
        )

        # Промежуточное сохранение общей таблицы.
        # Результаты завершенных экспериментов
        # сохраняются даже при прерывании обучения.
        results_df = pd.DataFrame([
            create_result_row(item)
            for item in results
        ])

        results_df.to_csv(
            REPORTS_DIR / "all_experiments.csv",
            index=False
        )

    results_df = results_df.sort_values(
        "MAPE",
        ascending=True
    )

    results_df.to_csv(
        REPORTS_DIR / "all_experiments.csv",
        index=False
    )

    print("\n" + "=" * 70)

    print("СРАВНЕНИЕ ЭКСПЕРИМЕНТОВ")

    print("=" * 70)

    display_columns = [
        "experiment_name",
        "MAPE",
        "R2",
        "Acc@15",
        "best_epoch",
        "training_time"
    ]

    print(
        results_df[display_columns].to_string(
            index=False
        )
    )

    best_result = select_best_experiment(results)

    print("\n" + "=" * 70)

    print("ЛУЧШАЯ КОНФИГУРАЦИЯ MLP V1")

    print("=" * 70)

    print(
        f"Эксперимент: "
        f"{best_result['experiment_name']}"
    )

    print(
        f"Архитектура: "
        f"{best_result['experiment_config']['hidden_dims']}"
    )

    print(
        f"Количество параметров: "
        f"{best_result['parameter_count']:,}"
    )

    print(
        f"Лучшая эпоха: "
        f"{best_result['best_epoch']}"
    )

    print_metrics(
        "MLP v1",
        best_result["metrics"]
    )

    pd.DataFrame([
        create_result_row(best_result)
    ]).to_csv(
        REPORTS_DIR / "best_results.csv",
        index=False
    )

    save_best_model(
        best_result,
        data
    )

    verify_saved_model(data)

    print("\n" + "=" * 70)

    print("ВСЕ ЭКСПЕРИМЕНТЫ ЗАВЕРШЕНЫ")

    print("=" * 70)


if __name__ == "__main__":
    main()
