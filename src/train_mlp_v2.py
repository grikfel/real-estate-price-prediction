
"""
Модуль обучения и оптимизации нейронной сети MLP v2
с обучаемыми векторными представлениями категорий.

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
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET,
    RANDOM_STATE
)

from embedding_features import (
    fit_embedding_preprocessor,
    transform_embedding_features,
    get_category_statistics,
    print_preprocessing_info
)

from model import MLPv2

from metrics import print_metrics

from train import (
    TrainingConfig,
    TargetScaler,
    set_random_seed,
    create_dataloader,
    train_model,
    save_training_history
)

from train_mlp_v1 import (
    load_datasets,
    save_predictions,
    select_best_experiment
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

MODELS_DIR = PROJECT_ROOT / "models" / "mlp_v2"

REPORTS_DIR = PROJECT_ROOT / "reports" / "mlp_v2"


def prepare_data(train_df, validation_df):
    """
    Подготовка числовых и категориальных признаков,
    а также целевой переменной.
    """

    preprocessor = fit_embedding_preprocessor(
        train_df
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

    print_preprocessing_info(
        preprocessor,
        x_train_numeric,
        x_train_categorical,
        x_validation_numeric,
        x_validation_categorical
    )

    print(
        f"\nСреднее логарифмированных цен: "
        f"{target_scaler.mean:.6f}"
    )

    print(
        f"Стандартное отклонение: "
        f"{target_scaler.std:.6f}"
    )

    statistics = get_category_statistics(
        preprocessor,
        x_validation_categorical
    )

    statistics.to_csv(
        REPORTS_DIR / "category_statistics.csv",
        index=False
    )

    return {
        "x_train_numeric": x_train_numeric,
        "x_train_categorical": x_train_categorical,
        "x_validation_numeric": x_validation_numeric,
        "x_validation_categorical": (
            x_validation_categorical
        ),
        "y_train": y_train,
        "y_validation": y_validation,
        "y_validation_original": (
            y_validation_original
        ),
        "preprocessor": preprocessor,
        "target_scaler": target_scaler
    }


def get_experiment_configurations():
    """
    Формирование конфигураций экспериментов
    для подбора гиперпараметров MLP v2.
    """

    return [
        {
            "experiment_name": "mlp_v2_exp_01",
            "hidden_dims": (256, 128, 64),
            "embedding_dims": None,
            "dropout": 0.1,
            "learning_rate": 0.001,
            "batch_size": 256
        },
        {
            "experiment_name": "mlp_v2_exp_02",
            "hidden_dims": (256, 128, 64),
            "embedding_dims": [2, 16, 2, 3],
            "dropout": 0.1,
            "learning_rate": 0.001,
            "batch_size": 256
        },
        {
            "experiment_name": "mlp_v2_exp_03",
            "hidden_dims": (256, 128, 64),
            "embedding_dims": [2, 16, 2, 3],
            "dropout": 0.05,
            "learning_rate": 0.0005,
            "batch_size": 256
        },
        {
            "experiment_name": "mlp_v2_exp_04",
            "hidden_dims": (128, 64, 32),
            "embedding_dims": [2, 16, 2, 3],
            "dropout": 0.1,
            "learning_rate": 0.001,
            "batch_size": 256
        }
    ]


def run_experiment(experiment, data):
    """
    Обучение модели с заданной конфигурацией.
    """

    experiment_name = experiment["experiment_name"]

    print("\n" + "=" * 70)
    print(f"ЭКСПЕРИМЕНТ: {experiment_name}")
    print("=" * 70)

    for name, value in experiment.items():

        print(f"{name}: {value}")

    set_random_seed(RANDOM_STATE)

    cardinalities = data["preprocessor"][
        "categorical_cardinalities"
    ]

    model = MLPv2(
        num_numeric_features=len(NUMERIC_FEATURES),
        categorical_cardinalities=cardinalities,
        embedding_dims=experiment["embedding_dims"],
        hidden_dims=experiment["hidden_dims"],
        dropout=experiment["dropout"]
    )

    print(
        f"\nРазмерности embeddings: "
        f"{model.embedding_dims}"
    )

    print(
        f"Размерность входного вектора: "
        f"{model.input_dim}"
    )

    print(
        f"Количество обучаемых параметров: "
        f"{model.count_parameters():,}"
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

    # Передача двух отдельных массивов признаков.
    train_loader = create_dataloader(
        features=(
            data["x_train_numeric"],
            data["x_train_categorical"]
        ),
        targets=data["y_train"],
        batch_size=config.batch_size,
        shuffle=True,
        random_state=config.random_state
    )

    validation_loader = create_dataloader(
        features=(
            data["x_validation_numeric"],
            data["x_validation_categorical"]
        ),
        targets=data["y_validation"],
        batch_size=config.batch_size,
        shuffle=False,
        random_state=config.random_state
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

    result["model_config"] = model.get_config()

    # Перенос модели на CPU после обучения.
    result["model"] = model.to("cpu")

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    return result


def create_result_row(result):
    """
    Формирование строки сравнительной таблицы.
    """

    experiment = result["experiment_config"]

    model_config = result["model_config"]

    return {
        "experiment_name": result["experiment_name"],
        "hidden_dims": str(
            model_config["hidden_dims"]
        ),
        "embedding_dims": str(
            model_config["embedding_dims"]
        ),
        "input_dim": model_config["input_dim"],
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

    pd.DataFrame([
        create_result_row(result)
    ]).to_csv(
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


def save_embeddings(model, preprocessor):
    """
    Сохранение обученных векторных представлений
    категориальных признаков.

    Полученные таблицы могут использоваться
    для дальнейшего анализа категорий.
    """

    embeddings_dir = REPORTS_DIR / "embeddings"

    embeddings_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    encoder = preprocessor[
        "categorical_encoder"
    ]

    for index, feature in enumerate(
        CATEGORICAL_FEATURES
    ):

        weights = (
            model.embeddings[index]
            .weight
            .detach()
            .cpu()
            .numpy()
        )

        categories = [
            "__UNKNOWN__"
        ] + [
            str(category)
            for category in encoder.categories_[index]
        ]

        if len(categories) != len(weights):

            raise ValueError(
                "Количество категорий не соответствует "
                "размеру embedding-матрицы."
            )

        columns = [
            f"embedding_{number + 1}"
            for number in range(weights.shape[1])
        ]

        embeddings_df = pd.DataFrame(
            weights,
            columns=columns
        )

        embeddings_df.insert(
            0,
            "category_index",
            range(len(categories))
        )

        embeddings_df.insert(
            1,
            "category",
            categories
        )

        filename = (
            feature.lower().replace(" ", "_")
            + "_embeddings.csv"
        )

        embeddings_df.to_csv(
            embeddings_dir / filename,
            index=False
        )

    print(
        f"\nВекторные представления сохранены: "
        f"{embeddings_dir}"
    )


def save_best_model(result, data):
    """
    Сохранение лучшей модели, преобразователей,
    конфигурации и результатов обучения.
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
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(
            CATEGORICAL_FEATURES
        ),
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
        "model_name": "MLP v2",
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
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(
            CATEGORICAL_FEATURES
        ),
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

    save_embeddings(
        model,
        data["preprocessor"]
    )

    print("\nСохраненные файлы модели:")

    print(model_path)
    print(preprocessor_path)
    print(metadata_path)


def verify_saved_model(data, best_result):
    """
    Проверка загрузки модели и выполнения
    прогнозирования после восстановления весов.
    """

    checkpoint = torch.load(
        MODELS_DIR / "model.pt",
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["model_config"]

    restored_model = MLPv2(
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

    restored_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    restored_model.eval()

    preprocessor = joblib.load(
        MODELS_DIR / "preprocessor.joblib"
    )

    validation_df = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    sample_df = validation_df.head(10)

    (
        x_numeric,
        x_categorical
    ) = transform_embedding_features(
        sample_df,
        preprocessor
    )

    assert np.allclose(
        x_numeric,
        data["x_validation_numeric"][:10]
    )

    assert np.array_equal(
        x_categorical,
        data["x_validation_categorical"][:10]
    )

    numeric_tensor = torch.as_tensor(
        x_numeric,
        dtype=torch.float32
    )

    categorical_tensor = torch.as_tensor(
        x_categorical,
        dtype=torch.long
    )

    with torch.no_grad():

        predictions = restored_model(
            numeric_tensor,
            categorical_tensor
        )

    scaler = TargetScaler()

    scaler.mean = checkpoint[
        "target_scaler"
    ]["mean"]

    scaler.std = checkpoint[
        "target_scaler"
    ]["std"]

    prices = scaler.inverse_transform(
        predictions.numpy()
    )

    assert prices.shape == (10,)

    assert np.isfinite(prices).all()

    assert np.all(prices >= 0)

    # Сравнение прогнозов до и после
    # сохранения модели.
    assert np.allclose(
        prices,
        best_result["predictions"][:10],
        rtol=1e-4,
        atol=1.0
    )

    print("\nПроверка сохраненной модели:")

    print("Загрузка весов: OK")

    print("Загрузка преобразователей: OK")

    print("Выполнение прогнозирования: OK")

    print("Совпадение прогнозов после загрузки: OK")

    print("\nПервые пять прогнозов:")

    for index, price in enumerate(
        prices[:5],
        start=1
    ):

        print(
            f"Объект {index}: "
            f"{price:,.2f} руб."
        )


def main():
    """
    Основной сценарий обучения и оптимизации MLP v2.
    """

    print("=" * 70)
    print("ОБУЧЕНИЕ И ОПТИМИЗАЦИЯ MLP V2")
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
        "input_dim",
        "parameter_count",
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

    best_result = select_best_experiment(
        results
    )

    print("\n" + "=" * 70)
    print("ЛУЧШАЯ КОНФИГУРАЦИЯ MLP V2")
    print("=" * 70)

    print(
        f"Эксперимент: "
        f"{best_result['experiment_name']}"
    )

    print(
        f"Архитектура: "
        f"{best_result['model_config']['hidden_dims']}"
    )

    print(
        f"Размерности embeddings: "
        f"{best_result['model_config']['embedding_dims']}"
    )

    print(
        f"Размерность входа: "
        f"{best_result['model_config']['input_dim']}"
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
        "MLP v2",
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

    verify_saved_model(
        data,
        best_result
    )

    print("\n" + "=" * 70)
    print("ВСЕ ЭКСПЕРИМЕНТЫ ЗАВЕРШЕНЫ")
    print("=" * 70)


if __name__ == "__main__":
    main()
