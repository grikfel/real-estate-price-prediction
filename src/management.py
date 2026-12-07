
"""
Модуль управления данными, обучением
и сохраненными моделями.

Тема ВКР:
Разработка интеллектуальной системы прогнозирования
цен на недвижимость.

Автор: Полыця Т. Е.
"""

import io
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURES, TARGET
from predict import RealEstatePredictor


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

MODELS_DIR = PROJECT_ROOT / "models"

REPORTS_DIR = PROJECT_ROOT / "reports"

WORKSPACE_DIR = PROJECT_ROOT / "workspace"

MODEL_DIRECTORIES = {
    "Ridge": "ridge",
    "HistGradientBoosting": "histgradientboosting",
    "MLP v1": "mlp_v1",
    "MLP v2": "mlp_v2",
    "Weighted Ensemble": "ensemble"
}

TRAINING_SCRIPTS = {
    "Классические модели": "train_baseline.py",
    "MLP v1": "train_mlp_v1.py",
    "MLP v2": "train_mlp_v2.py"
}


def load_saved_dataset(dataset_name):
    """Загрузка сохраненной выборки."""

    allowed_names = [
        "clean",
        "train",
        "validation",
        "test"
    ]

    if dataset_name not in allowed_names:
        raise ValueError("Неизвестная выборка.")

    path = DATA_DIR / f"{dataset_name}.csv"

    return pd.read_csv(path)


def validate_training_dataset(dataframe):
    """Проверка пользовательского набора данных."""

    required_columns = FEATURES + [TARGET]

    missing = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            f"Отсутствуют столбцы: {missing}"
        )

    predictor = RealEstatePredictor()

    features = predictor.validate_input(
        dataframe
    )

    prices = pd.to_numeric(
        dataframe[TARGET],
        errors="raise"
    ).to_numpy(dtype=np.float64)

    if not np.isfinite(prices).all():
        raise ValueError(
            "Обнаружены некорректные цены."
        )

    if np.any(prices <= 0):
        raise ValueError(
            "Цены должны быть положительными."
        )

    result = features.copy()

    result[TARGET] = prices

    result = result.drop_duplicates()

    return result.reset_index(drop=True)


def save_uploaded_dataset(dataframe):
    """Сохранение проверенного набора данных."""

    output_dir = WORKSPACE_DIR / "datasets"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    validated = validate_training_dataset(
        dataframe
    )

    filename = (
        f"dataset_{uuid.uuid4().hex[:12]}.csv"
    )

    path = output_dir / filename

    validated.to_csv(
        path,
        index=False
    )

    return path


def get_saved_datasets():
    """Получение списка пользовательских данных."""

    directory = WORKSPACE_DIR / "datasets"

    if not directory.exists():
        return []

    return sorted(directory.glob("*.csv"))


def create_training_workspace(dataset_path=None):
    """
    Создание изолированной директории эксперимента.
    """

    run_id = (
        time.strftime("%Y%m%d_%H%M%S")
        + "_"
        + uuid.uuid4().hex[:8]
    )

    run_dir = (
        WORKSPACE_DIR / "experiments" / run_id
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    shutil.copytree(
        PROJECT_ROOT / "src",
        run_dir / "src",
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc"
        )
    )

    processed_dir = (
        run_dir / "data" / "processed"
    )

    processed_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if dataset_path is None:

        for name in [
            "train",
            "validation",
            "test"
        ]:

            shutil.copy2(
                DATA_DIR / f"{name}.csv",
                processed_dir / f"{name}.csv"
            )

    else:

        from features import split_dataset

        dataframe = pd.read_csv(dataset_path)

        dataframe = validate_training_dataset(
            dataframe
        )

        if len(dataframe) < 100:

            raise ValueError(
                "Для экспериментального обучения "
                "необходимо не менее 100 записей."
            )

        train_df, validation_df, test_df = (
            split_dataset(dataframe)
        )

        datasets = {
            "train": train_df,
            "validation": validation_df,
            "test": test_df
        }

        for name, dataset in datasets.items():

            dataset.to_csv(
                processed_dir / f"{name}.csv",
                index=False
            )

    return run_dir


def run_training(
    training_type,
    dataset_path=None,
    on_output=None
):
    """Запуск обучения в отдельном процессе."""

    if training_type not in TRAINING_SCRIPTS:

        raise ValueError(
            "Неизвестный тип обучения."
        )

    run_dir = create_training_workspace(
        dataset_path
    )

    script = (
        run_dir
        / "src"
        / TRAINING_SCRIPTS[training_type]
    )

    command = [
        sys.executable,
        "-X",
        "utf8",
        "-u",
        str(script)
    ]

    log_path = run_dir / "training.log"

    start = time.perf_counter()

    with open(
        log_path,
        "w",
        encoding="utf-8"
    ) as log_file:

        with subprocess.Popen(
            command,
            cwd=str(run_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace"
        ) as process:

            for line in process.stdout:

                log_file.write(line)

                log_file.flush()

                if on_output is not None:

                    on_output(line.rstrip())

            return_code = process.wait()

    elapsed = time.perf_counter() - start

    return {
        "success": return_code == 0,
        "return_code": return_code,
        "run_dir": run_dir,
        "log_path": log_path,
        "training_time": elapsed
    }


def get_experiments():
    """Получение списка выполненных экспериментов."""

    directory = WORKSPACE_DIR / "experiments"

    if not directory.exists():
        return []

    return sorted(
        [
            path
            for path in directory.iterdir()
            if path.is_dir()
        ],
        reverse=True
    )


def get_model_inventory():
    """Информация о сохраненных моделях."""

    rows = []

    for model_name, directory in (
        MODEL_DIRECTORIES.items()
    ):

        model_dir = MODELS_DIR / directory

        files = (
            list(model_dir.rglob("*"))
            if model_dir.exists()
            else []
        )

        files = [
            path
            for path in files
            if path.is_file()
        ]

        total_size = sum(
            path.stat().st_size
            for path in files
        )

        rows.append({
            "model": model_name,
            "available": bool(files),
            "file_count": len(files),
            "size_mb": total_size / 1024 ** 2
        })

    return pd.DataFrame(rows)


def create_zip_archive(directory):
    """Создание ZIP-архива в оперативной памяти."""

    directory = Path(directory)

    if not directory.exists():

        raise FileNotFoundError(
            f"Директория не найдена: {directory}"
        )

    buffer = io.BytesIO()

    with zipfile.ZipFile(
        buffer,
        mode="w",
        compression=zipfile.ZIP_DEFLATED
    ) as archive:

        for path in directory.rglob("*"):

            if path.is_file():

                archive.write(
                    path,
                    arcname=path.relative_to(
                        directory
                    )
                )

    return buffer.getvalue()


def export_model(model_name):
    """Экспорт сохраненной модели."""

    if model_name not in MODEL_DIRECTORIES:

        raise ValueError(
            "Неизвестная модель."
        )

    if model_name == "Weighted Ensemble":

        # Для ансамбля необходимы также
        # все его компонентные модели.

        return create_zip_archive(
            MODELS_DIR
        )

    return create_zip_archive(
        MODELS_DIR
        / MODEL_DIRECTORIES[model_name]
    )


def main():
    """Проверка модуля управления."""

    print("=" * 70)
    print("ТЕСТИРОВАНИЕ МОДУЛЯ УПРАВЛЕНИЯ")
    print("=" * 70)

    for name in [
        "train",
        "validation",
        "test"
    ]:

        dataframe = load_saved_dataset(name)

        print(
            f"{name}: {len(dataframe)} записей"
        )

    sample = load_saved_dataset(
        "train"
    ).head(100)

    validated = validate_training_dataset(
        sample
    )

    assert len(validated) == 100

    print("\nПроверка данных: OK")

    inventory = get_model_inventory()

    print("\nСохраненные модели:")

    print(
        inventory.round(3).to_string(
            index=False
        )
    )

    archive = export_model("MLP v1")

    assert zipfile.is_zipfile(
        io.BytesIO(archive)
    )

    print("\nЭкспорт модели: OK")

    print("\nВсе проверки пройдены успешно.")


if __name__ == "__main__":
    main()
