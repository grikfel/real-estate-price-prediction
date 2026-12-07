
"""
Универсальный модуль обучения нейронных сетей.

Тема ВКР:
Разработка интеллектуальной системы прогнозирования
цен на недвижимость.

Автор: Полыця Т. Е.
"""

import copy
import random
import time
from pathlib import Path
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from metrics import calculate_metrics, print_metrics
from model import get_device


@dataclass
class TrainingConfig:
    """
    Конфигурация процесса обучения нейронной сети.
    """

    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 256
    max_epochs: int = 150
    patience: int = 15
    min_delta: float = 0.01
    huber_delta: float = 1.0
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5
    random_state: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def set_random_seed(seed: int = 42):
    """
    Фиксация генераторов случайных чисел
    для воспроизводимости экспериментов.
    """

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TargetScaler:
    """
    Логарифмическое преобразование и стандартизация
    целевой переменной.

    Параметры стандартизации рассчитываются
    исключительно на обучающей выборке.
    """

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, values):
        values = np.asarray(values, dtype=np.float64)

        if not np.isfinite(values).all():
            raise ValueError(
                "Целевая переменная содержит некорректные значения."
            )

        if np.any(values <= 0):
            raise ValueError(
                "Стоимость недвижимости должна быть положительной."
            )

        log_values = np.log1p(values)

        self.mean = float(log_values.mean())
        self.std = float(log_values.std())

        if self.std == 0:
            self.std = 1.0

        return self

    def transform(self, values):
        self.check_fitted()

        values = np.asarray(values, dtype=np.float64)

        transformed = (
            np.log1p(values) - self.mean
        ) / self.std

        return transformed.astype(np.float32)

    def inverse_transform(self, values):
        self.check_fitted()

        values = np.asarray(values, dtype=np.float64)

        log_values = values * self.std + self.mean

        with np.errstate(over="raise", invalid="raise"):
            prices = np.expm1(log_values)

        return np.maximum(prices, 0)

    def fit_transform(self, values):
        return self.fit(values).transform(values)

    def check_fitted(self):
        if self.mean is None or self.std is None:
            raise RuntimeError(
                "Преобразователь целевой переменной не обучен."
            )

    def get_params(self):
        self.check_fitted()

        return {
            "mean": self.mean,
            "std": self.std,
            "transform": "standardized_log1p"
        }


def create_dataloader(
    features,
    targets,
    batch_size: int,
    shuffle: bool = False,
    random_state: int = 42
):
    """
    Создание загрузчика данных для пакетного обучения.

    Поддерживаются как обычные массивы признаков,
    так и наборы массивов для моделей с embeddings.
    """

    if not isinstance(features, (tuple, list)):
        features = (features,)

    feature_tensors = []

    for feature_array in features:

        feature_array = np.asarray(feature_array)

        if np.issubdtype(
            feature_array.dtype,
            np.integer
        ):
            tensor = torch.as_tensor(
                feature_array,
                dtype=torch.long
            )
        else:
            tensor = torch.as_tensor(
                feature_array,
                dtype=torch.float32
            )

        feature_tensors.append(tensor)

    target_tensor = torch.as_tensor(
        np.asarray(targets).reshape(-1),
        dtype=torch.float32
    )

    dataset = TensorDataset(
        *feature_tensors,
        target_tensor
    )

    generator = torch.Generator()
    generator.manual_seed(random_state)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device
):
    """
    Выполнение одной эпохи обучения.
    """

    model.train()

    total_loss = 0.0
    total_objects = 0

    for batch in dataloader:

        inputs = [
            tensor.to(device, non_blocking=True)
            for tensor in batch[:-1]
        ]

        targets = batch[-1].to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        predictions = model(*inputs)

        loss = criterion(predictions, targets)

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Обнаружено некорректное значение функции потерь."
            )

        loss.backward()

        # Ограничение нормы градиентов
        # для повышения стабильности обучения.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        batch_size = targets.size(0)

        total_loss += loss.item() * batch_size
        total_objects += batch_size

    return total_loss / total_objects


@torch.no_grad()
def evaluate_model(
    model,
    dataloader,
    criterion,
    device,
    target_scaler
):
    """
    Оценка модели на валидационной выборке.

    Метрики рассчитываются после обратного
    преобразования стоимости в рубли.
    """

    model.eval()

    total_loss = 0.0
    total_objects = 0

    all_predictions = []
    all_targets = []

    for batch in dataloader:

        inputs = [
            tensor.to(device, non_blocking=True)
            for tensor in batch[:-1]
        ]

        targets = batch[-1].to(
            device,
            non_blocking=True
        )

        predictions = model(*inputs)

        loss = criterion(predictions, targets)

        batch_size = targets.size(0)

        total_loss += loss.item() * batch_size
        total_objects += batch_size

        all_predictions.append(
            predictions.cpu().numpy()
        )

        all_targets.append(
            targets.cpu().numpy()
        )

    predictions = np.concatenate(all_predictions)
    targets = np.concatenate(all_targets)

    predicted_prices = target_scaler.inverse_transform(
        predictions
    )

    actual_prices = target_scaler.inverse_transform(
        targets
    )

    metrics = calculate_metrics(
        actual_prices,
        predicted_prices
    )

    return {
        "loss": total_loss / total_objects,
        "metrics": metrics,
        "predictions": predicted_prices,
        "targets": actual_prices
    }


class EarlyStopping:
    """
    Механизм ранней остановки обучения.

    Критерий улучшения модели —
    снижение MAPE на валидационной выборке.
    """

    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 0.01
    ):
        self.patience = patience
        self.min_delta = min_delta

        self.best_score = float("inf")
        self.reference_score = float("inf")
        self.best_epoch = 0
        self.counter = 0
        self.best_state = None

    def update(
        self,
        score: float,
        model,
        epoch: int
    ):
        if not np.isfinite(score):
            raise RuntimeError(
                "Некорректное значение метрики MAPE."
            )

        # Сохраняем модель при любом улучшении MAPE.
        if score < self.best_score:

            self.best_score = score
            self.best_epoch = epoch

            self.best_state = {
                name: value.detach().cpu().clone()
                for name, value
                in model.state_dict().items()
            }

        # Счетчик сбрасывается только при
        # достаточно существенном улучшении.
        if score < self.reference_score - self.min_delta:

            self.reference_score = score
            self.counter = 0

        else:
            self.counter += 1

        return self.counter >= self.patience

    def restore_best_weights(self, model):

        if self.best_state is None:
            raise RuntimeError(
                "Лучшие веса модели не были сохранены."
            )

        model.load_state_dict(self.best_state)


def train_model(
    model,
    train_loader,
    validation_loader,
    target_scaler,
    config: TrainingConfig
):
    """
    Универсальный алгоритм обучения нейронной сети.
    """

    set_random_seed(config.random_state)

    device = get_device()

    model = model.to(device)

    criterion = nn.HuberLoss(
        delta=config.huber_delta
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
        min_lr=0.000001
    )

    early_stopping = EarlyStopping(
        patience=config.patience,
        min_delta=config.min_delta
    )

    history = []

    print("\n" + "=" * 70)
    print("ОБУЧЕНИЕ НЕЙРОННОЙ СЕТИ")
    print("=" * 70)

    print(f"Устройство: {device}")

    if device.type == "cuda":
        print(
            f"Видеокарта: "
            f"{torch.cuda.get_device_name(0)}"
        )

        torch.cuda.reset_peak_memory_stats()

    print(f"Максимум эпох: {config.max_epochs}")
    print(f"Размер пакета: {config.batch_size}")
    print(f"Learning rate: {config.learning_rate}")

    start_time = time.perf_counter()

    for epoch in range(1, config.max_epochs + 1):

        epoch_start = time.perf_counter()

        current_lr = optimizer.param_groups[0]["lr"]

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device
        )

        validation_result = evaluate_model(
            model,
            validation_loader,
            criterion,
            device,
            target_scaler
        )

        validation_loss = validation_result["loss"]
        metrics = validation_result["metrics"]

        validation_mape = metrics["MAPE"]

        scheduler.step(validation_mape)

        should_stop = early_stopping.update(
            validation_mape,
            model,
            epoch
        )

        epoch_time = time.perf_counter() - epoch_start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": current_lr,
            "epoch_time": epoch_time,
            **metrics
        })

        print(
            f"Эпоха {epoch:03d}/{config.max_epochs} | "
            f"Train Loss: {train_loss:.5f} | "
            f"Val Loss: {validation_loss:.5f} | "
            f"MAPE: {validation_mape:.2f}% | "
            f"R2: {metrics['R2']:.4f} | "
            f"Acc@15: {metrics['Acc@15']:.2f}% | "
            f"LR: {current_lr:.6f}"
        )

        if should_stop:

            print(
                f"\nРанняя остановка на эпохе {epoch}."
            )

            break

    # Восстановление состояния модели,
    # соответствующего минимальному MAPE.
    early_stopping.restore_best_weights(model)

    final_result = evaluate_model(
        model,
        validation_loader,
        criterion,
        device,
        target_scaler
    )

    training_time = time.perf_counter() - start_time

    history_df = pd.DataFrame(history)

    peak_gpu_memory = None

    if device.type == "cuda":

        peak_gpu_memory = (
            torch.cuda.max_memory_allocated()
            / 1024 ** 2
        )

    print("\n" + "=" * 70)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print("=" * 70)

    print(f"Выполнено эпох: {len(history_df)}")

    print(
        f"Лучшая эпоха: "
        f"{early_stopping.best_epoch}"
    )

    print(
        f"Время обучения: "
        f"{training_time:.2f} сек."
    )

    if peak_gpu_memory is not None:

        print(
            f"Пиковое использование памяти "
            f"PyTorch на GPU: "
            f"{peak_gpu_memory:.2f} МБ"
        )

    print_metrics(
        model.get_config()["model_name"],
        final_result["metrics"]
    )

    return {
        "model": model,
        "history": history_df,
        "metrics": final_result["metrics"],
        "predictions": final_result["predictions"],
        "targets": final_result["targets"],
        "best_epoch": early_stopping.best_epoch,
        "epochs_completed": len(history_df),
        "training_time": training_time,
        "device": str(device),
        "peak_gpu_memory_mb": peak_gpu_memory,
        "training_config": config.to_dict()
    }


def save_training_history(
    history: pd.DataFrame,
    output_dir,
    best_epoch: int
):
    """
    Сохранение истории обучения и графиков.
    """

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    history.to_csv(
        output_dir / "training_history.csv",
        index=False
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.dpi": 120,
        "axes.grid": True,
        "grid.alpha": 0.3
    })

    # График изменения функции потерь.
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        history["epoch"],
        history["train_loss"],
        label="Обучающая выборка"
    )

    ax.plot(
        history["epoch"],
        history["validation_loss"],
        label="Валидационная выборка"
    )

    ax.axvline(
        best_epoch,
        linestyle="--",
        color="gray",
        label="Лучшая эпоха"
    )

    ax.set_title("Динамика функции потерь")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Huber Loss")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "01_loss_history.png",
        dpi=200
    )

    plt.close(fig)

    # График изменения MAPE.
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        history["epoch"],
        history["MAPE"],
        label="MAPE"
    )

    ax.axhline(
        20,
        color="red",
        linestyle="--",
        label="Целевое значение: 20%"
    )

    ax.axvline(
        best_epoch,
        color="gray",
        linestyle="--",
        label="Лучшая эпоха"
    )

    ax.set_title("Динамика средней относительной ошибки")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("MAPE, %")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "02_mape_history.png",
        dpi=200
    )

    plt.close(fig)

    # График изменения коэффициента детерминации.
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        history["epoch"],
        history["R2"],
        label="R²"
    )

    ax.axhline(
        0.85,
        color="red",
        linestyle="--",
        label="Целевое значение: 0,85"
    )

    ax.axvline(
        best_epoch,
        color="gray",
        linestyle="--",
        label="Лучшая эпоха"
    )

    ax.set_title("Динамика коэффициента детерминации")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("R²")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "03_r2_history.png",
        dpi=200
    )

    plt.close(fig)

    # График изменения доли точных прогнозов.
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        history["epoch"],
        history["Acc@15"],
        label="Acc@15"
    )

    ax.axhline(
        70,
        color="red",
        linestyle="--",
        label="Целевое значение: 70%"
    )

    ax.axvline(
        best_epoch,
        color="gray",
        linestyle="--",
        label="Лучшая эпоха"
    )

    ax.set_title("Доля прогнозов с ошибкой не более 15%")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Acc@15, %")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "04_accuracy_history.png",
        dpi=200
    )

    plt.close(fig)

    # График изменения скорости обучения.
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        history["epoch"],
        history["learning_rate"]
    )

    ax.set_title("Динамика скорости обучения")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Learning rate")
    ax.set_yscale("log")

    fig.tight_layout()

    fig.savefig(
        output_dir / "05_learning_rate.png",
        dpi=200
    )

    plt.close(fig)

    print(
        f"\nИстория обучения сохранена: "
        f"{output_dir}"
    )


def test_training_components():
    """
    Техническая проверка компонентов модуля.
    """

    print("=" * 60)
    print("ПРОВЕРКА МОДУЛЯ ОБУЧЕНИЯ")
    print("=" * 60)

    config = TrainingConfig()

    print("\nКонфигурация обучения:")

    for name, value in config.to_dict().items():
        print(f"{name}: {value}")

    # Проверка обратимости преобразования цены.
    prices = np.array([
        5_000_000,
        10_000_000,
        15_000_000,
        30_000_000
    ], dtype=np.float64)

    scaler = TargetScaler()

    transformed = scaler.fit_transform(prices)

    restored = scaler.inverse_transform(
        transformed
    )

    assert np.allclose(
        prices,
        restored,
        rtol=1e-6
    )

    print("\nПроверка преобразования цены: OK")

    print(
        f"Среднее логарифма: "
        f"{scaler.mean:.6f}"
    )

    print(
        f"Стандартное отклонение: "
        f"{scaler.std:.6f}"
    )

    # Проверка формирования пакетов данных.
    features = np.ones(
        (4, 10),
        dtype=np.float32
    )

    loader = create_dataloader(
        features,
        transformed,
        batch_size=2
    )

    batch = next(iter(loader))

    assert batch[0].shape == (2, 10)
    assert batch[1].shape == (2,)

    print("Проверка загрузчика данных: OK")

    # Проверка механизма ранней остановки.
    test_model = nn.Linear(10, 1)

    early_stopping = EarlyStopping(
        patience=2,
        min_delta=0.01
    )

    assert not early_stopping.update(
        20.0, test_model, 1
    )

    assert not early_stopping.update(
        18.0, test_model, 2
    )

    assert not early_stopping.update(
        19.0, test_model, 3
    )

    assert early_stopping.update(
        19.5, test_model, 4
    )

    assert early_stopping.best_epoch == 2

    early_stopping.restore_best_weights(
        test_model
    )

    print("Проверка ранней остановки: OK")

    print(f"\nУстройство обучения: {get_device()}")

    print("\nВсе проверки пройдены успешно.")
    print("=" * 60)


if __name__ == "__main__":
    test_training_components()
