
"""
Модуль архитектур нейронных сетей.

Тема ВКР:
Разработка интеллектуальной системы прогнозирования
цен на недвижимость.

Автор: Полыця Т. Е.
"""

import torch
from torch import nn


class MLPv1(nn.Module):
    """
    Многослойный перцептрон для прогнозирования
    стоимости объектов недвижимости.

    Категориальные признаки предварительно
    преобразуются методом One-Hot Encoding.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple = (256, 128, 64),
        dropout: float = 0.2
    ):
        super().__init__()

        if input_dim <= 0:
            raise ValueError(
                "Количество входных признаков должно быть положительным."
            )

        if not hidden_dims or any(dim <= 0 for dim in hidden_dims):
            raise ValueError(
                "Размеры скрытых слоев должны быть положительными."
            )

        if not 0 <= dropout < 1:
            raise ValueError(
                "Dropout должен находиться в диапазоне [0, 1)."
            )

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout

        layers = []
        previous_dim = input_dim

        # Формирование скрытых полносвязных слоев.
        for hidden_dim in hidden_dims:

            layers.append(
                nn.Linear(previous_dim, hidden_dim)
            )

            layers.append(nn.ReLU())

            layers.append(nn.Dropout(dropout))

            previous_dim = hidden_dim

        # Выходной слой для решения задачи регрессии.
        layers.append(nn.Linear(previous_dim, 1))

        self.network = nn.Sequential(*layers)

        self.initialize_weights()

    def initialize_weights(self):
        """
        Инициализация весов нейронной сети.
        """

        linear_layers = [
            layer
            for layer in self.network
            if isinstance(layer, nn.Linear)
        ]

        for layer in linear_layers[:-1]:

            nn.init.kaiming_normal_(
                layer.weight,
                nonlinearity="relu"
            )

            nn.init.zeros_(layer.bias)

        # Инициализация выходного слоя.
        output_layer = linear_layers[-1]

        nn.init.xavier_uniform_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Прямое распространение сигнала.
        """

        return self.network(x).squeeze(-1)

    def count_parameters(self) -> int:
        """
        Подсчет количества обучаемых параметров.
        """

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def get_config(self) -> dict:
        """
        Получение конфигурации архитектуры
        для последующего сохранения модели.
        """

        return {
            "model_name": "MLP v1",
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout
        }


def get_device() -> torch.device:
    """
    Автоматический выбор вычислительного устройства.
    """

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def test_model():
    """
    Проверка корректности архитектуры нейронной сети.

    Синтетический тензор используется исключительно
    для технической проверки размерностей,
    а не для обучения модели.
    """

    torch.manual_seed(42)

    device = get_device()

    print("=" * 60)
    print("ПРОВЕРКА АРХИТЕКТУРЫ MLP V1")
    print("=" * 60)

    print(f"\nУстройство: {device}")

    if device.type == "cuda":
        print(
            f"Видеокарта: {torch.cuda.get_device_name(0)}"
        )

    model = MLPv1(
        input_dim=322,
        hidden_dims=(256, 128, 64),
        dropout=0.2
    ).to(device)

    print("\nАрхитектура модели:")
    print(model)

    print(
        f"\nКоличество обучаемых параметров: "
        f"{model.count_parameters():,}"
    )

    print("\nКонфигурация модели:")
    print(model.get_config())

    # Тестовый пакет из 32 объектов.
    test_input = torch.randn(
        32,
        322,
        device=device
    )

    model.eval()

    with torch.no_grad():
        test_output = model(test_input)

    print(f"\nРазмер входного тензора: {test_input.shape}")
    print(f"Размер выходного тензора: {test_output.shape}")
    print(f"Устройство выходного тензора: {test_output.device}")

    assert test_output.shape == (32,), (
        "Некорректная размерность выходного тензора."
    )

    assert torch.isfinite(test_output).all(), (
        "Обнаружены некорректные значения на выходе модели."
    )

    print("\nВсе проверки пройдены успешно.")
    print("=" * 60)


if __name__ == "__main__":
    test_model()
