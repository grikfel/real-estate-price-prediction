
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


class MLPv2(nn.Module):
    """
    Многослойный перцептрон с обучаемыми
    векторными представлениями категориальных признаков.
    """

    def __init__(
        self,
        num_numeric_features: int,
        categorical_cardinalities: list,
        embedding_dims=None,
        hidden_dims: tuple = (256, 128, 64),
        dropout: float = 0.1
    ):
        super().__init__()

        if num_numeric_features <= 0:
            raise ValueError(
                "Количество числовых признаков "
                "должно быть положительным."
            )

        if not categorical_cardinalities:
            raise ValueError(
                "Не указаны категориальные признаки."
            )

        if any(
            size < 2
            for size in categorical_cardinalities
        ):
            raise ValueError(
                "Некорректное количество категорий."
            )

        if not hidden_dims or any(
            dim <= 0 for dim in hidden_dims
        ):
            raise ValueError(
                "Некорректная конфигурация скрытых слоев."
            )

        if not 0 <= dropout < 1:
            raise ValueError(
                "Dropout должен находиться "
                "в диапазоне [0, 1)."
            )

        self.num_numeric_features = (
            num_numeric_features
        )

        self.categorical_cardinalities = list(
            categorical_cardinalities
        )

        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout

        # Автоматическое определение размерности
        # векторных представлений категорий.
        if embedding_dims is None:

            embedding_dims = [
                min(50, max(2, (size + 1) // 2))
                for size in categorical_cardinalities
            ]

        if len(embedding_dims) != len(
            categorical_cardinalities
        ):
            raise ValueError(
                "Количество размерностей embeddings "
                "не соответствует количеству признаков."
            )

        if any(dim <= 0 for dim in embedding_dims):
            raise ValueError(
                "Размерности embeddings должны "
                "быть положительными."
            )

        self.embedding_dims = list(embedding_dims)

        # Создание отдельного embedding-слоя
        # для каждого категориального признака.
        # Индекс 0 зарезервирован для неизвестных
        # категорий.
        self.embeddings = nn.ModuleList([
            nn.Embedding(
                num_embeddings=cardinality,
                embedding_dim=dimension,
                padding_idx=0
            )
            for cardinality, dimension in zip(
                self.categorical_cardinalities,
                self.embedding_dims
            )
        ])

        # Общая размерность объединенного
        # вектора входных признаков.
        self.input_dim = (
            num_numeric_features
            + sum(self.embedding_dims)
        )

        layers = []

        previous_dim = self.input_dim

        # Формирование полносвязной части сети.
        for hidden_dim in hidden_dims:

            layers.append(
                nn.Linear(
                    previous_dim,
                    hidden_dim
                )
            )

            layers.append(nn.ReLU())

            layers.append(nn.Dropout(dropout))

            previous_dim = hidden_dim

        layers.append(
            nn.Linear(previous_dim, 1)
        )

        self.network = nn.Sequential(*layers)

        self.initialize_weights()

    def initialize_weights(self):
        """
        Инициализация весов полносвязных
        и embedding-слоев.
        """

        for embedding in self.embeddings:

            nn.init.normal_(
                embedding.weight,
                mean=0.0,
                std=0.05
            )

            # Нулевой вектор для неизвестной категории.
            with torch.no_grad():

                embedding.weight[0].zero_()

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

        output_layer = linear_layers[-1]

        nn.init.xavier_uniform_(
            output_layer.weight
        )

        nn.init.zeros_(output_layer.bias)

    def forward(
        self,
        x_numeric: torch.Tensor,
        x_categorical: torch.Tensor
    ) -> torch.Tensor:
        """
        Прямое распространение сигнала.

        Числовые и категориальные признаки
        передаются в модель отдельно.
        """

        embedded_features = []

        for index, embedding in enumerate(
            self.embeddings
        ):

            category_indices = (
                x_categorical[:, index]
            )

            embedded = embedding(
                category_indices
            )

            embedded_features.append(
                embedded
            )

        # Объединение числовых признаков
        # и векторных представлений категорий.
        combined_features = torch.cat(
            [x_numeric] + embedded_features,
            dim=1
        )

        predictions = self.network(
            combined_features
        )

        return predictions.squeeze(-1)

    def count_parameters(self) -> int:
        """
        Подсчет обучаемых параметров модели.
        """

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def get_config(self) -> dict:
        """
        Получение конфигурации архитектуры.
        """

        return {
            "model_name": "MLP v2",
            "num_numeric_features": (
                self.num_numeric_features
            ),
            "categorical_cardinalities": (
                self.categorical_cardinalities
            ),
            "embedding_dims": self.embedding_dims,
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


def test_model_v2():
    """
    Техническая проверка архитектуры MLP v2.

    Размерности категориальных признаков
    в данном тесте являются условными.
    Реальные значения определяются при
    предобработке обучающей выборки.
    """

    torch.manual_seed(42)

    device = get_device()

    print("\n" + "=" * 60)
    print("ПРОВЕРКА АРХИТЕКТУРЫ MLP V2")
    print("=" * 60)

    print(f"\nУстройство: {device}")

    cardinalities = [3, 317, 3, 5]

    model = MLPv2(
        num_numeric_features=7,
        categorical_cardinalities=cardinalities,
        hidden_dims=(256, 128, 64),
        dropout=0.1
    ).to(device)

    print("\nАрхитектура модели:")
    print(model)

    print(
        f"\nРазмерности embeddings: "
        f"{model.embedding_dims}"
    )

    print(
        f"Размерность объединенного вектора: "
        f"{model.input_dim}"
    )

    print(
        f"Количество обучаемых параметров: "
        f"{model.count_parameters():,}"
    )

    print("\nКонфигурация модели:")
    print(model.get_config())

    # Тестовый пакет числовых признаков.
    x_numeric = torch.randn(
        32,
        7,
        device=device
    )

    # Тестовый пакет категориальных индексов.
    categorical_columns = [
        torch.randint(
            low=0,
            high=cardinality,
            size=(32,),
            device=device
        )
        for cardinality in cardinalities
    ]

    x_categorical = torch.stack(
        categorical_columns,
        dim=1
    )

    # Проверка обработки неизвестных категорий.
    x_categorical[0, :] = 0

    model.eval()

    with torch.no_grad():

        predictions = model(
            x_numeric,
            x_categorical
        )

    print(
        f"\nРазмер числовых признаков: "
        f"{x_numeric.shape}"
    )

    print(
        f"Размер категориальных признаков: "
        f"{x_categorical.shape}"
    )

    print(
        f"Размер выходного тензора: "
        f"{predictions.shape}"
    )

    print(
        f"Устройство выходного тензора: "
        f"{predictions.device}"
    )

    assert predictions.shape == (32,)

    assert torch.isfinite(predictions).all()

    for embedding in model.embeddings:

        assert torch.all(
            embedding.weight[0] == 0
        )

    print("\nПроверка неизвестных категорий: OK")

    print("Все проверки MLP v2 пройдены успешно.")
    print("=" * 60)


if __name__ == "__main__":
    test_model()
    test_model_v2()
