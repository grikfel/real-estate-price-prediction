
"""
Модуль загрузки исходных данных.

Автор: Полыця Т. Е.
Тема ВКР: Разработка интеллектуальной системы
прогнозирования цен на недвижимость.
"""

from pathlib import Path
import shutil

import kagglehub
import pandas as pd


# Идентификатор набора данных на платформе Kaggle
DATASET_ID = "egorkainov/moscow-housing-price-dataset"

# Определение путей к директориям проекта
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"


def download_dataset() -> Path:
    """Загружает исходный набор данных с платформы Kaggle."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("Загрузка набора данных с Kaggle...")

    dataset_path = Path(
        kagglehub.dataset_download(DATASET_ID)
    )

    csv_files = sorted(dataset_path.rglob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            "В загруженном наборе данных отсутствуют CSV-файлы."
        )

    print("Найденные файлы:")

    for file in csv_files:
        print(f" - {file.name}")

    # Копирование исходных файлов в директорию проекта
    for file in csv_files:
        relative_path = file.relative_to(dataset_path)
        destination = RAW_DIR / relative_path

        destination.parent.mkdir(
            parents=True, exist_ok=True
        )

        shutil.copy2(file, destination)

    print(f"\nДанные сохранены в: {RAW_DIR}")

    return RAW_DIR


def load_dataset(file_path: Path) -> pd.DataFrame:
    """Загружает CSV-файл в объект DataFrame."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Файл не найден: {file_path}"
        )

    dataframe = pd.read_csv(file_path)

    return dataframe


def print_dataset_info(dataframe: pd.DataFrame) -> None:
    """Выводит основные характеристики набора данных."""

    print("\n" + "=" * 60)
    print("ОСНОВНАЯ ИНФОРМАЦИЯ О НАБОРЕ ДАННЫХ")
    print("=" * 60)

    print(f"\nКоличество записей: {dataframe.shape[0]}")
    print(f"Количество столбцов: {dataframe.shape[1]}")

    print("\nНазвания столбцов:")

    for column in dataframe.columns:
        print(f" - {column}")

    print("\nПервые пять записей:")
    print(dataframe.head().to_string())

    print("\nТипы данных:")
    print(dataframe.dtypes.to_string())

    print("\nКоличество пропущенных значений:")
    print(dataframe.isnull().sum().to_string())

    print(
        f"\nКоличество дубликатов: "
        f"{dataframe.duplicated().sum()}"
    )


def main() -> None:
    """Выполняет загрузку и первичную проверку данных."""

    dataset_directory = download_dataset()

    csv_files = sorted(
        dataset_directory.rglob("*.csv")
    )

    for file in csv_files:
        print(f"\nАнализ файла: {file.name}")

        dataframe = load_dataset(file)

        print_dataset_info(dataframe)


if __name__ == "__main__":
    main()
