
"""
Графический интерфейс управления
данными и обучением моделей.

Автор: Полыця Т. Е.
"""

from collections import deque

import pandas as pd
import streamlit as st

from management import (
    REPORTS_DIR,
    TRAINING_SCRIPTS,
    MODEL_DIRECTORIES,
    load_saved_dataset,
    validate_training_dataset,
    save_uploaded_dataset,
    get_saved_datasets,
    run_training,
    get_experiments,
    get_model_inventory,
    export_model,
    create_zip_archive
)


def dataframe_to_csv(dataframe):
    """Подготовка CSV для скачивания."""

    return dataframe.to_csv(
        index=False
    ).encode("utf-8-sig")


def display_data_tab():
    """Управление наборами данных."""

    st.subheader("Сохраненные выборки")

    train = load_saved_dataset("train")

    validation = load_saved_dataset(
        "validation"
    )

    test = load_saved_dataset("test")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Обучающая выборка",
        f"{len(train):,}".replace(",", " ")
    )

    col2.metric(
        "Валидационная выборка",
        f"{len(validation):,}".replace(",", " ")
    )

    col3.metric(
        "Тестовая выборка",
        f"{len(test):,}".replace(",", " ")
    )

    dataset_options = {
        "Обучающая": "train",
        "Валидационная": "validation",
        "Тестовая": "test",
        "Полный очищенный набор": "clean"
    }

    selected = st.selectbox(
        "Выберите набор данных",
        list(dataset_options.keys())
    )

    dataset_name = dataset_options[selected]

    dataframe = load_saved_dataset(
        dataset_name
    )

    st.dataframe(
        dataframe.head(100),
        use_container_width=True
    )

    st.caption(
        f"Всего записей: {len(dataframe)}. "
        f"Столбцов: {len(dataframe.columns)}."
    )

    st.download_button(
        "Скачать выбранную выборку",
        data=dataframe_to_csv(dataframe),
        file_name=f"{dataset_name}.csv",
        mime="text/csv"
    )

    st.divider()

    st.subheader(
        "Загрузка собственного набора данных"
    )

    st.write(
        "Файл должен содержать все входные "
        "характеристики недвижимости "
        "и столбец Price."
    )

    uploaded = st.file_uploader(
        "Выберите обучающий CSV-файл",
        type=["csv"],
        key="training_dataset_upload"
    )

    if uploaded is not None:

        try:

            uploaded_df = pd.read_csv(
                uploaded,
                sep=None,
                engine="python",
                encoding="utf-8-sig"
            )

            validated = (
                validate_training_dataset(
                    uploaded_df
                )
            )

            st.success(
                "Проверка данных пройдена."
            )

            st.metric(
                "Корректных записей",
                len(validated)
            )

            st.dataframe(
                validated.head(20),
                use_container_width=True
            )

            if st.button(
                "Сохранить набор данных",
                type="primary"
            ):

                path = save_uploaded_dataset(
                    validated
                )

                st.success(
                    f"Данные сохранены: {path.name}"
                )

        except Exception as error:

            st.error(
                f"Ошибка проверки данных: {error}"
            )

    st.subheader(
        "Пользовательские наборы данных"
    )

    saved = get_saved_datasets()

    if not saved:

        st.info(
            "Пользовательские наборы "
            "пока отсутствуют."
        )

    else:

        for path in saved:

            st.download_button(
                path.name,
                data=path.read_bytes(),
                file_name=path.name,
                mime="text/csv",
                key=f"dataset_{path.name}"
            )


def display_training_tab():
    """Интерфейс экспериментального обучения."""

    st.subheader("Обучение моделей")

    st.info(
        "Эксперименты выполняются отдельно "
        "от основных моделей системы. "
        "Результаты итогового тестирования "
        "не перезаписываются."
    )

    training_type = st.selectbox(
        "Тип модели",
        list(TRAINING_SCRIPTS.keys())
    )

    dataset_options = {
        "Исходная обучающая выборка": None
    }

    for path in get_saved_datasets():

        dataset_options[path.name] = path

    selected_dataset = st.selectbox(
        "Источник обучающих данных",
        list(dataset_options.keys())
    )

    st.caption(
        "Используются ранее реализованные "
        "алгоритмы обучения и подбора "
        "гиперпараметров."
    )

    confirmed = st.checkbox(
        "Подтверждаю запуск обучения"
    )

    if st.button(
        "Запустить обучение",
        type="primary",
        disabled=not confirmed
    ):

        output = st.empty()

        lines = deque(maxlen=30)

        def update_output(line):

            lines.append(line)

            output.code(
                "\n".join(lines),
                language="text"
            )

        try:

            with st.spinner(
                "Выполняется обучение моделей..."
            ):

                result = run_training(
                    training_type=training_type,
                    dataset_path=dataset_options[
                        selected_dataset
                    ],
                    on_output=update_output
                )

            if result["success"]:

                st.success(
                    "Обучение успешно завершено."
                )

                st.metric(
                    "Время обучения",
                    f"{result['training_time']:.2f} с"
                )

            else:

                st.error(
                    "Обучение завершилось с ошибкой. "
                    f"Код: {result['return_code']}"
                )

            st.caption(
                f"Эксперимент: "
                f"{result['run_dir'].name}"
            )

        except Exception as error:

            st.error(
                f"Ошибка обучения: {error}"
            )

    st.divider()

    st.subheader("История экспериментов")

    experiments = get_experiments()

    if not experiments:

        st.info(
            "Эксперименты через интерфейс "
            "еще не проводились."
        )

        return

    experiment = st.selectbox(
        "Выберите эксперимент",
        experiments,
        format_func=lambda path: path.name
    )

    log_path = experiment / "training.log"

    if log_path.exists():

        with st.expander("Журнал обучения"):

            st.code(
                log_path.read_text(
                    encoding="utf-8"
                )[-15000:],
                language="text"
            )

        st.download_button(
            "Скачать журнал обучения",
            data=log_path.read_bytes(),
            file_name="training.log",
            mime="text/plain"
        )

    reports = experiment / "reports"

    if reports.exists():

        metrics_files = sorted(
            reports.rglob("best_results.csv")
        )

        for path in metrics_files:

            st.caption(
                str(path.relative_to(reports))
            )

            st.dataframe(
                pd.read_csv(path),
                use_container_width=True
            )

        st.download_button(
            "Скачать результаты эксперимента",
            data=create_zip_archive(reports),
            file_name="experiment_reports.zip",
            mime="application/zip"
        )

    models = experiment / "models"

    if models.exists():

        st.download_button(
            "Скачать обученные модели",
            data=create_zip_archive(models),
            file_name="trained_models.zip",
            mime="application/zip"
        )


def display_models_tab():
    """Просмотр сохраненных моделей."""

    st.subheader("Основные модели системы")

    inventory = get_model_inventory()

    inventory["available"] = (
        inventory["available"].map({
            True: "Доступна",
            False: "Отсутствует"
        })
    )

    inventory = inventory.rename(
        columns={
            "model": "Модель",
            "available": "Статус",
            "file_count": "Количество файлов",
            "size_mb": "Размер, МБ"
        }
    )

    st.dataframe(
        inventory.round(3),
        hide_index=True,
        use_container_width=True
    )

    model_name = st.selectbox(
        "Модель для экспорта",
        list(MODEL_DIRECTORIES.keys())
    )

    try:

        archive = export_model(model_name)

        st.download_button(
            "Скачать модель",
            data=archive,
            file_name=(
                MODEL_DIRECTORIES[model_name]
                + ".zip"
            ),
            mime="application/zip"
        )

    except Exception as error:

        st.error(
            f"Ошибка экспорта: {error}"
        )

    st.caption(
        "Архив содержит сохраненные параметры "
        "модели и необходимые преобразователи. "
        "Для ансамбля экспортируются также "
        "компонентные модели."
    )


def display_reports_tab():
    """Просмотр и экспорт отчетов."""

    st.subheader(
        "Результаты экспериментального исследования"
    )

    files = sorted(
        REPORTS_DIR.rglob("*.csv")
    )

    if not files:

        st.info("Отчеты отсутствуют.")

        return

    selected = st.selectbox(
        "Выберите отчет",
        files,
        format_func=lambda path: str(
            path.relative_to(REPORTS_DIR)
        )
    )

    dataframe = pd.read_csv(selected)

    st.dataframe(
        dataframe.head(500),
        use_container_width=True
    )

    st.caption(
        f"Всего строк: {len(dataframe)}"
    )

    st.download_button(
        "Скачать выбранный отчет",
        data=selected.read_bytes(),
        file_name=selected.name,
        mime="text/csv"
    )


def display_management():
    """Главная страница управления."""

    st.title("Управление данными и моделями")

    tabs = st.tabs([
        "Данные",
        "Обучение",
        "Модели",
        "Отчеты"
    ])

    with tabs[0]:

        display_data_tab()

    with tabs[1]:

        display_training_tab()

    with tabs[2]:

        display_models_tab()

    with tabs[3]:

        display_reports_tab()
