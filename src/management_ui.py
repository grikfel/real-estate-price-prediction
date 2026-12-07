
"""
Графический интерфейс управления
данными и обучением моделей.

Автор: Полыця Т. Е.
"""

from collections import deque

import io
import time
import hashlib
import pandas as pd
import streamlit as st
from features import FEATURES
from predict import RealEstatePredictor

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


def display_experiment_prediction_tab():
    """
    Загрузка и применение моделей,
    сохраненных в пользовательских экспериментах.
    """

    st.subheader("Применение сохраненных моделей")

    st.info(
        "В этом разделе можно загрузить ранее "
        "обученную экспериментальную модель "
        "и получить прогноз стоимости недвижимости. "
        "Основные модели системы не изменяются."
    )

    # Поиск экспериментов с сохраненными моделями.
    experiments = {}

    for path in get_experiments():

        predictor = RealEstatePredictor(
            path / "models"
        )

        available_models = (
            predictor.get_available_models()
        )

        if available_models:

            experiments[path.name] = {
                "path": path,
                "models": available_models
            }

    if not experiments:

        st.warning(
            "Сохраненные экспериментальные модели "
            "отсутствуют. Сначала выполните обучение "
            "на вкладке «Обучение»."
        )

        return

    # Выбор эксперимента.
    experiment_name = st.selectbox(
        "Выберите сохраненный эксперимент",
        list(experiments.keys()),
        key="prediction_experiment"
    )

    experiment = experiments[experiment_name]

    experiment_path = experiment["path"]

    model_name = st.selectbox(
        "Выберите модель для применения",
        experiment["models"],
        key="experiment_prediction_model"
    )

    st.caption(
        f"Источник модели: {experiment_name}"
    )

    # Создание идентификатора выбранной модели.
    model_key = (
        experiment_name,
        model_name
    )

    # Сброс ранее загруженной модели при смене выбора.
    if (
        st.session_state.get(
            "experiment_loaded_model_key"
        ) != model_key
    ):

        st.session_state.pop(
            "experiment_predictor",
            None
        )

        st.session_state.pop(
            "experiment_prediction_result",
            None
        )

        st.session_state.pop(
            "experiment_loaded_model_key",
            None
        )

    # Восстановление сохраненной модели.
    if st.button(
        "Загрузить сохраненную модель",
        type="primary",
        key="load_experiment_model"
    ):

        try:

            start = time.perf_counter()

            predictor = RealEstatePredictor(
                experiment_path / "models"
            )

            predictor.load_model(model_name)

            loading_time = (
                time.perf_counter() - start
            )

            st.session_state[
                "experiment_predictor"
            ] = predictor

            st.session_state[
                "experiment_loaded_model_key"
            ] = model_key

            st.session_state[
                "experiment_loading_time"
            ] = loading_time

            st.session_state.pop(
                "experiment_prediction_result",
                None
            )

        except Exception as error:

            st.error(
                f"Ошибка загрузки модели: {error}"
            )

    predictor = st.session_state.get(
        "experiment_predictor"
    )

    if predictor is None:

        st.caption(
            "Для продолжения загрузите "
            "выбранную модель."
        )

        return

    st.success(
        f"Модель {model_name} успешно загружена."
    )

    st.metric(
        "Время загрузки модели",
        f"{st.session_state['experiment_loading_time']:.3f} с"
    )

    st.divider()

    st.subheader("Прогнозирование стоимости")

    # Формирование шаблона на основе данных
    # выбранного эксперимента.
    train_path = (
        experiment_path
        / "data"
        / "processed"
        / "train.csv"
    )

    if train_path.is_file():

        template = pd.read_csv(
            train_path,
            nrows=5
        )[FEATURES]

        st.download_button(
            "Скачать шаблон входных данных",
            data=dataframe_to_csv(template),
            file_name="prediction_template.csv",
            mime="text/csv",
            key="experiment_template_download"
        )

    st.write(
        "Загрузите CSV-файл, содержащий "
        "11 характеристик недвижимости. "
        "Столбец Price не требуется."
    )

    uploaded = st.file_uploader(
        "Выберите CSV для прогнозирования",
        type=["csv"],
        key="experiment_prediction_upload"
    )

    if uploaded is None:

        st.session_state.pop(
            "experiment_prediction_result",
            None
        )

        return

    try:

        file_bytes = uploaded.getvalue()

        file_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        source_key = (
            experiment_name,
            model_name,
            file_hash
        )

        dataframe = pd.read_csv(
            io.BytesIO(file_bytes),
            sep=None,
            engine="python",
            encoding="utf-8-sig"
        )

        if len(dataframe) > 10000:

            raise ValueError(
                "Допускается не более "
                "10 000 объектов за один запрос."
            )

        validated = predictor.validate_input(
            dataframe
        )

        st.success(
            "Проверка входных данных пройдена."
        )

        st.metric(
            "Количество объектов",
            len(validated)
        )

        st.dataframe(
            validated.head(20),
            use_container_width=True
        )

        saved_result = st.session_state.get(
            "experiment_prediction_result"
        )

        # Исключение отображения устаревших прогнозов.
        if (
            saved_result is not None
            and saved_result["source"] != source_key
        ):

            st.session_state.pop(
                "experiment_prediction_result",
                None
            )

        if st.button(
            "Рассчитать стоимость недвижимости",
            type="primary",
            key="run_experiment_prediction"
        ):

            st.session_state.pop(
                "experiment_prediction_result",
                None
            )

            with st.spinner(
                "Выполняется прогнозирование..."
            ):

                start = time.perf_counter()

                predictions = predictor.predict(
                    validated,
                    model_name
                )

                elapsed = (
                    time.perf_counter() - start
                )

            result = validated.copy()

            result["Predicted price"] = (
                predictions.round(2)
            )

            result["Price per square meter"] = (
                result["Predicted price"]
                / result["Area"]
            ).round(2)

            result["Model"] = model_name

            result["Experiment"] = (
                experiment_name
            )

            st.session_state[
                "experiment_prediction_result"
            ] = {
                "data": result,
                "elapsed": elapsed,
                "source": source_key
            }

        # Результаты сохраняются при перерисовке страницы.
        saved_result = st.session_state.get(
            "experiment_prediction_result"
        )

        if saved_result is not None:

            result = saved_result["data"]

            elapsed = saved_result["elapsed"]

            st.divider()

            st.subheader(
                "Результаты прогнозирования"
            )

            st.success(
                "Прогнозирование успешно завершено."
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Обработано объектов",
                len(result)
            )

            col2.metric(
                "Время прогнозирования",
                f"{elapsed:.3f} с"
            )

            col3.metric(
                "Средняя прогнозная стоимость",
                f"{result['Predicted price'].mean():,.0f} ₽"
                .replace(",", " ")
            )

            st.dataframe(
                result,
                hide_index=True,
                use_container_width=True
            )

            st.download_button(
                "Скачать результаты прогнозирования",
                data=dataframe_to_csv(result),
                file_name=(
                    "experiment_predictions.csv"
                ),
                mime="text/csv",
                key="experiment_result_download"
            )

    except Exception as error:

        st.session_state.pop(
            "experiment_prediction_result",
            None
        )

        st.error(
            f"Ошибка прогнозирования: {error}"
        )

def display_management():
    """Главная страница управления."""

    st.title("Управление данными и моделями")

    tabs = st.tabs([
        "Данные",
        "Обучение",
        "Модели",
        "Применение моделей",
        "Отчеты"
    ])

    with tabs[0]:

        display_data_tab()

    with tabs[1]:

        display_training_tab()

    with tabs[2]:

        display_models_tab()

    with tabs[3]:

        display_experiment_prediction_tab()

    with tabs[4]:

        display_reports_tab()