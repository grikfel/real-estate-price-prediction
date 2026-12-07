
"""
Пользовательский интерфейс интеллектуальной системы
прогнозирования цен на недвижимость.

Автор: Полыця Т. Е.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent

SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))

from predict import RealEstatePredictor, MODEL_NAMES
from features import FEATURES, CATEGORICAL_FEATURES
from management_ui import display_management


DATA_DIR = PROJECT_ROOT / "data" / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_MODEL = "Weighted Ensemble"

MODEL_DESCRIPTIONS = {
    "Ridge": "Линейная регрессия с L2-регуляризацией.",
    "HistGradientBoosting": (
        "Градиентный бустинг на основе деревьев решений."
    ),
    "MLP v1": (
        "Полносвязная нейронная сеть "
        "с One-Hot Encoding."
    ),
    "MLP v2": (
        "Полносвязная нейронная сеть "
        "с обучаемыми векторными представлениями."
    ),
    "Weighted Ensemble": (
        "Взвешенное объединение прогнозов "
        "HistGradientBoosting, MLP v1 и MLP v2."
    )
}

CATEGORY_TRANSLATIONS = {
    "Moscow": "Москва",
    "Moscow region": "Московская область",
    "Moscow Region": "Московская область",
    "Secondary": "Вторичный рынок",
    "New building": "Новостройка",
    "Cosmetic": "Косметический",
    "European": "Евроремонт",
    "Designer": "Дизайнерский",
    "Without renovation": "Без ремонта"
}


st.set_page_config(
    page_title="RealEstate AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        [data-testid="stSidebar"] hr {
            margin-top: 1.2rem;
            margin-bottom: 1.2rem;
        }

        [data-testid="stMetricValue"] {
            font-size: 2rem;
        }

        .stForm {
            border-radius: 12px;
        }
    </style>
    """,
    unsafe_allow_html=True
)

def format_price(value):
    """Форматирование стоимости в рублях."""

    return f"{value:,.0f}".replace(",", " ") + " ₽"


def translate_category(value):
    """Отображение категорий на русском языке."""

    return CATEGORY_TRANSLATIONS.get(
        value,
        value
    )


@st.cache_resource
def get_predictor():
    """Загрузка и кэширование моделей."""

    predictor = RealEstatePredictor()

    predictor.load_all_models()

    return predictor


@st.cache_data
def load_training_data():
    """Загрузка обучающей выборки."""

    return pd.read_csv(
        DATA_DIR / "train.csv"
    )


@st.cache_data
def load_test_metrics():
    """Загрузка результатов тестирования."""

    return pd.read_csv(
        REPORTS_DIR
        / "evaluation"
        / "test_metrics.csv"
    )


@st.cache_data
def load_validation_metrics():
    """Загрузка результатов валидации."""

    return pd.read_csv(
        REPORTS_DIR
        / "evaluation"
        / "validation_metrics.csv"
    )


def get_model_metrics(model_name):
    """Получение метрик выбранной модели."""

    metrics = load_test_metrics()

    return metrics.loc[
        metrics["model"] == model_name
    ].iloc[0]


def display_model_metrics(model_name):
    """Отображение основных метрик."""

    metrics = get_model_metrics(model_name)

    col1, col2, col3 = st.columns(3)

    col1.metric(
         "MAPE",
    f"{metrics['MAPE']:.2f}%",
    help="Средняя абсолютная процентная ошибка. "
         "Чем меньше значение, тем лучше."
    )

    col2.metric(
        "R²",
        f"{metrics['R2']:.4f}",
        help="Коэффициент детерминации. "
             "Чем ближе значение к единице, тем лучше."
    )

    col3.metric(
        "Acc@15",
    f"{metrics['Acc@15']:.2f}%",
    help="Доля объектов, для которых относительная "
         "ошибка прогнозирования не превышает 15%."
    )

    st.caption(
        "Показатели рассчитаны на тестовой выборке. "
        "Они характеризуют качество модели в целом, "
        "а не гарантированную точность отдельного прогноза."
    )


def display_home():
    """Главная страница приложения."""

    st.title("RealEstate AI")

    st.subheader(
        "Интеллектуальная система "
        "прогнозирования цен на недвижимость"
    )

    st.write(
        "Система предназначена для оценки стоимости "
        "квартир Москвы и Московской области "
        "на основе характеристик объектов "
        "и обученных моделей машинного обучения."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Объектов в датасете", "18 565")

    col2.metric("Входных признаков", "11")

    col3.metric("Доступных моделей", "5")

    col4.metric("Тестовая выборка", "2 785")

    st.divider()

    st.subheader("Основная модель")

    st.write(
        MODEL_DESCRIPTIONS[DEFAULT_MODEL]
    )

    display_model_metrics(DEFAULT_MODEL)

    st.divider()

    st.subheader("Возможности системы")

    st.markdown(
        """
        - Индивидуальное прогнозирование стоимости.
        - Пакетная обработка объектов недвижимости.
        - Сравнение прогнозов различных моделей.
        - Просмотр результатов экспериментального исследования.
        - Экспорт результатов в CSV.
        """
    )

    st.info(
        "Результат является расчетной оценкой цены "
        "на основе исходного датасета, а не официальной "
        "рыночной оценкой или прогнозом будущей динамики цен."
    )


def get_category_options(dataframe, column):
    """Получение известных категорий."""

    return sorted(
        dataframe[column]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


def display_prediction():
    """Страница индивидуального прогнозирования."""

    st.title("Прогнозирование стоимости")

    training_data = load_training_data()

    predictor = get_predictor()

    model_name = st.selectbox(
        "Модель прогнозирования",
        MODEL_NAMES,
        index=MODEL_NAMES.index(DEFAULT_MODEL)
    )

    st.caption(
        MODEL_DESCRIPTIONS[model_name]
    )

    with st.form("prediction_form"):

        st.subheader("Расположение и тип объекта")

        col1, col2 = st.columns(2)

        with col1:

            region = st.selectbox(
                "Регион",
                get_category_options(
                    training_data,
                    "Region"
                ),
                format_func=translate_category
            )

            metro = st.selectbox(
                "Станция метро",
                get_category_options(
                    training_data,
                    "Metro station"
                )
            )

        with col2:

            apartment_type = st.selectbox(
                "Тип недвижимости",
                get_category_options(
                    training_data,
                    "Apartment type"
                ),
                format_func=translate_category
            )

            minutes = st.number_input(
                "Время до метро, мин",
                min_value=0,
                max_value=300,
                value=10,
                step=1
            )

        st.subheader("Характеристики квартиры")

        col1, col2 = st.columns(2)

        with col1:

            area = st.number_input(
                "Общая площадь, м²",
                min_value=1.0,
                value=60.0,
                step=0.1
            )

            living_area = st.number_input(
                "Жилая площадь, м²",
                min_value=0.0,
                value=35.0,
                step=0.1
            )

            floor = st.number_input(
                "Этаж",
                min_value=1,
                value=5,
                step=1
            )

        with col2:

            rooms = st.number_input(
                "Количество комнат",
                min_value=0,
                value=2,
                step=1,
                help="0 — квартира-студия."
            )

            kitchen_area = st.number_input(
                "Площадь кухни, м²",
                min_value=0.0,
                value=12.0,
                step=0.1
            )

            total_floors = st.number_input(
                "Этажность здания",
                min_value=1,
                value=12,
                step=1
            )

        renovation = st.selectbox(
            "Тип ремонта",
            get_category_options(
                training_data,
                "Renovation"
            ),
            format_func=translate_category
        )

        compare_models = st.checkbox(
            "Сравнить прогнозы всех моделей",
            value=True
        )

        submitted = st.form_submit_button(
            "Рассчитать стоимость",
            type="primary",
            use_container_width=True
        )


    if submitted:

        # Удаление предыдущего результата.
        st.session_state.pop(
            "single_prediction_result",
            None
        )

        property_data = {
            "Minutes to metro": minutes,
            "Number of rooms": rooms,
            "Area": area,
            "Living area": living_area,
            "Kitchen area": kitchen_area,
            "Floor": floor,
            "Number of floors": total_floors,
            "Apartment type": apartment_type,
            "Metro station": metro,
            "Region": region,
            "Renovation": renovation
        }

        try:

            start = time.perf_counter()

            price = predictor.predict_single(
                property_data,
                model_name
            )

            elapsed = (
                time.perf_counter() - start
            )

        except Exception as error:

            st.error(
                f"Ошибка прогнозирования: {error}"
            )

            return

        comparison = None

        comparison_error = None

        if compare_models:

            try:

                predictions = predictor.predict_all(
                    pd.DataFrame([property_data])
                )

                comparison = pd.DataFrame({
                    "Модель": list(predictions.columns),
                    "Стоимость, руб.": [
                        float(predictions[name].iloc[0])
                        for name in predictions.columns
                    ]
                })

            except Exception as error:

                comparison_error = str(error)

        # Сохранение результатов в состоянии сессии.
        st.session_state[
            "single_prediction_result"
        ] = {
            "property_data": property_data,
            "model_name": model_name,
            "price": price,
            "elapsed": elapsed,
            "comparison": comparison,
            "comparison_error": comparison_error
        }

    # Восстановление ранее рассчитанного прогноза.
    saved_result = st.session_state.get(
        "single_prediction_result"
    )

    if saved_result is None:

        return

    # Исключение отображения результата другой модели.
    if saved_result["model_name"] != model_name:

        st.session_state.pop(
            "single_prediction_result",
            None
        )

        st.info(
            "Модель прогнозирования изменена. "
            "Выполните новый расчет стоимости."
        )

        return

    property_data = saved_result["property_data"]

    price = saved_result["price"]

    elapsed = saved_result["elapsed"]

    comparison = saved_result["comparison"]

    st.divider()

    st.subheader("Результат прогнозирования")

    st.caption(
        "Отображается результат последнего расчета. "
        "После изменения характеристик объекта "
        "необходимо повторно рассчитать стоимость."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Прогнозируемая стоимость",
        format_price(price)
    )

    col2.metric(
        "Стоимость за м²",
        format_price(
            price / property_data["Area"]
        )
    )

    col3.metric(
        "Время расчета",
        f"{elapsed * 1000:.2f} мс"
    )

    st.caption(
        f"Использованная модель: "
        f"{saved_result['model_name']}"
    )

    display_model_metrics(
        saved_result["model_name"]
    )

    # Отображение характеристик рассчитанного объекта.
    with st.expander("Характеристики рассчитанного объекта"):

        st.dataframe(
            pd.DataFrame([property_data]),
            hide_index=True,
            use_container_width=True
        )

    # Отображение сохраненного сравнения моделей.
    if comparison is not None:

        st.subheader(
            "Сравнение прогнозов моделей"
        )

        st.bar_chart(
            comparison.set_index("Модель")
        )

        st.dataframe(
            comparison.style.format({
                "Стоимость, руб.": "{:,.0f}"
            }),
            hide_index=True,
            use_container_width=True
        )

    if saved_result["comparison_error"] is not None:

        st.warning(
            "Не удалось сравнить модели: "
            + saved_result["comparison_error"]
        )

    result = pd.DataFrame([{
        **property_data,
        "Model": saved_result["model_name"],
        "Predicted price": price,
        "Price per square meter": (
            price / property_data["Area"]
        )
    }])

    st.download_button(
        "Скачать результат",
        data=result.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="prediction.csv",
        mime="text/csv",
        key="single_prediction_download"
    )

    if comparison is not None:

        st.download_button(
            "Скачать сравнение моделей",
            data=comparison.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="model_comparison.csv",
            mime="text/csv",
            key="single_comparison_download"
        )

    if st.button(
        "Очистить результат",
        key="clear_single_prediction"
    ):

        st.session_state.pop(
            "single_prediction_result",
            None
        )

        st.rerun()





def display_batch_prediction():
    """Страница пакетного прогнозирования."""

    st.title("Пакетное прогнозирование")

    st.write(
        "Загрузите CSV-файл с характеристиками "
        "одного или нескольких объектов недвижимости."
    )

    training_data = load_training_data()

    template = training_data[
        FEATURES
    ].head(3)

    st.download_button(
        "Скачать шаблон CSV",
        data=template.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="prediction_template.csv",
        mime="text/csv"
    )

    with st.expander("Обязательные столбцы файла"):

        st.dataframe(
            pd.DataFrame({
                "Название признака": FEATURES
            }),
            hide_index=True
        )

    model_name = st.selectbox(
        "Модель прогнозирования",
        MODEL_NAMES,
        index=MODEL_NAMES.index(DEFAULT_MODEL),
        key="batch_model"
    )

    uploaded_file = st.file_uploader(
        "Загрузить CSV-файл",
        type=["csv"]
    )

    if uploaded_file is None:
        return

    try:

        dataframe = pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python",
            encoding="utf-8-sig"
        )

    except Exception as error:

        st.error(
            f"Не удалось прочитать файл: {error}"
        )

        return

    st.metric(
        "Количество объектов",
        len(dataframe)
    )

    st.dataframe(
        dataframe.head(20),
        use_container_width=True
    )

    if len(dataframe) > 10_000:

        st.error(
            "Допускается не более 10 000 объектов "
            "за одну операцию."
        )

        return

    if st.button(
        "Выполнить прогнозирование",
        type="primary"
    ):

        try:

            predictor = get_predictor()

            start = time.perf_counter()

            with st.spinner(
                "Выполняется прогнозирование..."
            ):

                predictions = predictor.predict(
                    dataframe,
                    model_name
                )

            result = dataframe.copy()

            result["Predicted price"] = predictions

            result["Model"] = model_name

            elapsed = (
                time.perf_counter() - start
            )

            st.session_state["batch_result"] = result

            st.session_state["batch_time"] = elapsed

            st.session_state["batch_source"] = (
                uploaded_file.getvalue(),
                model_name
            )

        except Exception as error:

            st.session_state.pop(
                "batch_result",
                None
            )

            st.error(
                f"Ошибка обработки данных: {error}"
            )

            return

    source = (
        uploaded_file.getvalue(),
        model_name
    )

    if (
        "batch_result" in st.session_state
        and st.session_state.get("batch_source") == source
    ):

        result = st.session_state["batch_result"]

        st.success(
            "Прогнозирование успешно завершено."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Обработано объектов",
            len(result)
        )

        col2.metric(
            "Средняя стоимость",
            format_price(
                result["Predicted price"].mean()
            )
        )

        col3.metric(
            "Время обработки",
            f"{st.session_state['batch_time']:.3f} с"
        )

        st.dataframe(
            result,
            use_container_width=True
        )

        st.download_button(
            "Скачать результаты",
            data=result.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="batch_predictions.csv",
            mime="text/csv"
        )


def display_model_analysis():
    """Страница анализа качества моделей."""

    st.title("Анализ моделей")

    test_metrics = load_test_metrics()

    validation_metrics = load_validation_metrics()

    dataset = st.radio(
        "Выборка",
        ["Валидационная", "Тестовая"],
        horizontal=True
    )

    metrics = (
        test_metrics
        if dataset == "Тестовая"
        else validation_metrics
    )

    columns = [
        "model",
        "MAE",
        "RMSE",
        "MAPE",
        "R2",
        "Acc@10",
        "Acc@15",
        "Acc@20"
    ]

    st.subheader("Сравнительная таблица")

    st.dataframe(
        metrics[columns].style.format({
            "MAE": "{:,.0f}",
            "RMSE": "{:,.0f}",
            "MAPE": "{:.2f}%",
            "R2": "{:.4f}",
            "Acc@10": "{:.2f}%",
            "Acc@15": "{:.2f}%",
            "Acc@20": "{:.2f}%"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Сравнение по метрикам")

    selected_metric = st.selectbox(
        "Метрика",
        [
            "MAPE",
            "R2",
            "MAE",
            "RMSE",
            "Acc@10",
            "Acc@15",
            "Acc@20"
        ]
    )

    st.bar_chart(
        metrics.set_index("model")[
            selected_metric
        ]
    )

    st.divider()

    st.subheader(
        "Результаты экспериментального исследования"
    )

    graph_options = {
        "Сравнение MAPE": (
            "evaluation/01_mape_comparison.png"
        ),
        "Сравнение Acc@15": (
            "evaluation/02_accuracy_comparison.png"
        ),
        "Сравнение R²": (
            "evaluation/03_r2_comparison.png"
        ),
        "Ошибки по ценовым сегментам": (
            "error_analysis/01_segment_mape.png"
        ),
        "Оптимизация ансамбля": (
            "ensemble/01_metric_tradeoff.png"
        ),
        "Веса ансамбля": (
            "ensemble/02_selected_weights.png"
        )
    }

    graph_name = st.selectbox(
        "Выберите график",
        list(graph_options.keys())
    )

    graph_path = (
        REPORTS_DIR / graph_options[graph_name]
    )

    if graph_path.exists():

        st.image(
            str(graph_path),
            use_container_width=True
        )

    else:

        st.warning(
            "Файл графика не найден."
        )

    st.download_button(
        "Скачать таблицу метрик",
        data=metrics.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="model_metrics.csv",
        mime="text/csv"
    )

    st.divider()

    st.subheader("Описание моделей")

    for model_name, description in (
        MODEL_DESCRIPTIONS.items()
    ):

        with st.expander(model_name):

            st.write(description)


def main():
    """Основной сценарий приложения."""

    with st.sidebar:

        st.title("RealEstate AI")

        st.caption(
            "Интеллектуальная оценка недвижимости"
        )

        st.divider()

        page = st.radio(
            "Навигация",
            [
                "Главная",
                "Прогнозирование",
                "Пакетное прогнозирование",
                "Анализ моделей",
                "Управление данными и моделями"
            ],
            label_visibility="collapsed"
        )


        st.divider()

        st.caption("Автор: Полыця Т. Е.")

        st.caption(
            "Направление: Прикладная информатика"
        )

        st.caption(
            "Преддипломная практика, 2026"
        )

    pages = {
        "Главная": display_home,
        "Прогнозирование": display_prediction,
        "Управление данными и моделями": display_management,
        "Пакетное прогнозирование": (
            display_batch_prediction
        ),
        "Анализ моделей": display_model_analysis
    }

    try:

        pages[page]()

    except FileNotFoundError as error:

        st.error(
            f"Не найден необходимый файл: {error}"
        )

    except Exception as error:

        st.error(
            f"Ошибка приложения: {error}"
        )


if __name__ == "__main__":
    main()
