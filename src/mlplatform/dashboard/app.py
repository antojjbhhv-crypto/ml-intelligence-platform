"""Streamlit-дашборд: обзор, прогноз спроса, риск дефицита, аномалии, метрики."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from mlplatform.config import get_settings  # noqa: E402
from mlplatform.serving.predictor import ModelService, ModelsNotAvailableError  # noqa: E402

st.set_page_config(page_title="ML Intelligence Platform", page_icon=":bar_chart:", layout="wide")


@st.cache_resource
def load_service() -> ModelService:
    return ModelService(get_settings())


@st.cache_data
def read_json(path_str: str) -> dict | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def read_csv(path_str: str) -> pd.DataFrame | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return pd.read_csv(path)


def fmt(value: object, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


settings = get_settings()
metrics = read_json(str(settings.metrics_path))

st.title("ML Intelligence Platform")
st.caption("Прогноз спроса · риск дефицита · обнаружение аномалий складских операций")

if metrics is None:
    st.error(
        "Метрики не найдены. Запустите обучение:\n\n"
        "`python scripts/generate_data.py` и `python scripts/train_models.py`"
    )
    st.stop()

try:
    service = load_service()
except ModelsNotAvailableError as exc:
    st.error(f"Не удалось загрузить модели: {exc}")
    st.stop()

models = metrics["models"]
demand = models["demand_forecasting"]
stockout = models["stockout_prediction"]
anomaly = models["anomaly_detection"]
dataset = metrics.get("dataset", {})

tab_overview, tab_demand, tab_stockout, tab_anomaly, tab_metrics = st.tabs(
    ["Обзор", "Прогноз спроса", "Риск дефицита", "Аномалии", "Метрики моделей"]
)

# --------------------------------------------------------------------- Обзор
with tab_overview:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Demand: RMSE (test)", fmt(demand["test"]["rmse"], 2), f"baseline {fmt(demand['baseline_test']['rmse'], 2)}")
    col2.metric("Stockout: ROC-AUC (test)", fmt(stockout["test"].get("roc_auc"), 3))
    col3.metric("Anomaly: F1 (test)", fmt(anomaly["test"]["f1"], 3))
    col4.metric("Anomaly: ROC-AUC (test)", fmt(anomaly["test"].get("roc_auc"), 3))

    st.subheader("Модели в продакшене")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Модуль": "Demand Forecasting",
                    "Лучшая модель": demand["best_model"],
                    "Ключевая метрика (test)": f"RMSE {demand['test']['rmse']}",
                    "Версия": demand["version"],
                },
                {
                    "Модуль": "Stockout Prediction",
                    "Лучшая модель": stockout["best_model"],
                    "Ключевая метрика (test)": f"ROC-AUC {stockout['test'].get('roc_auc')}",
                    "Версия": stockout["version"],
                },
                {
                    "Модуль": "Anomaly Detection",
                    "Лучшая модель": anomaly["best_model"],
                    "Ключевая метрика (test)": f"F1 {anomaly['test']['f1']}",
                    "Версия": anomaly["version"],
                },
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Датасет")
    st.write(
        f"Синтетические данные, seed={dataset.get('seed')}: {dataset.get('skus')} SKU × {dataset.get('days')} дней "
        f"({dataset.get('start_date')} — {dataset.get('end_date')}), операций: {dataset.get('operations_rows')}, "
        f"внедрённых аномалий: {dataset.get('anomalies')} ({float(dataset.get('anomaly_rate', 0)):.2%})."
    )

# ------------------------------------------------------------ Прогноз спроса
with tab_demand:
    skus = service.skus_catalog()
    options = {f"{row['sku_id']} — {row['name']}": row["sku_id"] for row in skus}
    left, right = st.columns([1, 3])
    with left:
        selected = st.selectbox("SKU", list(options), key="demand_sku")
        sku_id = options[selected]
        horizon = st.slider("Горизонт прогноза, дней", min_value=1, max_value=14, value=7, key="demand_horizon")
    forecast = pd.DataFrame(service.predict_demand(sku_id, horizon))
    forecast["date"] = pd.to_datetime(forecast["date"])
    forecast = forecast.rename(columns={"predicted_demand": "прогноз"})

    history = pd.DataFrame(service.history_for_sku(sku_id, 30))
    history["date"] = pd.to_datetime(history["date"])
    history = history.rename(columns={"demand": "факт"})[["date", "факт"]]
    combined = pd.concat([history, forecast[["date", "прогноз"]]], ignore_index=True).set_index("date")

    with right:
        st.line_chart(combined, height=320)
        st.caption("Последние 30 дней фактического спроса и рекурсивный прогноз на выбранный горизонт.")

    test_predictions = read_csv(str(settings.reports_dir / "demand_test_predictions.csv"))
    if test_predictions is not None:
        part = test_predictions[test_predictions["sku_id"] == sku_id].sort_values("date")
        if not part.empty:
            st.subheader(f"Факт и прогноз лучшей модели на тестовой выборке: {sku_id}")
            chart = part.set_index("date")[["actual", "predicted"]].rename(
                columns={"actual": "факт", "predicted": "прогноз"}
            )
            st.line_chart(chart, height=300)
            sku_rmse = float(((part["actual"] - part["predicted"]) ** 2).mean() ** 0.5)
            st.caption(f"RMSE на тесте по SKU: {sku_rmse:.2f}")

    st.subheader("Прогноз по дням")
    st.dataframe(forecast.rename(columns={"date": "Дата", "прогноз": "Прогноз, шт"}), hide_index=True, width="stretch")

# -------------------------------------------------------------- Риск дефицита
with tab_stockout:
    table = service.stockout_table()
    counts = table["risk_level"].value_counts().to_dict()
    col1, col2, col3 = st.columns(3)
    col1.metric("Низкий риск", int(counts.get("low", 0)))
    col2.metric("Средний риск", int(counts.get("medium", 0)))
    col3.metric("Высокий риск", int(counts.get("high", 0)))

    risk_filter = st.multiselect(
        "Фильтр по уровню риска",
        ["low", "medium", "high"],
        default=["high", "medium"],
        key="risk_filter",
    )
    shown = table[table["risk_level"].isin(risk_filter)] if risk_filter else table
    st.dataframe(shown, hide_index=True, width="stretch")

    st.subheader("What-if: изменить остаток")
    sku_choice = st.selectbox("SKU", service.known_skus(), key="whatif_sku")
    snapshot = service.stockout_snapshot(sku_choice)
    stock_value = st.number_input(
        "Остаток на конец дня, шт",
        min_value=0.0,
        value=float(snapshot["stock_on_hand"]),
        step=1.0,
        key="whatif_stock",
    )
    result = service.predict_stockout(sku_choice, {"stock_on_hand": float(stock_value)})
    c1, c2, c3 = st.columns(3)
    c1.metric("Вероятность дефицита", f"{result['probability']:.1%}")
    c2.metric("Уровень риска", result["risk_level"])
    c3.metric("Порог срабатывания", f"{result['threshold']:.2f}")
    st.caption(
        f"Запас в днях: {result['features_used']['stock_cover_days']:.1f} · "
        f"срок поставки: {result['features_used']['lead_time_days']:.0f} дн. · "
        f"средний спрос за 7 дней: {result['features_used']['avg_demand_7']:.1f}"
    )

# ------------------------------------------------------------------ Аномалии
with tab_anomaly:
    scores = read_csv(str(settings.reports_dir / "anomaly_test_scores.csv"))
    if scores is None:
        st.info("Нет данных скоринга аномалий. Запустите обучение.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Precision", fmt(anomaly["test"]["precision"], 3))
        col2.metric("Recall", fmt(anomaly["test"]["recall"], 3))
        col3.metric("F1", fmt(anomaly["test"]["f1"], 3))
        col4.metric("ROC-AUC", fmt(anomaly["test"].get("roc_auc"), 3))

        chart_df = scores.copy()
        chart_df["flagged"] = chart_df["flagged"].map({0: "норма", 1: "аномалия"})
        st.scatter_chart(chart_df, x="hour", y="quantity_ratio", color="flagged", height=320)
        st.caption("Отношение количества операции к типичному для пары (SKU, тип операции) по часу суток.")

        by_type = anomaly["test"].get("detection_by_type") or {}
        if by_type:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Тип аномалии": key, "Всего": val["total"], "Обнаружено": val["detected"]}
                        for key, val in by_type.items()
                    ]
                ),
                hide_index=True,
                width="stretch",
            )

        only_flagged = st.checkbox("Показать только операции, помеченные моделью", value=True)
        view = scores[scores["flagged"] == 1] if only_flagged else scores
        st.dataframe(view, hide_index=True, width="stretch", height=320)

# ----------------------------------------------------------- Метрики моделей
with tab_metrics:
    st.subheader("Demand Forecasting")
    st.dataframe(pd.DataFrame(demand["candidates"]), hide_index=True, width="stretch")
    st.write(
        "**Лучшая модель на test:** "
        f"{demand['best_model']} — RMSE {demand['test']['rmse']}, MAE {demand['test']['mae']}, R² {demand['test']['r2']}; "
        f"baseline (спрос неделю назад): RMSE {demand['baseline_test']['rmse']}, MAE {demand['baseline_test']['mae']}."
    )

    st.subheader("Stockout Prediction")
    st.dataframe(pd.DataFrame(stockout["candidates"]), hide_index=True, width="stretch")
    test = stockout["test"]
    st.write(
        f"**Лучшая модель на test:** {stockout['best_model']} — ROC-AUC {test.get('roc_auc')}, "
        f"F1 {test['f1']}, precision {test['precision']}, recall {test['recall']}, порог {test['threshold']}. "
        f"Матрица ошибок: {test['confusion_matrix']}."
    )

    st.subheader("Anomaly Detection")
    st.write(
        f"**Isolation Forest (test):** precision {anomaly['test']['precision']}, recall {anomaly['test']['recall']}, "
        f"F1 {anomaly['test']['f1']}, ROC-AUC {anomaly['test'].get('roc_auc')}; "
        f"обнаружено {anomaly['test']['flagged_total']} операций из {anomaly['test']['n']}. "
        "Метки при обучении не использовались."
    )

    figures_dir = settings.figures_dir
    if figures_dir.exists():
        for figure in sorted(figures_dir.glob("*.png")):
            st.image(str(figure), caption=figure.name)
