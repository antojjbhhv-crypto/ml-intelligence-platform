"""Построение статических графиков по результатам обучения."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

COLOR_ACTUAL = "#1f77b4"
COLOR_PREDICTED = "#d62728"
COLOR_BASELINE = "#7f7f7f"


def _save_figure(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _demand_forecast_plot(reports_dir: Path, figures_dir: Path) -> list[Path]:
    predictions_path = reports_dir / "demand_test_predictions.csv"
    if not predictions_path.exists():
        return []
    df = pd.read_csv(predictions_path, parse_dates=["date"])
    top_skus = df.groupby("sku_id")["actual"].sum().sort_values(ascending=False).head(2).index.tolist()
    fig, axes = plt.subplots(len(top_skus), 1, figsize=(11, 3.6 * len(top_skus)), squeeze=False)
    for ax, sku in zip(axes[:, 0], top_skus, strict=True):
        part = df[df["sku_id"] == sku].sort_values("date")
        ax.plot(part["date"], part["actual"], label="Факт", color=COLOR_ACTUAL, linewidth=1.8)
        ax.plot(
            part["date"],
            part["predicted"],
            label="Прогноз",
            color=COLOR_PREDICTED,
            linewidth=1.6,
            linestyle="--",
        )
        ax.set_title(f"Прогноз спроса на тестовой выборке: {sku}")
        ax.set_ylabel("Спрос, шт/день")
        ax.legend()
    fig.autofmt_xdate()
    return [_save_figure(fig, figures_dir / "demand_forecast_test.png")]


def _demand_comparison_plot(metrics: dict, figures_dir: Path) -> list[Path]:
    payload = metrics.get("models", {}).get("demand_forecasting")
    if not payload:
        return []
    labels = [str(c["family"]) for c in payload["candidates"]]
    values = [float(c["validation"]["rmse"]) for c in payload["candidates"]]
    baseline_rmse = float(payload["baseline_test"]["rmse"])
    labels.append("baseline: demand_lag_7 (test)")
    values.append(baseline_rmse)
    colors = ["#4c72b0"] * (len(labels) - 1) + [COLOR_BASELINE]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    bars = ax.bar(labels, values, color=colors)
    for bar, value in zip(bars, values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Demand Forecasting: RMSE (меньше — лучше)")
    ax.set_ylabel("RMSE, шт/день")
    ax.set_xlabel("Модель (для моделей — validation; baseline — test)")
    return [_save_figure(fig, figures_dir / "demand_model_comparison.png")]


def _stockout_comparison_plot(metrics: dict, figures_dir: Path) -> list[Path]:
    payload = metrics.get("models", {}).get("stockout_prediction")
    if not payload:
        return []
    candidates = payload["candidates"]
    labels = [str(c["family"]) for c in candidates]
    aucs = [float(c["validation"].get("roc_auc") or 0.0) for c in candidates]
    f1s = [float(c["validation"]["f1"]) for c in candidates]
    x = range(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bars_auc = ax.bar([i - width / 2 for i in x], aucs, width, label="ROC-AUC", color="#4c72b0")
    bars_f1 = ax.bar([i + width / 2 for i in x], f1s, width, label="F1 (порог 0.5)", color="#dd8452")
    for bars in (bars_auc, bars_f1):
        for bar in bars:
            value = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, 1.05)
    ax.set_title("Stockout Prediction: качество на validation по семействам моделей")
    ax.set_ylabel("Значение метрики")
    ax.legend(loc="lower right")
    return [_save_figure(fig, figures_dir / "stockout_model_comparison.png")]


def _anomaly_plot(reports_dir: Path, figures_dir: Path, metrics: dict | None) -> list[Path]:
    scores_path = reports_dir / "anomaly_test_scores.csv"
    if not scores_path.exists():
        return []
    df = pd.read_csv(scores_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    normal = df.loc[df["is_anomaly"] == 0, "anomaly_score"]
    anomalous = df.loc[df["is_anomaly"] == 1, "anomaly_score"]
    axes[0].hist(normal, bins=40, color="#4c72b0", alpha=0.7, label="Нормальные операции", density=True)
    axes[0].hist(anomalous, bins=30, color="#c44e52", alpha=0.7, label="Внедрённые аномалии", density=True)
    axes[0].set_title("Распределение anomaly_score на тесте")
    axes[0].set_xlabel("anomaly_score (больше = подозрительнее)")
    axes[0].set_ylabel("Плотность")
    axes[0].legend(fontsize=8)

    payload = (metrics or {}).get("models", {}).get("anomaly_detection", {})
    by_type = payload.get("test", {}).get("detection_by_type") or {}
    if by_type:
        types = list(by_type)
        totals = [by_type[t]["total"] for t in types]
        detected = [by_type[t]["detected"] for t in types]
        x = range(len(types))
        width = 0.36
        axes[1].bar([i - width / 2 for i in x], totals, width, label="Всего аномалий", color="#8c8c8c")
        axes[1].bar([i + width / 2 for i in x], detected, width, label="Обнаружено", color="#55a868")
        axes[1].set_xticks(list(x), types, rotation=15)
        axes[1].set_title("Обнаружение по типам аномалий (test)")
        axes[1].set_ylabel("Количество операций")
        axes[1].legend(fontsize=8)
    else:
        axes[1].set_title("Нет данных по типам аномалий")
    return [_save_figure(fig, figures_dir / "anomaly_detection.png")]


def build_figures(reports_dir: str | Path) -> list[Path]:
    """Построить все графики в reports/figures. Возвращает пути созданных файлов."""
    reports_path = Path(reports_dir)
    figures_dir = reports_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics: dict | None = None
    metrics_path = reports_path / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    created: list[Path] = []
    created += _demand_forecast_plot(reports_path, figures_dir)
    if metrics is not None:
        created += _demand_comparison_plot(metrics, figures_dir)
        created += _stockout_comparison_plot(metrics, figures_dir)
    created += _anomaly_plot(reports_path, figures_dir, metrics)
    return created
