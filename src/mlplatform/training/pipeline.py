"""Сквозной пайплайн обучения: данные → признаки → модели → реестр → отчёты."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from mlplatform import __version__
from mlplatform.config import Settings, TrainConfig
from mlplatform.data.features import (
    build_demand_features,
    build_stockout_features,
    split_by_time,
)
from mlplatform.models.anomaly import train_anomaly_model
from mlplatform.models.demand import train_demand_model
from mlplatform.models.registry import ModelRegistry
from mlplatform.models.stockout import train_stockout_model
from mlplatform.reports import build_figures

DEMAND_MODEL = "demand_forecasting"
STOCKOUT_MODEL = "stockout_prediction"
ANOMALY_MODEL = "anomaly_detection"
MODEL_NAMES = (DEMAND_MODEL, STOCKOUT_MODEL, ANOMALY_MODEL)


def load_raw_data(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_dir = Path(data_dir) / "raw"
    files = {
        "skus": raw_dir / "skus.csv",
        "demand_history": raw_dir / "demand_history.csv",
        "warehouse_operations": raw_dir / "warehouse_operations.csv",
    }
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Не найдены файлы данных: " + ", ".join(missing) + ". Сначала запустите: python scripts/generate_data.py"
        )
    skus = pd.read_csv(files["skus"])
    history = pd.read_csv(files["demand_history"], parse_dates=["date"])
    operations = pd.read_csv(files["warehouse_operations"], dtype={"operation_id": str, "sku_id": str})
    return skus, history, operations


def run_training(
    settings: Settings,
    cfg: TrainConfig | None = None,
    version: str | None = None,
) -> dict:
    """Обучить все три модуля, сохранить модели и отчёты. Возвращает словарь метрик."""
    cfg = cfg or TrainConfig()
    skus, history, operations = load_raw_data(settings.data_dir)
    version = version or datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    registry = ModelRegistry(settings.models_dir)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)

    # --- Demand Forecasting -------------------------------------------------
    demand_features = build_demand_features(history, skus)
    d_train, d_val, d_test = split_by_time(demand_features, cfg.demand_val_frac, cfg.demand_test_frac)
    demand_res = train_demand_model(d_train, d_val, d_test, cfg)
    registry.save(DEMAND_MODEL, demand_res.model, demand_res.metadata, version=version)
    demand_res.test_predictions.to_csv(settings.reports_dir / "demand_test_predictions.csv", index=False)

    # --- Stockout Prediction ------------------------------------------------
    stockout_features = build_stockout_features(history, skus, labeled_only=True)
    s_train, s_val, s_test = split_by_time(stockout_features, cfg.stockout_val_frac, cfg.stockout_test_frac)
    stockout_res = train_stockout_model(s_train, s_val, s_test, cfg)
    registry.save(STOCKOUT_MODEL, stockout_res.model, stockout_res.metadata, version=version)
    stockout_res.test_predictions.to_csv(settings.reports_dir / "stockout_test_predictions.csv", index=False)

    # --- Anomaly Detection --------------------------------------------------
    anomaly_res = train_anomaly_model(operations, skus, cfg)
    registry.save(ANOMALY_MODEL, anomaly_res.model, anomaly_res.metadata, version=version)
    anomaly_res.test_scores.to_csv(settings.reports_dir / "anomaly_test_scores.csv", index=False)

    dataset_stats: dict = {}
    stats_path = settings.raw_dir / "dataset_stats.json"
    if stats_path.exists():
        dataset_stats = json.loads(stats_path.read_text(encoding="utf-8"))

    manifest = registry.manifest()
    models_metrics = {
        DEMAND_MODEL: {
            "version": version,
            "trained_at": manifest["models"][DEMAND_MODEL]["saved_at"],
            **demand_res.metrics,
        },
        STOCKOUT_MODEL: {
            "version": version,
            "trained_at": manifest["models"][STOCKOUT_MODEL]["saved_at"],
            **stockout_res.metrics,
        },
        ANOMALY_MODEL: {
            "version": version,
            "trained_at": manifest["models"][ANOMALY_MODEL]["saved_at"],
            **anomaly_res.metrics,
        },
    }
    metrics = {
        "generated_at": datetime.now(UTC).isoformat(),
        "project_version": __version__,
        "version": version,
        "dataset": dataset_stats,
        "train_config": asdict(cfg),
        "models": models_metrics,
    }
    settings.metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    build_figures(settings.reports_dir)
    return metrics
