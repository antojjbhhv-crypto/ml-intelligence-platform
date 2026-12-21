"""Тесты пайплайна обучения и артефактов (на компактном датасете из conftest)."""

from __future__ import annotations

import json

import pandas as pd
import sklearn

from mlplatform.models.registry import ModelRegistry
from mlplatform.training.pipeline import ANOMALY_MODEL, DEMAND_MODEL, MODEL_NAMES, STOCKOUT_MODEL


def test_training_produced_artifacts_and_metrics(trained_project):
    settings = trained_project
    registry = ModelRegistry(settings.models_dir)
    manifest = registry.manifest()

    assert settings.metrics_path.exists()
    assert set(manifest["models"]) == set(MODEL_NAMES)
    for name in MODEL_NAMES:
        assert manifest["models"][name]["version"] == "test-v1"
        _, metadata = registry.load(name)
        assert metadata["version"] == "test-v1"
        assert metadata["numeric_features"]
        assert metadata["categorical_features"]
        assert metadata["library_versions"]["scikit-learn"] == sklearn.__version__
        assert metadata["library_versions"]["python"]
        assert metadata["library_versions"]["joblib"]

    metrics = json.loads(settings.metrics_path.read_text(encoding="utf-8"))
    assert set(metrics["models"]) == set(MODEL_NAMES)
    assert metrics["version"] == "test-v1"

    demand = metrics["models"][DEMAND_MODEL]
    assert demand["best_model"] in {"linear_regression", "random_forest", "xgboost"}
    assert {c["family"] for c in demand["candidates"]} == {"linear_regression", "random_forest", "xgboost"}
    assert 0.0 <= demand["test"]["r2"] <= 1.0
    assert demand["test"]["mae"] > 0
    assert demand["test"]["rmse"] > 0
    assert demand["test"]["n"] == demand["split"]["test_rows"]
    assert demand["test"]["rmse"] < demand["baseline_test"]["rmse"]

    stockout = metrics["models"][STOCKOUT_MODEL]
    assert stockout["best_model"] in {"logistic_regression", "random_forest"}
    assert {c["family"] for c in stockout["candidates"]} == {"logistic_regression", "random_forest"}
    assert stockout["test"]["roc_auc"] is not None
    assert 0.0 <= stockout["test"]["roc_auc"] <= 1.0
    assert 0.0 <= stockout["test"]["f1"] <= 1.0
    assert 0.0 < stockout["threshold"] <= 1.0
    assert stockout["test"]["threshold"] == stockout["threshold"]
    cm = stockout["test"]["confusion_matrix"]
    assert cm["tp"] + cm["fn"] == stockout["test"]["positives"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == stockout["test"]["n"]

    anomaly = metrics["models"][ANOMALY_MODEL]
    assert anomaly["best_model"] == "isolation_forest"
    assert anomaly["test"]["positives"] > 0
    assert anomaly["test"]["roc_auc"] is not None
    assert 0.0 <= anomaly["test"]["roc_auc"] <= 1.0
    assert 0.0 <= anomaly["test"]["f1"] <= 1.0
    assert anomaly["test"]["flagged_total"] == anomaly["test"]["predicted_positives"]
    assert "метки" in anomaly["note"]
    assert anomaly["test"]["detection_by_type"]


def test_reports_and_figures_created(trained_project):
    reports = trained_project.reports_dir
    for name in ("demand_test_predictions.csv", "stockout_test_predictions.csv", "anomaly_test_scores.csv"):
        assert (reports / name).exists(), name

    demand_predictions = pd.read_csv(reports / "demand_test_predictions.csv")
    assert {"sku_id", "date", "actual", "predicted"} <= set(demand_predictions.columns)
    assert len(demand_predictions) > 0

    stockout_predictions = pd.read_csv(reports / "stockout_test_predictions.csv")
    assert {"sku_id", "date", "actual", "probability", "predicted"} <= set(stockout_predictions.columns)

    anomaly_scores = pd.read_csv(reports / "anomaly_test_scores.csv")
    assert {"is_anomaly", "anomaly_score", "flagged", "anomaly_type"} <= set(anomaly_scores.columns)

    figures = list((reports / "figures").glob("*.png"))
    assert len(figures) >= 3


def test_training_metadata_contains_required_fields(trained_project):
    registry = ModelRegistry(trained_project.models_dir)
    _, demand_metadata = registry.load(DEMAND_MODEL)
    _, stockout_metadata = registry.load(STOCKOUT_MODEL)
    _, anomaly_metadata = registry.load(ANOMALY_MODEL)

    assert demand_metadata["split"]["train_end"] < demand_metadata["split"]["test_start"]
    assert "threshold" in stockout_metadata
    assert stockout_metadata["threshold"] == stockout_metadata["metrics"]["threshold"]
    assert "medians" in anomaly_metadata
    assert anomaly_metadata["medians"]["by_sku_type"]
    assert anomaly_metadata["training_rows"] > anomaly_metadata["split"]["test_rows"]
