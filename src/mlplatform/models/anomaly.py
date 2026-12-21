"""Anomaly Detection: Isolation Forest без использования меток при обучении."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from mlplatform.config import TrainConfig
from mlplatform.data.features import (
    ANOMALY_CATEGORICAL_FEATURES,
    ANOMALY_FEATURES,
    ANOMALY_NUMERIC_FEATURES,
    build_anomaly_features,
    compute_anomaly_medians,
)
from mlplatform.models.evaluation import binary_metrics


@dataclass
class AnomalyTrainingResult:
    model: Any
    medians: dict
    contamination: float
    metrics: dict
    metadata: dict
    test_scores: pd.DataFrame


def make_isolation_pipeline(cfg: TrainConfig) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ANOMALY_CATEGORICAL_FEATURES),
            ("num", "passthrough", ANOMALY_NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    model = IsolationForest(
        n_estimators=cfg.if_estimators,
        contamination=cfg.anomaly_contamination,
        random_state=cfg.seed,
        n_jobs=-1,
    )
    return Pipeline([("pre", preprocessor), ("model", model)])


def _detection_by_type(test_features: pd.DataFrame, flagged: np.ndarray) -> dict:
    result: dict[str, dict] = {}
    frame = test_features.reset_index(drop=True)
    true_anomalies = frame[frame["is_anomaly"] == 1]
    for anomaly_type, group in true_anomalies.groupby("anomaly_type"):
        positions = group.index.to_numpy()
        detected = int(flagged[positions].sum()) if len(positions) else 0
        result[str(anomaly_type)] = {"total": int(len(positions)), "detected": detected}
    return result


def train_anomaly_model(
    operations: pd.DataFrame,
    skus: pd.DataFrame | None,
    cfg: TrainConfig | None = None,
) -> AnomalyTrainingResult:
    cfg = cfg or TrainConfig()
    ops = operations.copy()
    ops["_ts"] = pd.to_datetime(ops["timestamp"])
    ops = ops.sort_values("_ts", kind="mergesort").drop(columns=["_ts"]).reset_index(drop=True)
    if len(ops) < 20:
        raise ValueError("Слишком мало операций для обучения Isolation Forest")

    split_idx = int(len(ops) * cfg.anomaly_train_frac)
    split_idx = max(1, min(split_idx, len(ops) - 1))
    train_raw = ops.iloc[:split_idx]

    medians = compute_anomaly_medians(train_raw, skus)
    features = build_anomaly_features(ops, medians)
    x_train = features.iloc[:split_idx][ANOMALY_FEATURES]
    x_test = features.iloc[split_idx:][ANOMALY_FEATURES]

    eval_pipeline = make_isolation_pipeline(cfg)
    eval_pipeline.fit(x_train)
    test_flagged = (eval_pipeline.predict(x_test) == -1).astype(int)
    test_scores = -eval_pipeline.decision_function(x_test)
    y_test = features.iloc[split_idx:]["is_anomaly"].astype(int).to_numpy()

    eval_metrics = binary_metrics(y_test, test_flagged, test_scores)
    eval_metrics["flagged_total"] = int(test_flagged.sum())
    eval_metrics["detection_by_type"] = _detection_by_type(features.iloc[split_idx:], test_flagged)

    final_pipeline = make_isolation_pipeline(cfg)
    final_pipeline.fit(features[ANOMALY_FEATURES])

    split = {
        "train_rows": int(split_idx),
        "test_rows": int(len(ops) - split_idx),
        "train_end": str(pd.to_datetime(ops.iloc[split_idx - 1]["timestamp"]).date()),
        "test_start": str(pd.to_datetime(ops.iloc[split_idx]["timestamp"]).date()),
        "test_end": str(pd.to_datetime(ops.iloc[-1]["timestamp"]).date()),
    }
    contamination = float(cfg.anomaly_contamination)
    metrics = {
        "best_model": "isolation_forest",
        "params": {
            "n_estimators": cfg.if_estimators,
            "contamination": contamination,
            "random_state": cfg.seed,
        },
        "test": eval_metrics,
        "test_anomaly_rate": round(float(y_test.mean()), 4),
        "split": split,
        "note": "метки is_anomaly не используются при обучении, только для оценки",
    }
    metadata = {
        "module": "anomaly_detection",
        "model_name": "isolation_forest",
        "params": metrics["params"],
        "contamination": contamination,
        "numeric_features": ANOMALY_NUMERIC_FEATURES,
        "categorical_features": ANOMALY_CATEGORICAL_FEATURES,
        "medians": medians,
        "metrics": eval_metrics,
        "split": split,
        "training_rows": int(len(ops)),
    }

    test_part = features.iloc[split_idx:].copy()
    test_part["anomaly_score"] = np.round(test_scores, 5)
    test_part["flagged"] = test_flagged
    columns = [
        "operation_id",
        "timestamp",
        "sku_id",
        "operation_type",
        "quantity",
        "quantity_ratio",
        "value_ratio",
        "hour",
        "duration_min",
        "is_anomaly",
        "anomaly_type",
        "anomaly_score",
        "flagged",
    ]
    scores_frame = test_part[columns].reset_index(drop=True)
    return AnomalyTrainingResult(
        model=final_pipeline,
        medians=medians,
        contamination=contamination,
        metrics=metrics,
        metadata=metadata,
        test_scores=scores_frame,
    )
