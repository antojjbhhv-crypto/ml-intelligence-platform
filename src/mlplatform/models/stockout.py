"""Stockout Prediction: Logistic Regression и Random Forest с подбором порога."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from mlplatform.config import TrainConfig
from mlplatform.data.features import (
    STOCKOUT_CATEGORICAL_FEATURES,
    STOCKOUT_FEATURES,
    STOCKOUT_LABEL,
    STOCKOUT_NUMERIC_FEATURES,
)
from mlplatform.models.common import make_preprocessor
from mlplatform.models.evaluation import binary_metrics, tune_threshold


@dataclass
class StockoutTrainingResult:
    model: Any
    best_model: str
    best_params: dict
    threshold: float
    metrics: dict
    metadata: dict
    candidates: list[dict]
    test_predictions: pd.DataFrame


def _candidate_grid(cfg: TrainConfig) -> dict[str, list[dict]]:
    return {
        "logistic_regression": [
            {
                "params": {"alpha": alpha},
                "factory": (
                    lambda alpha=alpha: LogisticRegression(
                        alpha=alpha,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=cfg.seed,
                    )
                ),
            }
            for alpha in (0.1, 1.0, 10.0)
        ],
        "random_forest": [
            {
                "params": {
                    "max_depth": depth,
                    "min_samples_leaf": leaf,
                    "n_estimators": cfg.rf_estimators,
                },
                "factory": (
                    lambda depth=depth, leaf=leaf: RandomForestClassifier(
                        n_estimators=cfg.rf_estimators,
                        max_depth=depth,
                        min_samples_leaf=leaf,
                        class_weight="balanced_subsample",
                        random_state=cfg.seed,
                        n_jobs=-1,
                    )
                ),
            }
            for depth, leaf in [(8, 3), (12, 2), (None, 5)]
        ],
    }


def _make_pipeline(estimator: Any) -> Pipeline:
    return Pipeline(
        [
            ("pre", make_preprocessor(STOCKOUT_NUMERIC_FEATURES, STOCKOUT_CATEGORICAL_FEATURES)),
            ("model", estimator),
        ]
    )


def _selection_score(entry: dict) -> float:
    auc = entry["validation"].get("roc_auc")
    if auc is not None:
        return float(auc)
    return float(entry["validation"]["f1"])


def train_stockout_model(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    cfg: TrainConfig | None = None,
) -> StockoutTrainingResult:
    cfg = cfg or TrainConfig()
    x_train = train[STOCKOUT_FEATURES]
    y_train = train[STOCKOUT_LABEL].astype(int).to_numpy()
    x_val = val[STOCKOUT_FEATURES]
    y_val = val[STOCKOUT_LABEL].astype(int).to_numpy()
    x_test = test[STOCKOUT_FEATURES]
    y_test = test[STOCKOUT_LABEL].astype(int).to_numpy()

    candidates: list[dict] = []
    best_family: str | None = None
    best_entry: dict | None = None
    best_pipeline: Pipeline | None = None
    best_val_proba: np.ndarray | None = None
    best_score = -1.0

    for family, configs in _candidate_grid(cfg).items():
        family_best: tuple[dict, Pipeline, np.ndarray] | None = None
        for config in configs:
            pipeline = _make_pipeline(config["factory"]())
            pipeline.fit(x_train, y_train)
            val_proba = pipeline.predict_proba(x_val)[:, 1]
            val_metrics = binary_metrics(y_val, (val_proba >= 0.5).astype(int), val_proba)
            entry = {
                "family": family,
                "params": config["params"],
                "validation": {**val_metrics, "threshold": 0.5},
            }
            if family_best is None or _selection_score(entry) > _selection_score(family_best[0]):
                family_best = (entry, pipeline, val_proba)
        assert family_best is not None
        family_entry, family_pipeline, family_proba = family_best
        candidates.append(family_entry)
        if _selection_score(family_entry) > best_score:
            best_score = _selection_score(family_entry)
            best_family, best_entry, best_pipeline, best_val_proba = (
                family,
                family_entry,
                family_pipeline,
                family_proba,
            )

    assert best_family is not None and best_entry is not None
    assert best_pipeline is not None and best_val_proba is not None

    threshold, val_tuned_f1 = tune_threshold(y_val, best_val_proba)
    best_entry["tuned_threshold"] = threshold
    best_entry["validation_f1_at_tuned_threshold"] = val_tuned_f1

    full_train = pd.concat([train, val], ignore_index=True)
    model = best_pipeline.fit(full_train[STOCKOUT_FEATURES], full_train[STOCKOUT_LABEL].astype(int).to_numpy())
    test_proba = model.predict_proba(x_test)[:, 1]
    test_pred = (test_proba >= threshold).astype(int)
    test_metrics = binary_metrics(y_test, test_pred, test_proba)
    test_metrics["threshold"] = threshold
    test_metrics["positive_rate_test"] = round(float(y_test.mean()), 4)

    split = {
        "train_rows": int(len(train)),
        "validation_rows": int(len(val)),
        "test_rows": int(len(test)),
        "fit_rows": int(len(full_train)),
        "train_end": str(pd.to_datetime(train["date"]).max().date()),
        "validation_end": str(pd.to_datetime(val["date"]).max().date()),
        "test_start": str(pd.to_datetime(test["date"]).min().date()),
        "test_end": str(pd.to_datetime(test["date"]).max().date()),
    }
    metrics = {
        "selection_metric": "validation ROC-AUC (больше — лучше)",
        "best_model": best_family,
        "best_params": best_entry["params"],
        "threshold": threshold,
        "validation": best_entry["validation"],
        "validation_f1_at_tuned_threshold": val_tuned_f1,
        "test": test_metrics,
        "candidates": candidates,
        "split": split,
    }
    metadata = {
        "module": "stockout_prediction",
        "model_name": best_family,
        "params": best_entry["params"],
        "threshold": threshold,
        "numeric_features": STOCKOUT_NUMERIC_FEATURES,
        "categorical_features": STOCKOUT_CATEGORICAL_FEATURES,
        "label": STOCKOUT_LABEL,
        "metrics": test_metrics,
        "split": split,
        "training_rows": int(len(full_train)),
    }
    test_predictions = pd.DataFrame(
        {
            "sku_id": test["sku_id"].to_numpy(),
            "date": pd.to_datetime(test["date"]).dt.strftime("%Y-%m-%d").to_numpy(),
            "actual": y_test,
            "probability": np.round(test_proba, 4),
            "predicted": test_pred,
        }
    )
    return StockoutTrainingResult(
        model=model,
        best_model=best_family,
        best_params=best_entry["params"],
        threshold=threshold,
        metrics=metrics,
        metadata=metadata,
        candidates=candidates,
        test_predictions=test_predictions,
    )
