"""Demand Forecasting: сравнение Linear Regression, Random Forest и XGBoost."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from mlplatform.config import TrainConfig
from mlplatform.data.features import (
    DEMAND_CATEGORICAL_FEATURES,
    DEMAND_FEATURES,
    DEMAND_NUMERIC_FEATURES,
    DEMAND_TARGET,
)
from mlplatform.models.common import make_preprocessor
from mlplatform.models.evaluation import regression_metrics


@dataclass
class DemandTrainingResult:
    model: Any
    best_model: str
    best_params: dict
    metrics: dict
    metadata: dict
    candidates: list[dict]
    test_predictions: pd.DataFrame


def _candidate_grid(cfg: TrainConfig) -> dict[str, list[dict]]:
    return {
        "linear_regression": [
            {"params": {}, "factory": lambda: LinearRegression()},
        ],
        "random_forest": [
            {
                "params": {"max_depth": depth, "min_samples_leaf": leaf, "n_estimators": cfg.rf_estimators},
                "factory": (
                    lambda depth=depth, leaf=leaf: RandomForestRegressor(
                        n_estimators=cfg.rf_estimators,
                        max_depth=depth,
                        min_samples_leaf=leaf,
                        random_state=cfg.seed,
                        n_jobs=-1,
                    )
                ),
            }
            for depth, leaf in [(8, 2), (14, 1), (None, 3)]
        ],
        "xgboost": [
            {
                "params": {
                    "max_depth": depth,
                    "learning_rate": lr,
                    "n_estimators": cfg.xgb_estimators,
                    "subsample": 0.9,
                    "colsample_bytree": 0.9,
                },
                "factory": (
                    lambda depth=depth, lr=lr: XGBRegressor(
                        objective="reg:squarederror",
                        n_estimators=cfg.xgb_estimators,
                        learning_rate=lr,
                        max_depth=depth,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        random_state=cfg.seed,
                        n_jobs=-1,
                        tree_method="hist",
                    )
                ),
            }
            for depth, lr in [(4, 0.05), (6, 0.05), (8, 0.03)]
        ],
    }


def _make_pipeline(estimator: Any) -> Pipeline:
    return Pipeline(
        [
            ("pre", make_preprocessor(DEMAND_NUMERIC_FEATURES, DEMAND_CATEGORICAL_FEATURES)),
            ("model", estimator),
        ]
    )


def train_demand_model(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    cfg: TrainConfig | None = None,
) -> DemandTrainingResult:
    cfg = cfg or TrainConfig()
    candidates: list[dict] = []
    best_family: str | None = None
    best_entry: dict | None = None
    best_pipeline: Pipeline | None = None
    best_val_rmse = float("inf")

    for family, configs in _candidate_grid(cfg).items():
        family_entry: dict | None = None
        family_pipeline: Pipeline | None = None
        for config in configs:
            pipeline = _make_pipeline(config["factory"]())
            pipeline.fit(train[DEMAND_FEATURES], train[DEMAND_TARGET].astype(float))
            val_pred = np.clip(pipeline.predict(val[DEMAND_FEATURES]), 0, None)
            val_metrics = regression_metrics(val[DEMAND_TARGET].to_numpy(dtype=float), val_pred)
            entry = {"family": family, "params": config["params"], "validation": val_metrics}
            if family_entry is None or val_metrics["rmse"] < family_entry["validation"]["rmse"]:
                family_entry, family_pipeline = entry, pipeline
        assert family_entry is not None and family_pipeline is not None
        candidates.append(family_entry)
        if family_entry["validation"]["rmse"] < best_val_rmse:
            best_val_rmse = family_entry["validation"]["rmse"]
            best_family, best_entry, best_pipeline = family, family_entry, family_pipeline

    assert best_family is not None and best_entry is not None and best_pipeline is not None

    full_train = pd.concat([train, val], ignore_index=True)
    model = best_pipeline.fit(full_train[DEMAND_FEATURES], full_train[DEMAND_TARGET].astype(float))

    test_pred = np.clip(model.predict(test[DEMAND_FEATURES]), 0, None)
    test_metrics = regression_metrics(test[DEMAND_TARGET].to_numpy(dtype=float), test_pred)
    baseline_pred = test["demand_lag_7"].to_numpy(dtype=float)
    baseline_metrics = regression_metrics(test[DEMAND_TARGET].to_numpy(dtype=float), baseline_pred)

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
        "selection_metric": "validation RMSE (меньше — лучше)",
        "best_model": best_family,
        "best_params": best_entry["params"],
        "validation": best_entry["validation"],
        "test": test_metrics,
        "baseline_test": baseline_metrics,
        "baseline_description": "наивный прогноз: спрос неделю назад (demand_lag_7)",
        "candidates": candidates,
        "split": split,
    }
    metadata = {
        "module": "demand_forecasting",
        "model_name": best_family,
        "params": best_entry["params"],
        "numeric_features": DEMAND_NUMERIC_FEATURES,
        "categorical_features": DEMAND_CATEGORICAL_FEATURES,
        "target": DEMAND_TARGET,
        "metrics": test_metrics,
        "baseline_metrics": baseline_metrics,
        "split": split,
        "training_rows": int(len(full_train)),
    }
    test_predictions = pd.DataFrame(
        {
            "sku_id": test["sku_id"].to_numpy(),
            "date": pd.to_datetime(test["date"]).dt.strftime("%Y-%m-%d").to_numpy(),
            "actual": test[DEMAND_TARGET].astype(float).to_numpy(),
            "predicted": np.round(test_pred, 2),
        }
    )
    return DemandTrainingResult(
        model=model,
        best_model=best_family,
        best_params=best_entry["params"],
        metrics=metrics,
        metadata=metadata,
        candidates=candidates,
        test_predictions=test_predictions,
    )
