"""Сервис инференса: загрузка артефактов и предсказания для API и дашборда."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd

from mlplatform.config import Settings
from mlplatform.data.features import (
    STOCKOUT_PRIMARY_FEATURES,
    build_anomaly_features,
    build_demand_features,
    build_stockout_features,
    derive_stockout_features,
)
from mlplatform.models.registry import TRACKED_DISTRIBUTIONS, ModelRegistry
from mlplatform.training.pipeline import (
    ANOMALY_MODEL,
    DEMAND_MODEL,
    STOCKOUT_MODEL,
    load_raw_data,
)

RISK_LOW_BELOW = 0.35
RISK_HIGH_FROM = 0.65


class UnknownSkuError(KeyError):
    """SKU отсутствует в справочнике."""


class ModelsNotAvailableError(RuntimeError):
    """Модели ещё не обучены или артефакты недоступны."""


def _major_minor(version: str) -> tuple[int, int] | None:
    parts = str(version).split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return None


def _installed_version(module_name: str) -> str | None:
    try:
        module = importlib.import_module(module_name)
    except Exception:  # noqa: BLE001
        return None
    version = getattr(module, "__version__", None)
    return None if version is None else str(version)


def check_library_compatibility(module_name: str, metadata: dict) -> None:
    """Понятная ошибка, если модель обучена на несовместимых версиях библиотек."""
    versions = metadata.get("library_versions") or {}
    if not isinstance(versions, dict) or not versions:
        return

    mismatches: list[str] = []
    for dist_name, import_name in TRACKED_DISTRIBUTIONS:
        trained = versions.get(dist_name)
        if not trained or str(trained) in {"unknown", "not installed"}:
            continue

        installed = _installed_version(import_name)
        if installed is None:
            mismatches.append(f"{dist_name}: модель обучена на {trained}, библиотека не установлена")
            continue

        trained_branch = _major_minor(str(trained))
        installed_branch = _major_minor(installed)
        if trained_branch is None or installed_branch is None:
            continue

        if trained_branch != installed_branch:
            mismatches.append(
                f"{dist_name}: модель обучена на {trained}, установлена {installed}"
            )

    if mismatches:
        details = "; ".join(mismatches)
        raise ModelsNotAvailableError(
            f"Модель '{module_name}' несовместима с окружением: {details}. "
            "Установите зависимости проекта: pip install -r requirements.txt"
        )


def check_sklearn_compatibility(module_name: str, metadata: dict) -> None:
    """Обратная совместимость: прежнее имя проверки совместимости библиотек."""
    check_library_compatibility(module_name, metadata)


def _py(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _signals(row: pd.Series) -> list[str]:
    signals: list[str] = []
    if int(row["is_off_hours"]) == 1:
        signals.append("off_hours")
    if float(row["quantity_ratio"]) >= 4.0:
        signals.append("unusual_quantity")
    value_ratio = float(row["value_ratio"])
    if value_ratio >= 3.0 or value_ratio <= 0.3:
        signals.append("value_mismatch")
    if float(row["duration_min"]) >= 120.0:
        signals.append("unusual_duration")
    return signals


class ModelService:
    """Загружает модели и данные один раз и обслуживает все виды инференса."""

    def __init__(self, settings: Settings):
        self.settings = settings
        registry = ModelRegistry(settings.models_dir)
        try:
            self.demand_model, self.demand_metadata = self._load_model(registry, DEMAND_MODEL)
            self.stockout_model, self.stockout_metadata = self._load_model(registry, STOCKOUT_MODEL)
            self.anomaly_model, self.anomaly_metadata = self._load_model(registry, ANOMALY_MODEL)
        except FileNotFoundError as exc:
            raise ModelsNotAvailableError(
                f"Модели не загружены: {exc}. Сначала запустите: python scripts/train_models.py"
            ) from exc

        try:
            skus, history, _ = load_raw_data(settings.data_dir)
        except FileNotFoundError as exc:
            raise ModelsNotAvailableError(str(exc)) from exc

        self.skus = skus.copy()
        self.skus["sku_id"] = self.skus["sku_id"].astype(str)
        self.history = history.copy()
        self.history["sku_id"] = self.history["sku_id"].astype(str)
        self.history["date"] = pd.to_datetime(self.history["date"])
        self.history = self.history.sort_values(["sku_id", "date"]).reset_index(drop=True)

        self._history_by_sku: dict[str, pd.DataFrame] = {
            str(sku): part.reset_index(drop=True) for sku, part in self.history.groupby("sku_id", sort=True)
        }
        self._sku_frame_by_sku: dict[str, pd.DataFrame] = {
            str(sku): part.reset_index(drop=True) for sku, part in self.skus.groupby("sku_id", sort=True)
        }
        self._start_date = self.history["date"].min()

        stockout_features = build_stockout_features(self.history, self.skus, labeled_only=False)
        latest = stockout_features.sort_values(["sku_id", "date"]).groupby("sku_id").tail(1)
        self._stockout_snapshots: dict[str, dict] = latest.set_index("sku_id")[STOCKOUT_PRIMARY_FEATURES].to_dict(
            orient="index"
        )

        self._demand_columns = list(self.demand_metadata["numeric_features"]) + list(
            self.demand_metadata["categorical_features"]
        )
        self._stockout_columns = list(self.stockout_metadata["numeric_features"]) + list(
            self.stockout_metadata["categorical_features"]
        )
        self._anomaly_columns = list(self.anomaly_metadata["numeric_features"]) + list(
            self.anomaly_metadata["categorical_features"]
        )
        self._anomaly_medians: dict = self.anomaly_metadata["medians"]
        self._stockout_threshold = float(self.stockout_metadata["threshold"])

    @staticmethod
    def _load_model(registry: ModelRegistry, module_name: str) -> tuple[Any, dict]:
        metadata = registry.metadata(module_name)
        check_library_compatibility(module_name, metadata)
        try:
            return registry.load(module_name, metadata["version"])
        except FileNotFoundError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ModelsNotAvailableError(
                f"Не удалось загрузить модель '{module_name}' версии {metadata['version']}: {exc}. "
                "Проверьте версии зависимостей из requirements.txt."
            ) from exc

    # ------------------------------------------------------------------ meta
    def models_status(self) -> dict[str, dict]:
        return {
            DEMAND_MODEL: {
                "version": self.demand_metadata["version"],
                "model_name": self.demand_metadata["model_name"],
            },
            STOCKOUT_MODEL: {
                "version": self.stockout_metadata["version"],
                "model_name": self.stockout_metadata["model_name"],
            },
            ANOMALY_MODEL: {
                "version": self.anomaly_metadata["version"],
                "model_name": self.anomaly_metadata["model_name"],
            },
        }

    def known_skus(self) -> list[str]:
        return sorted(self._history_by_sku)

    def skus_catalog(self) -> list[dict]:
        rows = []
        for row in self.skus.itertuples(index=False):
            rows.append(
                {
                    "sku_id": str(row.sku_id),
                    "name": str(row.name),
                    "category": str(row.category),
                    "unit_cost": float(row.unit_cost),
                    "lead_time_days": int(row.lead_time_days),
                    "reorder_point": int(row.reorder_point),
                    "warehouse_zone": str(row.warehouse_zone),
                }
            )
        return rows

    def history_for_sku(self, sku_id: str, days: int = 60) -> list[dict]:
        if sku_id not in self._history_by_sku:
            raise UnknownSkuError(sku_id)
        part = self._history_by_sku[sku_id].tail(days)
        return [
            {
                "date": row.date.date(),
                "demand": int(row.demand),
                "promo": int(row.promo),
                "stock_on_hand": int(row.stock_on_hand),
                "stockout_flag": int(row.stockout_flag),
            }
            for row in part.itertuples(index=False)
        ]

    # ---------------------------------------------------------------- demand
    def predict_demand(self, sku_id: str, horizon_days: int) -> list[dict]:
        """Рекурсивный прогноз: предсказание шага используется как лаг для следующего."""
        if sku_id not in self._history_by_sku:
            raise UnknownSkuError(sku_id)
        history = self._history_by_sku[sku_id][["sku_id", "date", "demand", "promo"]].copy()
        sku_frame = self._sku_frame_by_sku[sku_id]
        last_date = history["date"].max()
        predictions: list[dict] = []

        for step in range(1, horizon_days + 1):
            target_date = last_date + pd.Timedelta(days=step)
            probe = pd.concat(
                [
                    history,
                    pd.DataFrame(
                        [{"sku_id": sku_id, "date": target_date, "demand": np.nan, "promo": 0}]
                    ),
                ],
                ignore_index=True,
            )
            features = build_demand_features(probe, sku_frame)
            target_rows = features[features["date"] == target_date]
            if target_rows.empty:
                raise RuntimeError(f"Не удалось построить признаки для {sku_id} на {target_date.date()}")
            row = target_rows.iloc[[-1]]
            pred = float(self.demand_model.predict(row[self._demand_columns])[0])
            pred = max(0.0, round(pred, 2))
            history = pd.concat(
                [
                    history,
                    pd.DataFrame([{"sku_id": sku_id, "date": target_date, "demand": pred, "promo": 0}]),
                ],
                ignore_index=True,
            )
            predictions.append({"date": target_date.date(), "predicted_demand": pred})
        return predictions

    # -------------------------------------------------------------- stockout
    def stockout_snapshot(self, sku_id: str) -> dict:
        if sku_id not in self._stockout_snapshots:
            raise UnknownSkuError(sku_id)
        return dict(self._stockout_snapshots[sku_id])

    def predict_stockout(self, sku_id: str, overrides: dict | None = None) -> dict:
        base = self.stockout_snapshot(sku_id)
        overrides = overrides or {}
        for key in STOCKOUT_PRIMARY_FEATURES:
            value = overrides.get(key)
            if value is not None:
                base[key] = value
        frame = derive_stockout_features(pd.DataFrame([base]))
        features = frame[self._stockout_columns]
        proba = float(self.stockout_model.predict_proba(features)[0, 1])
        probability = round(proba, 4)
        if probability < RISK_LOW_BELOW:
            risk_level = "low"
        elif probability >= RISK_HIGH_FROM:
            risk_level = "high"
        else:
            risk_level = "medium"
        features_used: dict[str, float | str] = {}
        feature_keys = [
            *STOCKOUT_PRIMARY_FEATURES,
            "stock_cover_days",
            "stock_vs_reorder",
            "demand_trend",
            "demand_volatility",
        ]
        for key in feature_keys:
            value = _py(frame.iloc[0][key])
            if isinstance(value, float):
                value = round(value, 4)
            features_used[key] = value
        return {
            "sku_id": sku_id,
            "probability": probability,
            "threshold": self._stockout_threshold,
            "will_stockout": bool(proba >= self._stockout_threshold),
            "risk_level": risk_level,
            "features_used": features_used,
        }

    def stockout_table(self) -> pd.DataFrame:
        """Риск дефицита по последнему снимку для всех SKU (для дашборда)."""
        rows = []
        for sku_id in self.known_skus():
            try:
                result = self.predict_stockout(sku_id)
            except UnknownSkuError:
                continue
            rows.append(
                {
                    "sku_id": sku_id,
                    "probability": result["probability"],
                    "risk_level": result["risk_level"],
                    "will_stockout": result["will_stockout"],
                    "stock_on_hand": result["features_used"]["stock_on_hand"],
                    "stock_cover_days": result["features_used"]["stock_cover_days"],
                    "avg_demand_7": result["features_used"]["avg_demand_7"],
                    "lead_time_days": result["features_used"]["lead_time_days"],
                }
            )
        table = pd.DataFrame(rows)
        if not table.empty:
            table = table.sort_values("probability", ascending=False).reset_index(drop=True)
        return table

    # --------------------------------------------------------------- anomaly
    def detect_anomalies(self, operations: list[dict]) -> list[dict]:
        df = pd.DataFrame(operations)
        features = build_anomaly_features(df, self._anomaly_medians)
        x = features[self._anomaly_columns]
        scores = -self.anomaly_model.decision_function(x)
        flags = self.anomaly_model.predict(x) == -1
        results: list[dict] = []
        for i, row in features.iterrows():
            op_id = row["operation_id"] if "operation_id" in features.columns else None
            if not isinstance(op_id, str) or not op_id:
                op_id = f"row-{i}"
            raw_sku = row["sku_id"] if "sku_id" in features.columns else None
            sku_id = str(raw_sku) if isinstance(raw_sku, str) and raw_sku and raw_sku != "UNKNOWN" else None
            results.append(
                {
                    "index": int(i),
                    "operation_id": str(op_id),
                    "sku_id": sku_id,
                    "is_anomaly": bool(flags[i]),
                    "anomaly_score": round(float(scores[i]), 5),
                    "signals": _signals(row),
                }
            )
        return results
