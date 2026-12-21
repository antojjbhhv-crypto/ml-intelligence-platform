"""Тесты генератора синтетического датасета."""

from __future__ import annotations

import json

import pandas as pd

from mlplatform.config import DataConfig
from mlplatform.data.generator import generate_dataset


def test_dataset_files_schema_and_counts(tmp_path):
    cfg = DataConfig(n_skus=5, days=90, seed=3, n_operations=400, anomaly_rate=0.05)
    stats = generate_dataset(cfg, tmp_path)

    skus = pd.read_csv(tmp_path / "skus.csv")
    history = pd.read_csv(tmp_path / "demand_history.csv")
    operations = pd.read_csv(tmp_path / "warehouse_operations.csv")

    assert len(skus) == 5
    assert len(history) == 5 * 90
    assert len(operations) == 400
    assert {"sku_id", "category", "unit_cost", "lead_time_days", "reorder_point", "warehouse_zone"} <= set(skus.columns)
    assert {
        "date",
        "sku_id",
        "demand",
        "promo",
        "stock_on_hand",
        "stockout_flag",
        "stockout_within_lead_time",
    } <= set(history.columns)
    assert {
        "operation_id",
        "timestamp",
        "sku_id",
        "operation_type",
        "quantity",
        "unit_cost",
        "total_value",
        "duration_min",
        "is_anomaly",
        "anomaly_type",
    } <= set(operations.columns)

    assert history[["demand", "promo", "stock_on_hand", "stockout_flag"]].isna().sum().sum() == 0
    assert history["demand"].min() >= 0
    assert history["stock_on_hand"].min() >= 0
    assert set(history["stockout_flag"].unique()) <= {0, 1}
    assert set(operations["operation_type"].unique()) <= {
        "receipt",
        "shipment",
        "transfer",
        "adjustment",
        "write_off",
    }

    expected_anomalies = round(400 * 0.05)
    assert int(operations["is_anomaly"].sum()) == expected_anomalies
    assert int(operations["is_anomaly"].sum()) == stats["anomalies"]
    assert set(operations.loc[operations["is_anomaly"] == 1, "anomaly_type"]) <= {
        "quantity_spike",
        "off_hours",
        "duration_outlier",
        "value_mismatch",
    }
    anomaly_types = operations["anomaly_type"].value_counts().to_dict()
    assert anomaly_types.get("none", 0) == 400 - expected_anomalies

    assert history["date"].nunique() == 90
    # у каждого SKU неизвестны последние lead_time_days дней
    assert history["stockout_within_lead_time"].isna().sum() == int(skus["lead_time_days"].sum())
    saved_stats = json.loads((tmp_path / "dataset_stats.json").read_text(encoding="utf-8"))
    assert saved_stats["skus"] == 5
    assert saved_stats["anomalies"] == expected_anomalies


def test_generator_is_deterministic(tmp_path):
    cfg = DataConfig(n_skus=4, days=60, seed=11, n_operations=150, anomaly_rate=0.04)
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    generate_dataset(cfg, dir_a)
    generate_dataset(cfg, dir_b)
    for name in ("skus.csv", "demand_history.csv", "warehouse_operations.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(dir_a / name), pd.read_csv(dir_b / name))


def test_generator_does_not_overwrite_without_permission(tmp_path):
    cfg = DataConfig(n_skus=3, days=40, seed=1, n_operations=100)
    generate_dataset(cfg, tmp_path)
    marker = pd.read_csv(tmp_path / "skus.csv")
    marker.loc[0, "name"] = "CHANGED"
    marker.to_csv(tmp_path / "skus.csv", index=False)

    stats = generate_dataset(cfg, tmp_path, overwrite=False)
    assert pd.read_csv(tmp_path / "skus.csv").loc[0, "name"] == "CHANGED"
    assert stats["skus"] == 3
