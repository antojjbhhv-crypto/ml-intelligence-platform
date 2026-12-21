"""Тесты признаков: корректность лагов, отсутствие утечки, разбиение по времени."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlplatform.data.features import (
    ANOMALY_FEATURES,
    DEMAND_FEATURES,
    STOCKOUT_FEATURES,
    build_anomaly_features,
    build_demand_features,
    build_stockout_features,
    compute_anomaly_medians,
    split_by_time,
)


def _single_sku_frames(days: int = 35, sku_id: str = "SKU-001"):
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    demand = np.arange(1, days + 1, dtype=int)
    promo = np.zeros(days, dtype=int)
    if days >= 25:
        promo[20:25] = 1
    history = pd.DataFrame(
        {
            "date": dates,
            "sku_id": sku_id,
            "demand": demand,
            "promo": promo,
            "stock_on_hand": np.full(days, 100, dtype=int),
            "stockout_flag": np.zeros(days, dtype=int),
            "stockout_within_lead_time": np.zeros(days, dtype=float),
        }
    )
    skus = pd.DataFrame(
        [
            {
                "sku_id": sku_id,
                "name": "Test item",
                "category": "Tools",
                "unit_cost": 10.0,
                "lead_time_days": 5,
                "reorder_point": 50,
                "order_qty": 200,
                "base_daily_demand": 10.0,
                "warehouse_zone": "A",
            }
        ]
    )
    return history, skus


def test_demand_lags_and_rolling_values():
    history, skus = _single_sku_frames(35)
    features = build_demand_features(history, skus)

    # первые 28 дней уходят на прогрев (нужен lag_28 и окно 28 со сдвигом)
    assert len(features) == 35 - 28
    assert features["date"].min() == pd.Timestamp("2025-01-29")

    row = features.iloc[0]
    demand = history["demand"].to_numpy()
    promo = history["promo"].to_numpy()
    assert row["demand_lag_1"] == demand[27]
    assert row["demand_lag_7"] == demand[21]
    assert row["demand_lag_14"] == demand[14]
    assert row["demand_lag_28"] == demand[0]
    assert row["demand_roll_mean_7"] == pytest.approx(demand[21:28].mean())
    assert row["demand_roll_std_7"] == pytest.approx(demand[21:28].std(ddof=1))
    assert row["demand_roll_mean_28"] == pytest.approx(demand[0:28].mean())
    assert row["demand_roll_std_28"] == pytest.approx(demand[0:28].std(ddof=1))
    assert row["promo_days_7"] == promo[21:28].sum()
    assert row["day_of_week"] == pd.Timestamp("2025-01-29").dayofweek
    assert row["is_weekend"] == int(pd.Timestamp("2025-01-29").dayofweek >= 5)
    assert row["time_index"] == 28
    assert set(DEMAND_FEATURES) <= set(features.columns)



def test_demand_features_do_not_leak_target_day():
    history, skus = _single_sku_frames(40)
    base = build_demand_features(history, skus)

    modified = history.copy()
    modified.loc[modified.index[-1], "demand"] = 9999
    changed = build_demand_features(modified, skus)

    pd.testing.assert_frame_equal(
        base[["date", *DEMAND_FEATURES]],
        changed[["date", *DEMAND_FEATURES]],
    )

    # а изменение спроса в день t влияет только на признаки дня t+1 и позже
    modified2 = history.copy()
    modified2.loc[28, "demand"] = 500
    changed2 = build_demand_features(modified2, skus)
    before = base[base["date"] <= pd.Timestamp("2025-01-29")][["date", *DEMAND_FEATURES]].reset_index(drop=True)
    after = changed2[changed2["date"] <= pd.Timestamp("2025-01-29")][["date", *DEMAND_FEATURES]].reset_index(drop=True)
    pd.testing.assert_frame_equal(before, after)
    next_day = changed2[changed2["date"] == pd.Timestamp("2025-01-30")].iloc[0]
    assert next_day["demand_lag_1"] == 500


def test_split_by_time_is_chronological_and_disjoint():
    dates = pd.date_range("2025-01-01", periods=100, freq="D")
    df = pd.DataFrame({"date": dates, "value": np.arange(100)})
    train, val, test = split_by_time(df, val_frac=0.15, test_frac=0.20)

    assert len(test) == 20
    assert len(val) == 15
    assert len(train) == 65
    assert train["date"].max() < val["date"].min()
    assert val["date"].max() < test["date"].min()
    assert set(train["date"]) | set(val["date"]) | set(test["date"]) == set(dates)
    assert not (set(train["date"]) & set(val["date"]))
    assert not (set(val["date"]) & set(test["date"]))


def test_stockout_features_and_derived_values():
    history, skus = _single_sku_frames(40)
    history["demand"] = 10
    history["stock_on_hand"] = 100
    labels = np.zeros(40)
    labels[-5:] = np.nan
    labels[30] = 1.0
    history["stockout_within_lead_time"] = labels

    features = build_stockout_features(history, skus, labeled_only=False)
    assert len(features) == 40 - 27
    row = features.iloc[-1]
    assert row["avg_demand_7"] == pytest.approx(10.0)
    assert row["avg_demand_28"] == pytest.approx(10.0)
    assert row["demand_std_28"] == pytest.approx(0.0)
    assert row["stock_cover_days"] == pytest.approx(10.0)
    assert row["stock_vs_reorder"] == pytest.approx(2.0)
    assert row["demand_trend"] == pytest.approx(1.0)
    assert row["demand_volatility"] == pytest.approx(0.0)
    assert set(STOCKOUT_FEATURES) <= set(features.columns)

    labeled = build_stockout_features(history, skus, labeled_only=True)
    # прогревочные 27 дней отброшены, последние 5 дней без метки — итого 8 размеченных дней
    assert len(labeled) == 8
    assert labeled["stockout_within_lead_time"].isna().sum() == 0
    assert labeled.loc[labeled["date"] == pd.Timestamp("2025-01-31"), "stockout_within_lead_time"].iloc[0] == 1.0


def test_anomaly_features_and_medians():
    ops = pd.DataFrame(
        [
            {
                "operation_id": "OP-1",
                "sku_id": "S1",
                "operation_type": "shipment",
                "warehouse_zone": "A",
                "quantity": 10,
                "unit_cost": 5.0,
                "total_value": 50.0,
                "duration_min": 12.0,
                "timestamp": "2025-01-01 10:00:00",
            },
            {
                "operation_id": "OP-2",
                "sku_id": "S1",
                "operation_type": "shipment",
                "warehouse_zone": "A",
                "quantity": 12,
                "unit_cost": 5.0,
                "total_value": 60.0,
                "duration_min": 14.0,
                "timestamp": "2025-01-02 11:00:00",
            },
            {
                "operation_id": "OP-3",
                "sku_id": "S1",
                "operation_type": "receipt",
                "warehouse_zone": "A",
                "quantity": 100,
                "unit_cost": 5.0,
                "total_value": 500.0,
                "duration_min": 30.0,
                "timestamp": "2025-01-03 12:00:00",
            },
        ]
    )
    skus = pd.DataFrame([{"sku_id": "S1", "warehouse_zone": "B"}])
    medians = compute_anomaly_medians(ops, skus)
    assert medians["by_sku_type"]["S1|shipment"] == 11.0
    assert medians["by_type"]["receipt"] == 100.0
    assert medians["sku_zones"] == {"S1": "B"}

    api_like = pd.DataFrame(
        [
            {
                "operation_id": "OP-10",
                "sku_id": "S1",
                "operation_type": "shipment",
                "quantity": 10,
                "unit_cost": 5.0,
                "total_value": 200.0,
                "duration_min": 15.0,
                "timestamp": "2025-02-01 21:30:00",
                "warehouse_zone": None,
            },
            {
                "operation_id": None,
                "sku_id": None,
                "operation_type": "shipment",
                "quantity": 8,
                "unit_cost": 5.0,
                "total_value": None,
                "duration_min": 10.0,
                "timestamp": "2025-02-01 10:00:00",
                "warehouse_zone": None,
            },
        ]
    )
    features = build_anomaly_features(api_like, medians)
    first, second = features.iloc[0], features.iloc[1]
    assert first["quantity_ratio"] == pytest.approx(10 / 11)
    assert first["value_ratio"] == pytest.approx(4.0)
    assert first["is_off_hours"] == 1
    assert first["hour"] == 21
    assert first["warehouse_zone"] == "B"

    assert second["quantity_ratio"] == pytest.approx(8 / 11)
    assert second["total_value"] == pytest.approx(40.0)
    assert second["value_ratio"] == pytest.approx(1.0)
    assert second["is_off_hours"] == 0
    assert second["warehouse_zone"] == "A"
    assert set(ANOMALY_FEATURES) <= set(features.columns)
