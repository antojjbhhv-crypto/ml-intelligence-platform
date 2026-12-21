"""Конструирование признаков, разбиения по времени и вспомогательные преобразования."""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Прогноз спроса
# ---------------------------------------------------------------------------

DEMAND_LAGS = (1, 7, 14, 28)
DEMAND_WINDOWS = (7, 28)

SKU_STATIC_COLUMNS = ["category", "lead_time_days", "reorder_point", "unit_cost", "warehouse_zone"]

DEMAND_NUMERIC_FEATURES = [
    "demand_lag_1",
    "demand_lag_7",
    "demand_lag_14",
    "demand_lag_28",
    "demand_roll_mean_7",
    "demand_roll_std_7",
    "demand_roll_mean_28",
    "demand_roll_std_28",
    "promo_days_7",
    "day_of_week",
    "month",
    "day_of_year_sin",
    "day_of_year_cos",
    "is_weekend",
    "time_index",
    "lead_time_days",
    "reorder_point",
    "unit_cost",
]
DEMAND_CATEGORICAL_FEATURES = ["category"]
DEMAND_FEATURES = DEMAND_NUMERIC_FEATURES + DEMAND_CATEGORICAL_FEATURES
DEMAND_TARGET = "demand"


def _merge_static(history: pd.DataFrame, skus: pd.DataFrame) -> pd.DataFrame:
    df = history.copy()
    df["date"] = pd.to_datetime(df["date"])
    static = skus[["sku_id", *SKU_STATIC_COLUMNS]].drop_duplicates("sku_id")
    merged = df.merge(static, on="sku_id", how="left", validate="many_to_one")
    if merged["category"].isna().any():
        unknown = sorted(merged.loc[merged["category"].isna(), "sku_id"].unique().tolist())[:5]
        raise ValueError(f"Неизвестные SKU в истории: {unknown}")
    return merged.sort_values(["sku_id", "date"]).reset_index(drop=True)


def build_demand_features(history: pd.DataFrame, skus: pd.DataFrame) -> pd.DataFrame:
    """Признаки для прогноза спроса на день t строятся только по данным до t-1."""
    df = _merge_static(history, skus)
    grouped = df.groupby("sku_id", sort=False)["demand"]
    for lag in DEMAND_LAGS:
        df[f"demand_lag_{lag}"] = grouped.shift(lag)
    for window in DEMAND_WINDOWS:
        df[f"demand_roll_mean_{window}"] = grouped.transform(
            lambda s, w=window: s.shift(1).rolling(w, min_periods=w).mean()
        )
        df[f"demand_roll_std_{window}"] = grouped.transform(
            lambda s, w=window: s.shift(1).rolling(w, min_periods=w).std()
        )
    df["promo_days_7"] = df.groupby("sku_id", sort=False)["promo"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).sum()
    )

    dt = df["date"].dt
    df["day_of_week"] = dt.dayofweek.astype(int)
    df["month"] = dt.month.astype(int)
    doy = dt.dayofyear.astype(float)
    df["day_of_year_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["day_of_year_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["is_weekend"] = (dt.dayofweek >= 5).astype(int)
    start = df["date"].min()
    df["time_index"] = (df["date"] - start).dt.days.astype(int)

    return df.dropna(subset=DEMAND_FEATURES).reset_index(drop=True)


def split_by_time(
    df: pd.DataFrame,
    val_frac: float,
    test_frac: float,
    date_col: str = "date",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Хронологическое разбиение на train / validation / test по уникальным датам."""
    dates = np.sort(df[date_col].unique())
    n = len(dates)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(f"Слишком короткий ряд для разбиения: {n} дат")
    train_dates = dates[:n_train]
    val_dates = dates[n_train : n_train + n_val]
    test_dates = dates[n_train + n_val :]
    col = df[date_col]
    train = df[col.isin(train_dates)].reset_index(drop=True)
    val = df[col.isin(val_dates)].reset_index(drop=True)
    test = df[col.isin(test_dates)].reset_index(drop=True)
    return train, val, test


# ---------------------------------------------------------------------------
# Риск дефицита
# ---------------------------------------------------------------------------

STOCKOUT_PRIMARY_FEATURES = [
    "stock_on_hand",
    "reorder_point",
    "lead_time_days",
    "avg_demand_7",
    "avg_demand_28",
    "demand_std_28",
    "promo_days_7",
    "category",
]
STOCKOUT_DERIVED_FEATURES = [
    "stock_cover_days",
    "stock_vs_reorder",
    "demand_trend",
    "demand_volatility",
]
STOCKOUT_NUMERIC_FEATURES = [
    "stock_on_hand",
    "reorder_point",
    "lead_time_days",
    "avg_demand_7",
    "avg_demand_28",
    "demand_std_28",
    "stock_cover_days",
    "stock_vs_reorder",
    "demand_trend",
    "demand_volatility",
    "promo_days_7",
]
STOCKOUT_CATEGORICAL_FEATURES = ["category"]
STOCKOUT_FEATURES = STOCKOUT_NUMERIC_FEATURES + STOCKOUT_CATEGORICAL_FEATURES
STOCKOUT_LABEL = "stockout_within_lead_time"


def derive_stockout_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    stock = out["stock_on_hand"].astype(float).clip(lower=0)
    avg7 = out["avg_demand_7"].astype(float).clip(lower=0.5)
    avg28 = out["avg_demand_28"].astype(float).clip(lower=0.5)
    out["stock_cover_days"] = (stock / avg7).clip(lower=0, upper=365)
    out["stock_vs_reorder"] = stock / out["reorder_point"].astype(float).clip(lower=1)
    out["demand_trend"] = avg7 / avg28
    out["demand_volatility"] = out["demand_std_28"].astype(float) / avg28
    return out


def build_stockout_features(
    history: pd.DataFrame,
    skus: pd.DataFrame,
    labeled_only: bool = False,
) -> pd.DataFrame:
    df = _merge_static(history, skus)
    demand = df.groupby("sku_id", sort=False)["demand"]
    df["avg_demand_7"] = demand.transform(lambda s: s.rolling(7, min_periods=7).mean())
    df["avg_demand_28"] = demand.transform(lambda s: s.rolling(28, min_periods=28).mean())
    df["demand_std_28"] = demand.transform(lambda s: s.rolling(28, min_periods=28).std())
    df["promo_days_7"] = df.groupby("sku_id", sort=False)["promo"].transform(
        lambda s: s.rolling(7, min_periods=1).sum()
    )
    df = derive_stockout_features(df)
    df = df.dropna(subset=["avg_demand_7", "avg_demand_28", "demand_std_28"])
    if labeled_only:
        df = df[df[STOCKOUT_LABEL].notna()]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Обнаружение аномалий
# ---------------------------------------------------------------------------

ANOMALY_NUMERIC_FEATURES = [
    "quantity",
    "log_quantity",
    "unit_cost",
    "total_value",
    "log_total_value",
    "value_per_unit",
    "value_ratio",
    "quantity_ratio",
    "hour",
    "is_off_hours",
    "day_of_week",
    "duration_min",
    "log_duration",
]
ANOMALY_CATEGORICAL_FEATURES = ["operation_type", "warehouse_zone"]
ANOMALY_FEATURES = ANOMALY_NUMERIC_FEATURES + ANOMALY_CATEGORICAL_FEATURES


def compute_anomaly_medians(operations: pd.DataFrame, skus: pd.DataFrame | None = None) -> dict:
    """Медианы типичного количества по (SKU, тип операции) для признака quantity_ratio."""
    ops = operations.copy()
    ops["_qty"] = ops["quantity"].astype(float)
    by_type = ops.groupby("operation_type")["_qty"].median().to_dict()
    by_sku_type = ops.groupby(["sku_id", "operation_type"])["_qty"].median()
    medians: dict = {
        "by_sku_type": {f"{sku}|{op}": float(v) for (sku, op), v in by_sku_type.items()},
        "by_type": {str(k): float(v) for k, v in by_type.items()},
        "overall": float(ops["_qty"].median()) if len(ops) else 1.0,
        "sku_zones": {},
        "default_zone": "A",
    }
    if skus is not None and {"sku_id", "warehouse_zone"} <= set(skus.columns):
        medians["sku_zones"] = {str(r.sku_id): str(r.warehouse_zone) for r in skus.itertuples()}
    return medians


def _lookup_qty_median(sku_id: str, op_type: str, medians: dict) -> float:
    value = medians.get("by_sku_type", {}).get(f"{sku_id}|{op_type}")
    if value and value > 0:
        return float(value)
    value = medians.get("by_type", {}).get(str(op_type))
    if value and value > 0:
        return float(value)
    return max(float(medians.get("overall") or 1.0), 1.0)


def build_anomaly_features(operations: pd.DataFrame, medians: dict) -> pd.DataFrame:
    """Признаки для скоринга складских операций (общие для обучения и API)."""
    df = operations.copy().reset_index(drop=True)
    ts = pd.to_datetime(df["timestamp"])
    df["hour"] = ts.dt.hour.astype(int)
    df["day_of_week"] = ts.dt.dayofweek.astype(int)
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).clip(lower=0).astype(float)
    df["unit_cost"] = pd.to_numeric(df["unit_cost"], errors="coerce").fillna(0).clip(lower=0).astype(float)
    df["operation_type"] = df["operation_type"].astype(str)

    if "sku_id" in df.columns:
        sku_series = df["sku_id"].astype("string").fillna("UNKNOWN").astype(str)
    else:
        sku_series = pd.Series(["UNKNOWN"] * len(df), index=df.index)
    df["_sku"] = sku_series

    zones_map = medians.get("sku_zones", {})
    default_zone = str(medians.get("default_zone", "A"))
    raw_zones = df["warehouse_zone"].tolist() if "warehouse_zone" in df.columns else [None] * len(df)
    zones = [
        str(z) if isinstance(z, str) and z else zones_map.get(sku, default_zone)
        for sku, z in zip(sku_series.tolist(), raw_zones, strict=True)
    ]
    df["warehouse_zone"] = zones

    if "total_value" in df.columns:
        total_value = pd.to_numeric(df["total_value"], errors="coerce")
    else:
        total_value = pd.Series(np.nan, index=df.index, dtype=float)
    df["total_value"] = total_value.fillna(df["quantity"] * df["unit_cost"]).clip(lower=0)

    df["log_quantity"] = np.log1p(df["quantity"])
    df["log_total_value"] = np.log1p(df["total_value"])
    df["value_per_unit"] = df["total_value"] / df["quantity"].clip(lower=1)
    df["value_ratio"] = df["value_per_unit"] / df["unit_cost"].clip(lower=0.01)

    pair_medians = [
        _lookup_qty_median(sku, op, medians)
        for sku, op in zip(sku_series.tolist(), df["operation_type"].tolist(), strict=True)
    ]
    df["quantity_ratio"] = df["quantity"] / pd.Series(pair_medians, index=df.index).clip(lower=1e-6)
    df["is_off_hours"] = ((df["hour"] < 8) | (df["hour"] >= 20)).astype(int)
    df["duration_min"] = pd.to_numeric(df["duration_min"], errors="coerce").fillna(0).clip(lower=0).astype(float)
    df["log_duration"] = np.log1p(df["duration_min"])
    return df
