"""Генератор синтетического датасета складских операций.

Создаёт три файла:
    skus.csv                 — справочник товаров;
    demand_history.csv       — дневную историю спроса и остатков;
    warehouse_operations.csv — журнал складских операций с внедрёнными аномалиями.

Генератор детерминирован при фиксированном seed.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mlplatform.config import DataConfig

CATEGORY_PROFILES: dict[str, dict[str, object]] = {
    "Electronics": {"weight": 0.20, "cost": (60.0, 450.0), "base_daily": (5.0, 28.0)},
    "Home Appliances": {"weight": 0.20, "cost": (35.0, 220.0), "base_daily": (6.0, 30.0)},
    "Tools": {"weight": 0.22, "cost": (12.0, 90.0), "base_daily": (8.0, 45.0)},
    "Office Supplies": {"weight": 0.22, "cost": (2.0, 25.0), "base_daily": (15.0, 90.0)},
    "Auto Parts": {"weight": 0.16, "cost": (18.0, 160.0), "base_daily": (6.0, 36.0)},
}

OPERATION_TYPES = ["receipt", "shipment", "transfer", "adjustment", "write_off"]
OPERATION_PROBS = [0.25, 0.45, 0.12, 0.08, 0.10]
ZONES = ["A", "B", "C", "D"]
ANOMALY_TYPES = ["quantity_spike", "off_hours", "duration_outlier", "value_mismatch"]
ANOMALY_TYPE_PROBS = [0.35, 0.25, 0.20, 0.20]
WEEKDAY_FACTORS = np.array([0.88, 0.92, 0.96, 1.00, 1.10, 1.22, 0.78])


def _generate_skus(cfg: DataConfig, rng: np.random.Generator) -> pd.DataFrame:
    categories = list(CATEGORY_PROFILES)
    weights = np.array([CATEGORY_PROFILES[c]["weight"] for c in categories], dtype=float)
    weights = weights / weights.sum()
    chosen = rng.choice(categories, size=cfg.n_skus, p=weights)

    rows = []
    for idx, category in enumerate(chosen, start=1):
        profile = CATEGORY_PROFILES[category]
        cost_low, cost_high = profile["cost"]  # type: ignore[misc]
        demand_low, demand_high = profile["base_daily"]  # type: ignore[misc]
        base_daily = float(np.round(rng.uniform(demand_low, demand_high), 1))
        lead_time = int(rng.integers(3, 15))
        unit_cost = float(np.round(rng.uniform(cost_low, cost_high), 2))
        reorder_point = int(np.ceil(base_daily * (lead_time + 2) * rng.uniform(1.0, 1.25)))
        order_qty = int(np.ceil(base_daily * (lead_time + 21) * rng.uniform(0.9, 1.15)))
        rows.append(
            {
                "sku_id": f"SKU-{idx:03d}",
                "name": f"{category} {idx:03d}",
                "category": category,
                "unit_cost": unit_cost,
                "lead_time_days": lead_time,
                "reorder_point": reorder_point,
                "order_qty": order_qty,
                "base_daily_demand": base_daily,
                "warehouse_zone": str(rng.choice(ZONES)),
            }
        )
    return pd.DataFrame(rows)


def _generate_demand_series(
    sku: pd.Series,
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
    cfg: DataConfig,
) -> tuple[np.ndarray, np.ndarray]:
    days = len(dates)
    base = float(sku["base_daily_demand"])
    dow = dates.dayofweek.to_numpy()
    weekday = WEEKDAY_FACTORS[dow]

    amp = rng.uniform(0.08, 0.28)
    phase = rng.uniform(0, 2 * np.pi)
    seasonal = 1.0 + amp * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365.25 + phase)

    growth = rng.choice([0.0, 0.0, 0.01, 0.02])
    trend = (1.0 + growth) ** (np.arange(days) / 30.0)

    promo = np.zeros(days, dtype=int)
    n_events = int(rng.integers(1, cfg.max_promo_events + 1))
    if days > 40:
        for _ in range(n_events):
            start = int(rng.integers(10, days - 12))
            length = int(rng.integers(2, 7))
            promo[start : start + length] = 1

    promo_multiplier = np.ones(days)
    promo_lift = rng.uniform(1.5, 2.2)
    promo_multiplier[promo == 1] = promo_lift

    noise = np.clip(rng.normal(1.0, 0.16, size=days), 0.45, 1.9)
    lam = base * weekday * seasonal * trend * promo_multiplier * noise
    demand = np.maximum(0, np.round(lam)).astype(int)
    return demand, promo


def _simulate_stock(
    demand: np.ndarray,
    sku: pd.Series,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    days = len(demand)
    lead_time = int(sku["lead_time_days"])
    reorder_point = int(sku["reorder_point"])
    order_qty = int(sku["order_qty"])

    stock = float(order_qty + reorder_point)
    pending: list[tuple[int, float]] = []
    stock_hist = np.zeros(days, dtype=int)
    stockout_flag = np.zeros(days, dtype=int)
    delay_choices = np.array([0, 1, 2])

    for i in range(days):
        arrivals = sum(qty for day, qty in pending if day <= i)
        if arrivals:
            stock += arrivals
            pending = [(day, qty) for day, qty in pending if day > i]

        day_demand = float(demand[i])
        sold = min(stock, day_demand)
        unmet = day_demand - sold
        stock -= sold
        if unmet > 0:
            stockout_flag[i] = 1
        stock_hist[i] = int(stock)

        if stock <= reorder_point and not pending:
            delay = int(rng.choice(delay_choices, p=[0.6, 0.3, 0.1]))
            pending.append((i + lead_time + delay, float(order_qty)))

    labels = np.full(days, np.nan)
    for i in range(days):
        if i + lead_time < days:
            labels[i] = float(stockout_flag[i + 1 : i + lead_time + 1].max())
    return stock_hist, stockout_flag, labels


def _generate_demand_history(
    skus: pd.DataFrame,
    cfg: DataConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    dates = pd.date_range(cfg.start_date, periods=cfg.days, freq="D")
    frames = []
    for _, sku in skus.iterrows():
        demand, promo = _generate_demand_series(sku, dates, rng, cfg)
        stock_hist, stockout_flag, labels = _simulate_stock(demand, sku, rng)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates.strftime("%Y-%m-%d"),
                    "sku_id": sku["sku_id"],
                    "demand": demand,
                    "promo": promo,
                    "stock_on_hand": stock_hist,
                    "stockout_flag": stockout_flag,
                    "stockout_within_lead_time": labels,
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["sku_id", "date"]).reset_index(drop=True)
    return df


def _generate_operations(
    skus: pd.DataFrame,
    cfg: DataConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    n_ops = cfg.n_operations
    dates = pd.date_range(cfg.start_date, periods=cfg.days, freq="D")
    sku_ids = skus["sku_id"].to_numpy()
    sku_index = rng.integers(0, len(sku_ids), size=n_ops)
    base = skus["base_daily_demand"].to_numpy()
    cost = skus["unit_cost"].to_numpy()
    zone = skus["warehouse_zone"].to_numpy()

    op_types = rng.choice(OPERATION_TYPES, size=n_ops, p=OPERATION_PROBS)

    quantities = np.zeros(n_ops, dtype=int)
    typical_pair = np.zeros(n_ops, dtype=float)
    for i in range(n_ops):
        op = op_types[i]
        b = float(base[sku_index[i]])
        if op == "receipt":
            typical = max(2.0, b * float(rng.uniform(5.0, 10.0)))
        elif op == "shipment":
            typical = max(1.0, b * float(rng.uniform(0.6, 1.4)))
        elif op == "transfer":
            typical = max(1.0, b * float(rng.uniform(0.4, 1.0)))
        elif op == "adjustment":
            typical = float(max(1, round(rng.uniform(1.0, 8.0))))
        else:
            typical = max(1.0, b * float(rng.uniform(0.1, 0.35)))
        typical_pair[i] = typical
        quantities[i] = max(1, int(round(typical * float(rng.uniform(0.7, 1.3)))))

    day_offsets = rng.integers(0, cfg.days, size=n_ops)
    hours = rng.integers(8, 20, size=n_ops)
    minutes = rng.integers(0, 60, size=n_ops)
    timestamps = [
        dates[d] + pd.Timedelta(hours=int(h), minutes=int(m))
        for d, h, m in zip(day_offsets, hours, minutes)
    ]

    sizes = np.sqrt(quantities)
    type_factor = np.where(np.isin(op_types, ["receipt", "transfer"]), 1.8, 1.0)
    duration = np.clip(rng.normal(10.0 + 0.4 * sizes * type_factor, 5.0), 4.0, 75.0)
    operator_idx = rng.integers(1, 9, size=n_ops)

    unit_cost = cost[sku_index]
    total_value = np.round(quantities * unit_cost, 2)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "sku_id": sku_ids[sku_index],
            "operation_type": op_types,
            "warehouse_zone": zone[sku_index],
            "quantity": quantities,
            "unit_cost": unit_cost,
            "total_value": total_value,
            "duration_min": np.round(duration, 1),
            "operator_id": [f"OP{op:02d}" for op in operator_idx],
            "is_anomaly": 0,
            "anomaly_type": "none",
            "_typical": typical_pair,
        }
    )
    df = df.sort_values("timestamp").reset_index(drop=True)
    typical_values = df["_typical"].to_numpy()
    df = df.drop(columns=["_typical"])

    n_anomalies = max(1, int(round(n_ops * cfg.anomaly_rate)))
    anomaly_idx = rng.choice(n_ops, size=n_anomalies, replace=False)
    types = rng.choice(ANOMALY_TYPES, size=n_anomalies, p=ANOMALY_TYPE_PROBS)

    for idx, atype in zip(anomaly_idx, types, strict=True):
        if atype == "quantity_spike":
            qty = max(2, int(round(typical_values[idx] * float(rng.uniform(8.0, 25.0)))))
            df.at[idx, "quantity"] = qty
            df.at[idx, "total_value"] = round(qty * df.at[idx, "unit_cost"], 2)
        elif atype == "off_hours":
            ts = df.at[idx, "timestamp"]
            df.at[idx, "timestamp"] = ts.replace(hour=int(rng.integers(0, 5)), minute=int(rng.integers(0, 60)))
        elif atype == "duration_outlier":
            df.at[idx, "duration_min"] = round(
                float(df.at[idx, "duration_min"]) * float(rng.uniform(5.0, 10.0)) + float(rng.uniform(60.0, 120.0)),
                1,
            )
        else:  # value_mismatch
            factor = float(rng.uniform(3.5, 9.0)) if rng.random() < 0.7 else float(rng.uniform(0.05, 0.25))
            df.at[idx, "total_value"] = round(df.at[idx, "quantity"] * df.at[idx, "unit_cost"] * factor, 2)
        df.at[idx, "is_anomaly"] = 1
        df.at[idx, "anomaly_type"] = str(atype)

    df = df.sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "operation_id", [f"OP-{i:06d}" for i in range(1, len(df) + 1)])
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df


def generate_dataset(cfg: DataConfig, out_dir: str | Path, overwrite: bool = True) -> dict:
    """Сгенерировать датасет и сохранить CSV + dataset_stats.json.

    Возвращает словарь со сводной статистикой.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    target = out_path / "demand_history.csv"
    if target.exists() and not overwrite:
        return json.loads((out_path / "dataset_stats.json").read_text(encoding="utf-8"))

    rng = np.random.default_rng(cfg.seed)
    skus = _generate_skus(cfg, rng)
    history = _generate_demand_history(skus, cfg, rng)
    operations = _generate_operations(skus, cfg, rng)

    skus.to_csv(out_path / "skus.csv", index=False)
    history.to_csv(out_path / "demand_history.csv", index=False)
    operations.to_csv(out_path / "warehouse_operations.csv", index=False)

    labeled_stockout = history["stockout_within_lead_time"].dropna()
    op_counts = operations["anomaly_type"].value_counts().to_dict()
    stats = {
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": cfg.seed,
        "start_date": cfg.start_date,
        "end_date": (pd.Timestamp(cfg.start_date) + pd.Timedelta(days=cfg.days - 1)).strftime("%Y-%m-%d"),
        "skus": int(len(skus)),
        "days": int(cfg.days),
        "demand_history_rows": int(len(history)),
        "operations_rows": int(len(operations)),
        "stockout_rate_labeled": round(float(labeled_stockout.mean()), 4) if len(labeled_stockout) else 0.0,
        "stockout_rows_labeled": int(len(labeled_stockout)),
        "anomalies": int(operations["is_anomaly"].sum()),
        "anomaly_rate": round(float(operations["is_anomaly"].mean()), 4),
        "anomaly_types": {str(k): int(v) for k, v in op_counts.items()},
        "categories": {str(k): int(v) for k, v in skus["category"].value_counts().items()},
    }
    (out_path / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats
