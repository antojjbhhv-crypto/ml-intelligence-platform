"""Pydantic-контракты REST API."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

OperationType = Literal["receipt", "shipment", "transfer", "adjustment", "write_off"]
RiskLevel = Literal["low", "medium", "high"]


class ModelInfo(BaseModel):
    model_name: str
    model_version: str


# --- Прогноз спроса ---------------------------------------------------------


class DemandPredictionRequest(BaseModel):
    sku_id: str = Field(..., min_length=1, examples=["SKU-001"])
    horizon_days: int = Field(default=7, ge=1, le=14, description="Горизонт прогноза, дней (1–14)")


class DemandPoint(BaseModel):
    date: date
    predicted_demand: float


class DemandPredictionResponse(ModelInfo):
    sku_id: str
    horizon_days: int
    generated_at: datetime
    predictions: list[DemandPoint]


# --- Риск дефицита ----------------------------------------------------------


class StockoutPredictionRequest(BaseModel):
    sku_id: str = Field(..., min_length=1, examples=["SKU-001"])
    stock_on_hand: float | None = Field(default=None, ge=0, description="Остаток на конец дня")
    reorder_point: float | None = Field(default=None, gt=0)
    lead_time_days: float | None = Field(default=None, gt=0)
    avg_demand_7: float | None = Field(default=None, ge=0)
    avg_demand_28: float | None = Field(default=None, ge=0)
    demand_std_28: float | None = Field(default=None, ge=0)
    promo_days_7: float | None = Field(default=None, ge=0, le=7)
    category: str | None = None


class StockoutPredictionResponse(ModelInfo):
    sku_id: str
    generated_at: datetime
    probability: float = Field(..., ge=0, le=1)
    threshold: float = Field(..., ge=0, le=1)
    will_stockout: bool
    risk_level: RiskLevel
    features_used: dict[str, float | str]


# --- Аномалии ---------------------------------------------------------------


class OperationInput(BaseModel):
    operation_id: str | None = Field(default=None, examples=["OP-000123"])
    sku_id: str | None = Field(default=None, examples=["SKU-001"])
    operation_type: OperationType
    quantity: float = Field(..., gt=0)
    timestamp: datetime
    duration_min: float = Field(..., ge=0)
    unit_cost: float = Field(..., ge=0)
    total_value: float | None = Field(default=None, ge=0, description="По умолчанию quantity * unit_cost")
    warehouse_zone: str | None = Field(default=None, examples=["A"])


class AnomalyDetectionRequest(BaseModel):
    operations: list[OperationInput] = Field(..., min_length=1, max_length=1000)


class AnomalyResult(BaseModel):
    index: int
    operation_id: str
    sku_id: str | None
    is_anomaly: bool
    anomaly_score: float
    signals: list[str]


class AnomalyDetectionResponse(ModelInfo):
    generated_at: datetime
    total: int
    anomalies_count: int
    results: list[AnomalyResult]


# --- Справочники и служебные ответы ----------------------------------------


class SkuInfo(BaseModel):
    sku_id: str
    name: str
    category: str
    unit_cost: float
    lead_time_days: int
    reorder_point: int
    warehouse_zone: str


class SkuHistoryPoint(BaseModel):
    date: date
    demand: int
    promo: int
    stock_on_hand: int
    stockout_flag: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    database: Literal["ok", "unavailable"]
    models: dict[str, str | None]
    detail: str | None = None
