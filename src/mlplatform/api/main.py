"""FastAPI-приложение ML Intelligence Platform."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from mlplatform import __version__
from mlplatform.api.db import check_db, init_db, make_engine, write_prediction_log
from mlplatform.config import Settings, get_settings
from mlplatform.serving.predictor import ModelService, ModelsNotAvailableError, UnknownSkuError
from mlplatform.serving.schemas import (
    AnomalyDetectionRequest,
    AnomalyDetectionResponse,
    AnomalyResult,
    DemandPredictionRequest,
    DemandPredictionResponse,
    HealthResponse,
    SkuHistoryPoint,
    SkuInfo,
    StockoutPredictionRequest,
    StockoutPredictionResponse,
)
from mlplatform.training.pipeline import ANOMALY_MODEL, DEMAND_MODEL, STOCKOUT_MODEL

logger = logging.getLogger("mlplatform.api")
ENDPOINTS = (DEMAND_MODEL, STOCKOUT_MODEL, ANOMALY_MODEL)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = make_engine(settings.database_url)
        app.state.engine = engine
        app.state.db_ok = False
        try:
            init_db(engine)
            app.state.db_ok = check_db(engine)
        except Exception as exc:  # noqa: BLE001
            logger.warning("База данных недоступна: %s", exc)

        app.state.service = None
        app.state.service_error = None
        try:
            app.state.service = ModelService(settings)
        except ModelsNotAvailableError as exc:
            app.state.service_error = str(exc)
            logger.warning("Сервис моделей недоступен: %s", exc)
        except Exception as exc:  # noqa: BLE001
            app.state.service_error = f"Не удалось инициализировать модели: {exc}"
            logger.exception("Ошибка инициализации ModelService")
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title="ML Intelligence Platform",
        description=(
            "Учебно-практическая ML-платформа: прогноз спроса, риск дефицита и обнаружение "
            "аномалий складских операций."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.status_code, "message": str(exc.detail)}},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": 422,
                    "message": "Ошибка валидации запроса",
                    "details": jsonable_encoder(exc.errors()),
                }
            },
        )

    def get_service(request: Request) -> ModelService:
        service = getattr(request.app.state, "service", None)
        if service is None:
            detail = getattr(request.app.state, "service_error", None) or "Модели не загружены"
            raise HTTPException(status_code=503, detail=detail)
        return service

    def log_event(
        request: Request,
        endpoint: str,
        sku_id: str | None,
        request_payload: dict,
        response_payload: dict,
        model_name: str,
        model_version: str,
    ) -> None:
        engine = getattr(request.app.state, "engine", None)
        if engine is None:
            return
        try:
            write_prediction_log(
                engine,
                endpoint=endpoint,
                sku_id=sku_id,
                request_payload=request_payload,
                response_payload=response_payload,
                model_name=model_name,
                model_version=model_version,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Не удалось записать prediction_log: %s", exc)

    # ------------------------------------------------------------- system
    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        service = getattr(request.app.state, "service", None)
        engine = getattr(request.app.state, "engine", None)
        db_ok = check_db(engine) if engine is not None else False
        if service is not None:
            models: dict[str, str | None] = {
                name: info["version"] for name, info in service.models_status().items()
            }
        else:
            models = {name: None for name in ENDPOINTS}
        status = "ok" if service is not None and db_ok else "degraded"
        detail = getattr(request.app.state, "service_error", None) if service is None else None
        return HealthResponse(
            status=status,
            version=__version__,
            database="ok" if db_ok else "unavailable",
            models=models,
            detail=detail,
        )

    # -------------------------------------------------------- predictions
    @app.post("/api/v1/predict/demand", response_model=DemandPredictionResponse, tags=["predictions"])
    def predict_demand(payload: DemandPredictionRequest, request: Request) -> DemandPredictionResponse:
        service = get_service(request)
        try:
            predictions = service.predict_demand(payload.sku_id, payload.horizon_days)
        except UnknownSkuError as exc:
            raise HTTPException(status_code=404, detail=f"SKU '{payload.sku_id}' не найден") from exc
        metadata = service.demand_metadata
        response = DemandPredictionResponse(
            sku_id=payload.sku_id,
            horizon_days=payload.horizon_days,
            generated_at=datetime.now(UTC),
            predictions=predictions,
            model_name=metadata["model_name"],
            model_version=metadata["version"],
        )
        log_event(
            request,
            "predict_demand",
            payload.sku_id,
            payload.model_dump(mode="json"),
            response.model_dump(mode="json"),
            response.model_name,
            response.model_version,
        )
        return response

    @app.post("/api/v1/predict/stockout", response_model=StockoutPredictionResponse, tags=["predictions"])
    def predict_stockout(payload: StockoutPredictionRequest, request: Request) -> StockoutPredictionResponse:
        service = get_service(request)
        overrides = payload.model_dump(exclude={"sku_id"}, exclude_none=True)
        try:
            result = service.predict_stockout(payload.sku_id, overrides)
        except UnknownSkuError as exc:
            raise HTTPException(status_code=404, detail=f"SKU '{payload.sku_id}' не найден") from exc
        metadata = service.stockout_metadata
        response = StockoutPredictionResponse(
            sku_id=payload.sku_id,
            generated_at=datetime.now(UTC),
            probability=result["probability"],
            threshold=result["threshold"],
            will_stockout=result["will_stockout"],
            risk_level=result["risk_level"],
            features_used=result["features_used"],
            model_name=metadata["model_name"],
            model_version=metadata["version"],
        )
        log_event(
            request,
            "predict_stockout",
            payload.sku_id,
            payload.model_dump(mode="json"),
            response.model_dump(mode="json"),
            response.model_name,
            response.model_version,
        )
        return response

    @app.post("/api/v1/detect/anomalies", response_model=AnomalyDetectionResponse, tags=["predictions"])
    def detect_anomalies(payload: AnomalyDetectionRequest, request: Request) -> AnomalyDetectionResponse:
        service = get_service(request)
        operations = [op.model_dump() for op in payload.operations]
        results = service.detect_anomalies(operations)
        metadata = service.anomaly_metadata
        anomalies_count = sum(1 for item in results if item["is_anomaly"])
        response = AnomalyDetectionResponse(
            generated_at=datetime.now(UTC),
            total=len(results),
            anomalies_count=anomalies_count,
            results=[AnomalyResult(**item) for item in results],
            model_name=metadata["model_name"],
            model_version=metadata["version"],
        )
        log_event(
            request,
            "detect_anomalies",
            None,
            payload.model_dump(mode="json"),
            response.model_dump(mode="json"),
            response.model_name,
            response.model_version,
        )
        return response

    # ------------------------------------------------------------- models
    @app.get("/api/v1/models/metrics", tags=["models"])
    def models_metrics() -> Any:
        if not settings.metrics_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Метрики ещё не рассчитаны. Запустите: python scripts/train_models.py",
            )
        return JSONResponse(json.loads(settings.metrics_path.read_text(encoding="utf-8")))

    # ------------------------------------------------------------ catalog
    @app.get("/api/v1/skus", response_model=list[SkuInfo], tags=["catalog"])
    def list_skus(request: Request) -> list[dict]:
        service = get_service(request)
        return service.skus_catalog()

    @app.get("/api/v1/skus/{sku_id}/history", response_model=list[SkuHistoryPoint], tags=["catalog"])
    def sku_history(
        sku_id: str,
        request: Request,
        days: int = Query(default=60, ge=1, le=365),
    ) -> list[dict]:
        service = get_service(request)
        try:
            return service.history_for_sku(sku_id, days)
        except UnknownSkuError as exc:
            raise HTTPException(status_code=404, detail=f"SKU '{sku_id}' не найден") from exc

    return app


app = create_app()
