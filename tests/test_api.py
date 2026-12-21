"""Тесты REST API: контракты, коды ошибок, журнал предсказаний."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from mlplatform.api.main import create_app
from mlplatform.training.pipeline import ANOMALY_MODEL, DEMAND_MODEL, MODEL_NAMES, STOCKOUT_MODEL


@pytest.fixture()
def api(trained_project, tmp_path):
    db_path = tmp_path / "api_test.db"
    settings = replace(trained_project, database_url=f"sqlite:///{db_path.as_posix()}")
    app = create_app(settings)
    with TestClient(app) as client:
        yield client, settings, db_path


def _sku_id(client: TestClient) -> str:
    response = client.get("/api/v1/skus")
    assert response.status_code == 200
    return response.json()[0]["sku_id"]


def test_health_ok(api):
    client, _, _ = api
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert set(body["models"]) == set(MODEL_NAMES)
    assert all(version == "test-v1" for version in body["models"].values())


def test_models_metrics(api):
    client, _, _ = api
    response = client.get("/api/v1/models/metrics")
    assert response.status_code == 200
    body = response.json()
    assert set(body["models"]) == set(MODEL_NAMES)
    assert body["models"][DEMAND_MODEL]["test"]["rmse"] > 0
    assert 0 <= body["models"][STOCKOUT_MODEL]["test"]["roc_auc"] <= 1
    assert 0 <= body["models"][ANOMALY_MODEL]["test"]["f1"] <= 1


def test_skus_and_history(api):
    client, _, _ = api
    skus = client.get("/api/v1/skus").json()
    assert len(skus) == 10
    assert {"sku_id", "name", "category", "unit_cost", "lead_time_days", "reorder_point", "warehouse_zone"} <= set(
        skus[0]
    )

    history = client.get(f"/api/v1/skus/{skus[0]['sku_id']}/history", params={"days": 5})
    assert history.status_code == 200
    rows = history.json()
    assert len(rows) == 5
    assert {"date", "demand", "promo", "stock_on_hand", "stockout_flag"} <= set(rows[0])

    missing = client.get("/api/v1/skus/SKU-999/history")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == 404
    assert "SKU-999" in missing.json()["error"]["message"]

    bad_days = client.get(f"/api/v1/skus/{skus[0]['sku_id']}/history", params={"days": 0})
    assert bad_days.status_code == 422
    assert bad_days.json()["error"]["code"] == 422


def test_predict_demand(api):
    client, _, _ = api
    sku_id = _sku_id(client)
    response = client.post("/api/v1/predict/demand", json={"sku_id": sku_id, "horizon_days": 5})
    assert response.status_code == 200
    body = response.json()
    assert body["sku_id"] == sku_id
    assert body["horizon_days"] == 5
    assert body["model_version"] == "test-v1"
    assert body["model_name"] in {"linear_regression", "random_forest", "xgboost"}
    predictions = body["predictions"]
    assert len(predictions) == 5
    dates = [point["date"] for point in predictions]
    assert dates == sorted(set(dates))
    assert all(point["predicted_demand"] >= 0 for point in predictions)
    assert pd.to_datetime(dates[0]) > pd.Timestamp("2025-01-01")

    unknown = client.post("/api/v1/predict/demand", json={"sku_id": "SKU-999", "horizon_days": 3})
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == 404

    too_long = client.post("/api/v1/predict/demand", json={"sku_id": sku_id, "horizon_days": 15})
    assert too_long.status_code == 422
    assert too_long.json()["error"]["code"] == 422

    zero = client.post("/api/v1/predict/demand", json={"sku_id": sku_id, "horizon_days": 0})
    assert zero.status_code == 422

    missing_field = client.post("/api/v1/predict/demand", json={"horizon_days": 3})
    assert missing_field.status_code == 422


def test_predict_stockout_and_what_if(api):
    client, _, _ = api
    sku_id = _sku_id(client)
    response = client.post("/api/v1/predict/stockout", json={"sku_id": sku_id})
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert 0.0 < body["threshold"] <= 1.0
    assert body["will_stockout"] == (body["probability"] >= body["threshold"])
    assert body["risk_level"] in {"low", "medium", "high"}
    if body["probability"] < 0.35:
        assert body["risk_level"] == "low"
    elif body["probability"] >= 0.65:
        assert body["risk_level"] == "high"
    else:
        assert body["risk_level"] == "medium"
    assert "stock_cover_days" in body["features_used"]
    assert body["features_used"]["category"]

    zero_stock = client.post(
        "/api/v1/predict/stockout",
        json={"sku_id": sku_id, "stock_on_hand": 0, "lead_time_days": 7},
    )
    assert zero_stock.status_code == 200
    zero_body = zero_stock.json()
    assert zero_body["features_used"]["stock_on_hand"] == 0.0
    assert zero_body["features_used"]["lead_time_days"] == 7.0
    assert zero_body["features_used"]["stock_cover_days"] == 0.0
    assert zero_body["features_used"]["stock_vs_reorder"] == 0.0
    assert 0.0 <= zero_body["probability"] <= 1.0
    assert zero_body["will_stockout"] == (zero_body["probability"] >= zero_body["threshold"])
    assert zero_body["risk_level"] in {"low", "medium", "high"}

    unknown = client.post("/api/v1/predict/stockout", json={"sku_id": "SKU-999"})
    assert unknown.status_code == 404

    invalid = client.post("/api/v1/predict/stockout", json={"sku_id": sku_id, "stock_on_hand": -5})
    assert invalid.status_code == 422


def test_detect_anomalies(api):
    client, settings, _ = api
    raw_ops = pd.read_csv(settings.data_dir / "raw" / "warehouse_operations.csv")
    normal = raw_ops[raw_ops["is_anomaly"] == 0].iloc[0]
    normal_payload = {
        "operation_id": str(normal["operation_id"]),
        "sku_id": str(normal["sku_id"]),
        "operation_type": str(normal["operation_type"]),
        "quantity": float(normal["quantity"]),
        "timestamp": pd.Timestamp(normal["timestamp"]).isoformat(),
        "duration_min": float(normal["duration_min"]),
        "unit_cost": float(normal["unit_cost"]),
        "warehouse_zone": str(normal["warehouse_zone"]),
    }
    unit_cost = float(normal["unit_cost"])
    bad_payload = {
        "operation_id": "BAD-1",
        "sku_id": str(normal["sku_id"]),
        "operation_type": "shipment",
        "quantity": 5000.0,
        "timestamp": "2025-03-01T02:15:00",
        "duration_min": 600.0,
        "unit_cost": unit_cost,
        "total_value": 5000.0 * unit_cost,
    }
    response = client.post("/api/v1/detect/anomalies", json={"operations": [normal_payload, bad_payload]})
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2
    assert body["model_version"] == "test-v1"
    assert body["anomalies_count"] == sum(1 for item in body["results"] if item["is_anomaly"])
    first, second = body["results"]
    assert first["operation_id"] == normal_payload["operation_id"]
    assert second["operation_id"] == "BAD-1"
    assert second["is_anomaly"] is True
    assert second["anomaly_score"] > first["anomaly_score"]
    assert "off_hours" in second["signals"]
    assert "unusual_quantity" in second["signals"]
    assert first["is_anomaly"] is False

    empty = client.post("/api/v1/detect/anomalies", json={"operations": []})
    assert empty.status_code == 422
    assert empty.json()["error"]["code"] == 422

    invalid = client.post(
        "/api/v1/detect/anomalies",
        json={"operations": [{"operation_type": "teleport", "quantity": 1, "timestamp": "2025-01-01T10:00:00"}]},
    )
    assert invalid.status_code == 422


def test_prediction_logs_written(api):
    client, _, db_path = api
    sku_id = _sku_id(client)
    assert client.post("/api/v1/predict/demand", json={"sku_id": sku_id, "horizon_days": 2}).status_code == 200
    assert client.post("/api/v1/predict/stockout", json={"sku_id": sku_id}).status_code == 200

    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT endpoint, sku_id, model_name, model_version, request_json FROM prediction_logs ORDER BY id")
        ).fetchall()
    engine.dispose()

    assert [row[0] for row in rows] == ["predict_demand", "predict_stockout"]
    assert all(row[1] == sku_id for row in rows)
    assert all(row[3] == "test-v1" for row in rows)
    assert all(row[2] for row in rows)
    assert "horizon_days" in rows[0][4]


def test_api_without_models_returns_503(trained_project, tmp_path):
    settings = replace(
        trained_project,
        artifacts_dir=tmp_path / "no_models",
        reports_dir=tmp_path / "no_reports",
        database_url=f"sqlite:///{(tmp_path / 'empty.db').as_posix()}",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["status"] == "degraded"
        assert health["database"] == "ok"
        assert health["models"] == {name: None for name in MODEL_NAMES}
        assert health["detail"]

        response = client.post("/api/v1/predict/demand", json={"sku_id": "SKU-001", "horizon_days": 3})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == 503

        metrics = client.get("/api/v1/models/metrics")
        assert metrics.status_code == 503
        assert metrics.json()["error"]["code"] == 503
