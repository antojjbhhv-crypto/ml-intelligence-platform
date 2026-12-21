"""Совместимость моделей с окружением: версии библиотек и понятная ошибка при расхождении."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace

import pytest
import sklearn
from fastapi.testclient import TestClient

from mlplatform.api.main import create_app
from mlplatform.models.registry import TRACKED_DISTRIBUTIONS, collect_library_versions
from mlplatform.serving.predictor import (
    ModelsNotAvailableError,
    check_library_compatibility,
    check_sklearn_compatibility,
)


def test_matching_tracked_versions_pass():
    versions = collect_library_versions()
    check_library_compatibility("demo", {"library_versions": versions})
    check_sklearn_compatibility("demo", {"library_versions": versions})


def test_legacy_metadata_without_versions_is_allowed():
    check_library_compatibility("demo", {})
    check_library_compatibility("demo", {"library_versions": {}})
    check_sklearn_compatibility("demo", {})


@pytest.mark.parametrize(("dist_name", "module_name"), TRACKED_DISTRIBUTIONS)
def test_different_tracked_dependency_branch_raises_clear_error(dist_name, module_name):
    module = __import__(module_name)
    installed = module.__version__
    incompatible = "9.9.9"
    with pytest.raises(ModelsNotAvailableError) as exc_info:
        check_library_compatibility(
            "stockout_prediction",
            {"library_versions": {dist_name: incompatible}},
        )
    message = str(exc_info.value)
    assert "stockout_prediction" in message
    assert dist_name in message
    assert incompatible in message
    assert installed in message
    assert "requirements.txt" in message


def test_different_sklearn_minor_version_raises_clear_error():
    incompatible = "1.8.0" if sklearn.__version__.split(".")[:2] != ["1", "8"] else "1.9.0"
    with pytest.raises(ModelsNotAvailableError) as exc_info:
        check_sklearn_compatibility("stockout_prediction", {"library_versions": {"scikit-learn": incompatible}})
    message = str(exc_info.value)
    assert "stockout_prediction" in message
    assert incompatible in message
    assert sklearn.__version__ in message
    assert "requirements.txt" in message


def test_api_reports_incompatible_xgboost_as_degraded(trained_project, tmp_path):
    artifacts_copy = tmp_path / "artifacts"
    shutil.copytree(trained_project.artifacts_dir, artifacts_copy)
    manifest = json.loads((artifacts_copy / "models" / "manifest.json").read_text(encoding="utf-8"))
    version = manifest["models"]["demand_forecasting"]["version"]
    metadata_path = artifacts_copy / "models" / "demand_forecasting" / version / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["library_versions"]["xgboost"] = "9.9.9"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    settings = replace(
        trained_project,
        artifacts_dir=artifacts_copy,
        database_url=f"sqlite:///{(tmp_path / 'compat-xgb.db').as_posix()}",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["status"] == "degraded"
        assert health["models"]["demand_forecasting"] is None
        assert "xgboost" in health["detail"]
        assert "9.9.9" in health["detail"]

        response = client.post("/api/v1/predict/demand", json={"sku_id": "SKU-001", "horizon_days": 1})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == 503


def test_api_reports_incompatible_model_as_degraded(trained_project, tmp_path):
    artifacts_copy = tmp_path / "artifacts"
    shutil.copytree(trained_project.artifacts_dir, artifacts_copy)
    manifest = json.loads((artifacts_copy / "models" / "manifest.json").read_text(encoding="utf-8"))
    version = manifest["models"]["stockout_prediction"]["version"]
    metadata_path = artifacts_copy / "models" / "stockout_prediction" / version / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["library_versions"]["scikit-learn"] = "1.8.0"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    settings = replace(
        trained_project,
        artifacts_dir=artifacts_copy,
        database_url=f"sqlite:///{(tmp_path / 'compat.db').as_posix()}",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["status"] == "degraded"
        assert health["models"]["stockout_prediction"] is None
        assert "scikit-learn" in health["detail"]
        assert "1.8.0" in health["detail"]

        response = client.post("/api/v1/predict/stockout", json={"sku_id": "SKU-001"})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == 503
