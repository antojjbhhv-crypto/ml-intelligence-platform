"""Тесты реестра моделей."""

from __future__ import annotations

import json

import numpy as np
import pytest
import sklearn
from sklearn.linear_model import LinearRegression

from mlplatform.models.registry import ModelRegistry


def _dummy_model() -> LinearRegression:
    model = LinearRegression()
    model.fit(np.array([[0.0], [1.0], [2.0]]), np.array([0.0, 1.0, 2.0]))
    return model


def test_save_load_and_manifest(tmp_path):
    registry = ModelRegistry(tmp_path / "models")
    model = _dummy_model()
    saved = registry.save("demo_model", model, {"metrics": {"mae": 0.1}, "params": {"a": 1}}, version="v1")

    assert saved.version == "v1"
    assert (saved.path / "model.joblib").exists()
    assert (saved.path / "metadata.json").exists()
    assert registry.current_version("demo_model") == "v1"

    loaded, metadata = registry.load("demo_model")
    assert metadata["version"] == "v1"
    assert metadata["metrics"]["mae"] == 0.1
    assert loaded.predict(np.array([[3.0]]))[0] == pytest.approx(3.0)

    registry.save("demo_model", model, {"metrics": {"mae": 0.05}}, version="v2")
    assert registry.current_version("demo_model") == "v2"
    assert registry.list_versions("demo_model") == ["v1", "v2"]

    _, old_metadata = registry.load("demo_model", version="v1")
    assert old_metadata["metrics"]["mae"] == 0.1
    _, new_metadata = registry.load("demo_model")
    assert new_metadata["metrics"]["mae"] == 0.05

    manifest = json.loads((tmp_path / "models" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["models"]["demo_model"]["version"] == "v2"
    assert manifest["models"]["demo_model"]["metrics"]["mae"] == 0.05


def test_save_adds_library_versions_to_metadata(tmp_path):
    registry = ModelRegistry(tmp_path / "models")
    saved = registry.save("demo_model", _dummy_model(), {"metrics": {"mae": 0.1}}, version="v1")

    versions = saved.metadata["library_versions"]
    expected_keys = {"python", "numpy", "pandas", "scikit-learn", "xgboost", "joblib"}
    assert expected_keys <= set(versions)
    assert versions["scikit-learn"] == sklearn.__version__
    assert registry.metadata("demo_model")["library_versions"] == versions

    raw = json.loads((saved.path / "metadata.json").read_text(encoding="utf-8"))
    assert raw["library_versions"]["scikit-learn"] == sklearn.__version__
    assert raw["library_versions"]["python"]

    with pytest.raises(FileNotFoundError):
        registry.metadata("missing_model")


def test_auto_version_is_unique(tmp_path):
    registry = ModelRegistry(tmp_path / "models")
    first = registry.save("demo_model", _dummy_model(), {})
    second = registry.save("demo_model", _dummy_model(), {})
    assert first.version != second.version
    assert registry.current_version("demo_model") == second.version
    assert len(registry.list_versions("demo_model")) == 2


def test_invalid_names_and_missing_models(tmp_path):
    registry = ModelRegistry(tmp_path / "models")
    with pytest.raises(ValueError):
        registry.save("Bad-Name", _dummy_model(), {})
    with pytest.raises(ValueError):
        registry.save("demo_model", _dummy_model(), {}, version="../evil")
    with pytest.raises(FileNotFoundError):
        registry.load("missing_model")
    with pytest.raises(FileNotFoundError):
        registry.load("demo_model")
    assert registry.manifest()["models"] == {}
