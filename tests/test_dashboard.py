"""Smoke-тест Streamlit-дашборда через streamlit.testing.v1.AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit", reason="Streamlit не установлен — smoke-тест дашборда пропущен", exc_type=ImportError)
from streamlit.testing.v1 import AppTest  # noqa: E402

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "mlplatform" / "dashboard" / "app.py"


def test_dashboard_renders_without_exceptions(trained_project, monkeypatch):
    monkeypatch.setenv("MLP_DATA_DIR", str(trained_project.data_dir))
    monkeypatch.setenv("MLP_ARTIFACTS_DIR", str(trained_project.artifacts_dir))
    monkeypatch.setenv("MLP_REPORTS_DIR", str(trained_project.reports_dir))

    at = AppTest.from_file(str(APP_PATH), default_timeout=120).run()

    assert len(at.exception) == 0, [e.value for e in at.exception]
    assert at.title[0].value == "ML Intelligence Platform"
    assert [tab.label for tab in at.tabs] == [
        "Обзор",
        "Прогноз спроса",
        "Риск дефицита",
        "Аномалии",
        "Метрики моделей",
    ]
