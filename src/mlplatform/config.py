"""Конфигурация проекта: пути, параметры данных и обучения."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def project_root() -> Path:
    """Корень репозитория (или каталог из переменной MLP_ROOT)."""
    env = os.environ.get("MLP_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).resolve() if value else default


@dataclass(frozen=True)
class Settings:
    root_dir: Path
    data_dir: Path
    artifacts_dir: Path
    reports_dir: Path
    database_url: str
    log_level: str = "INFO"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def manifest_path(self) -> Path:
        return self.models_dir / "manifest.json"

    @property
    def metrics_path(self) -> Path:
        return self.reports_dir / "metrics.json"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"


def make_settings(root: str | Path, database_url: str | None = None) -> Settings:
    root_path = Path(root).resolve()
    return Settings(
        root_dir=root_path,
        data_dir=root_path / "data",
        artifacts_dir=root_path / "artifacts",
        reports_dir=root_path / "reports",
        database_url=database_url or f"sqlite:///{(root_path / 'data' / 'mlplatform.db').as_posix()}",
    )


def get_settings() -> Settings:
    root = project_root()
    data_dir = _env_path("MLP_DATA_DIR", root / "data")
    artifacts_dir = _env_path("MLP_ARTIFACTS_DIR", root / "artifacts")
    reports_dir = _env_path("MLP_REPORTS_DIR", root / "reports")
    database_url = os.environ.get("MLP_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not database_url:
        database_url = f"sqlite:///{(data_dir / 'mlplatform.db').as_posix()}"
    return Settings(
        root_dir=root,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        reports_dir=reports_dir,
        database_url=database_url,
        log_level=os.environ.get("MLP_LOG_LEVEL", "INFO"),
    )


@dataclass(frozen=True)
class DataConfig:
    """Параметры синтетического датасета."""

    n_skus: int = 40
    days: int = 540
    start_date: str = "2025-01-01"
    seed: int = 42
    n_operations: int = 6000
    anomaly_rate: float = 0.025
    max_promo_events: int = 4


@dataclass(frozen=True)
class TrainConfig:
    """Параметры обучения и разбиения данных."""

    seed: int = 42
    demand_val_frac: float = 0.15
    demand_test_frac: float = 0.20
    stockout_val_frac: float = 0.15
    stockout_test_frac: float = 0.20
    anomaly_train_frac: float = 0.70
    anomaly_contamination: float = 0.025
    rf_estimators: int = 200
    xgb_estimators: int = 400
    if_estimators: int = 300
