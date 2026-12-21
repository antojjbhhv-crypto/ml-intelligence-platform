"""Общие фикстуры: компактный датасет и обученные модели во временном каталоге."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mlplatform.config import DataConfig, Settings, TrainConfig, make_settings  # noqa: E402
from mlplatform.data.generator import generate_dataset  # noqa: E402
from mlplatform.training.pipeline import run_training  # noqa: E402

TEST_VERSION = "test-v1"
TEST_DATA_CFG = DataConfig(n_skus=10, days=220, seed=7, n_operations=1500, anomaly_rate=0.03)
TEST_TRAIN_CFG = TrainConfig(
    seed=7,
    rf_estimators=40,
    xgb_estimators=80,
    if_estimators=60,
    anomaly_contamination=0.03,
)


@pytest.fixture(scope="session")
def trained_project(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("mlp_project")
    settings = make_settings(root)
    generate_dataset(TEST_DATA_CFG, settings.raw_dir)
    run_training(settings, TEST_TRAIN_CFG, version=TEST_VERSION)
    return settings
