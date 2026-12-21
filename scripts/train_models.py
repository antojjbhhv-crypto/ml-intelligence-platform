"""Обучение всех ML-модулей, сохранение артефактов, отчётов и (опционально) логирование в MLflow."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mlplatform.config import TrainConfig, get_settings  # noqa: E402
from mlplatform.training.pipeline import run_training  # noqa: E402
from mlplatform.training.tracking import log_training_to_mlflow  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение Demand Forecasting, Stockout Prediction и Anomaly Detection")
    parser.add_argument("--version", default=None, help="версия моделей (по умолчанию UTC-время)")
    parser.add_argument("--seed", type=int, default=None, help="seed обучения")
    parser.add_argument("--rf-estimators", type=int, default=None, help="число деревьев Random Forest")
    parser.add_argument("--xgb-estimators", type=int, default=None, help="число деревьев XGBoost")
    parser.add_argument("--if-estimators", type=int, default=None, help="число деревьев Isolation Forest")
    parser.add_argument("--anomaly-contamination", type=float, default=None, help="ожидаемая доля аномалий")
    parser.add_argument("--mlflow", action="store_true", help="логировать эксперименты в MLflow")
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow tracking URI (по умолчанию SQLite-хранилище <repo>/mlflow.db)",
    )
    parser.add_argument("--experiment", default="ml-intelligence-platform", help="имя эксперимента MLflow")
    return parser.parse_args()


def _train_config(args: argparse.Namespace) -> TrainConfig:
    overrides: dict = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.rf_estimators is not None:
        overrides["rf_estimators"] = args.rf_estimators
    if args.xgb_estimators is not None:
        overrides["xgb_estimators"] = args.xgb_estimators
    if args.if_estimators is not None:
        overrides["if_estimators"] = args.if_estimators
    if args.anomaly_contamination is not None:
        overrides["anomaly_contamination"] = args.anomaly_contamination
    return replace(TrainConfig(), **overrides) if overrides else TrainConfig()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    started = time.perf_counter()
    metrics = run_training(settings, _train_config(args), version=args.version)
    elapsed = time.perf_counter() - started

    models = metrics["models"]
    demand = models["demand_forecasting"]
    stockout = models["stockout_prediction"]
    anomaly = models["anomaly_detection"]

    print(f"Обучение завершено за {elapsed:.1f} с. Версия моделей: {metrics['version']}")
    print(
        "  Demand Forecasting: "
        f"{demand['best_model']} | test RMSE={demand['test']['rmse']} (baseline {demand['baseline_test']['rmse']}), "
        f"MAE={demand['test']['mae']}, R2={demand['test']['r2']}"
    )
    print(
        "  Stockout Prediction: "
        f"{stockout['best_model']} | test ROC-AUC={stockout['test']['roc_auc']}, F1={stockout['test']['f1']}, "
        f"precision={stockout['test']['precision']}, recall={stockout['test']['recall']}, порог={stockout['threshold']}"
    )
    print(
        "  Anomaly Detection: "
        f"isolation_forest | test ROC-AUC={anomaly['test']['roc_auc']}, F1={anomaly['test']['f1']}, "
        f"precision={anomaly['test']['precision']}, recall={anomaly['test']['recall']}"
    )
    print(f"  Артефакты: {settings.models_dir}")
    print(f"  Метрики:   {settings.metrics_path}")
    print(f"  Графики:   {settings.figures_dir}")

    if args.mlflow:
        tracking_uri = args.tracking_uri or f"sqlite:///{(settings.root_dir / 'mlflow.db').as_posix()}"
        artifact_root = (settings.root_dir / "mlartifacts").as_uri()
        status = log_training_to_mlflow(
            metrics,
            tracking_uri=tracking_uri,
            experiment_name=args.experiment,
            artifact_root=artifact_root,
        )
        status_path = settings.reports_dir / "mlflow_status.json"
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        if status.get("enabled"):
            print(f"  MLflow: run'ов {len(status['runs'])}; tracking URI: {status['tracking_uri']}")
        else:
            print(f"  MLflow пропущен: {status.get('reason')}")


if __name__ == "__main__":
    main()
