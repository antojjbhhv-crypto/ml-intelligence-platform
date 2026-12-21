"""Опциональное логирование экспериментов в MLflow."""

from __future__ import annotations

from typing import Any


def _flatten_value(value: Any) -> Any:
    if isinstance(value, (int, float, str, bool)) or value is None:
        return str(value)
    return str(value)


def log_training_to_mlflow(
    metrics: dict,
    tracking_uri: str | None = None,
    experiment_name: str = "ml-intelligence-platform",
    artifact_root: str | None = None,
) -> dict:
    """Залогировать по одному run на ML-модуль. Не роняет обучение при ошибке."""
    try:
        import mlflow
    except ImportError:
        return {"enabled": False, "reason": "mlflow не установлен (pip install -r requirements-mlops.txt)"}

    try:
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        client = mlflow.tracking.MlflowClient()
        if artifact_root and client.get_experiment_by_name(experiment_name) is None:
            client.create_experiment(experiment_name, artifact_location=str(artifact_root))
        mlflow.set_experiment(experiment_name)
        dataset = metrics.get("dataset", {})
        runs: list[dict] = []
        for module_name, payload in metrics.get("models", {}).items():
            best_model = str(payload.get("best_model", "model"))
            run_name = f"{module_name}-{best_model}-{metrics.get('version', 'unknown')}"
            with mlflow.start_run(run_name=run_name) as run:
                mlflow.set_tags(
                    {
                        "module": module_name,
                        "model_version": str(metrics.get("version", "")),
                        "best_model": best_model,
                    }
                )
                params = payload.get("best_params") or payload.get("params") or {}
                flat_params = {f"param_{key}": _flatten_value(value) for key, value in params.items()}
                for key in ("skus", "days", "seed", "operations_rows", "anomaly_rate"):
                    if key in dataset:
                        flat_params[f"data_{key}"] = str(dataset[key])
                if "threshold" in payload:
                    flat_params["threshold"] = str(payload["threshold"])
                mlflow.log_params(flat_params)

                test_metrics = payload.get("test", {})
                numeric_metrics = {
                    f"test_{key}": float(value)
                    for key, value in test_metrics.items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                }
                for prefix, block in (("baseline", payload.get("baseline_test", {})), ("val", payload.get("validation", {}))):
                    for key, value in block.items():
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            numeric_metrics[f"{prefix}_{key}"] = float(value)
                if numeric_metrics:
                    mlflow.log_metrics(numeric_metrics)
                mlflow.log_dict(payload, f"{module_name}_metrics.json")
                runs.append({"module": module_name, "run_id": run.info.run_id, "run_name": run_name})
        return {"enabled": True, "experiment": experiment_name, "tracking_uri": mlflow.get_tracking_uri(), "runs": runs}
    except Exception as exc:  # noqa: BLE001 — логирование не должно ломать обучение
        return {"enabled": False, "reason": f"MLflow logging failed: {exc}"}
