"""Метрики качества и подбор порога классификации."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)


def regression_metrics(y_true: np.ndarray | list, y_pred: np.ndarray | list) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > 1e-9
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0) if mask.any() else float("nan")
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan")
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(r2, 4),
        "mape": round(mape, 2) if np.isfinite(mape) else None,
        "n": int(len(y_true)),
    }


def binary_metrics(y_true: np.ndarray | list, y_pred: np.ndarray | list, y_score: np.ndarray | list | None = None) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    roc_auc: float | None = None
    if y_score is not None and len(np.unique(y_true)) == 2:
        roc_auc = round(float(roc_auc_score(y_true, np.asarray(y_score, dtype=float))), 4)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": roc_auc,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "predicted_positives": int(y_pred.sum()),
    }


def tune_threshold(y_true: np.ndarray | list, y_score: np.ndarray | list) -> tuple[float, float]:
    """Подобрать порог вероятности, максимизирующий F1. Возвращает (порог, F1)."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return 0.5, 0.0
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.round(np.arange(0.05, 0.96, 0.05), 2):
        f1 = float(f1_score(y_true, (y_score >= threshold).astype(int), zero_division=0))
        if f1 > best_f1:
            best_threshold, best_f1 = float(threshold), f1
    return best_threshold, round(best_f1, 4)
