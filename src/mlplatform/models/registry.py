"""Реестр моделей: версионирование, сохранение и загрузка артефактов."""

from __future__ import annotations

import importlib
import json
import platform
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

TRACKED_DISTRIBUTIONS = (
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scikit-learn", "sklearn"),
    ("xgboost", "xgboost"),
    ("joblib", "joblib"),
)

_TRACKED_DISTRIBUTIONS = TRACKED_DISTRIBUTIONS


def utc_now() -> datetime:
    return datetime.now(UTC)


def collect_library_versions() -> dict[str, str]:
    """Версии Python и библиотек, которыми обучена модель."""
    versions = {"python": platform.python_version()}
    for dist_name, module_name in _TRACKED_DISTRIBUTIONS:
        try:
            module = importlib.import_module(module_name)
        except Exception:  # noqa: BLE001
            versions[dist_name] = "not installed"
        else:
            versions[dist_name] = str(getattr(module, "__version__", "unknown"))
    return versions


def _write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


@dataclass(frozen=True)
class SavedModel:
    name: str
    version: str
    path: Path
    metadata: dict


class ModelRegistry:
    """Хранилище моделей: artifacts/models/<name>/<version>/{model.joblib, metadata.json}."""

    def __init__(self, models_dir: str | Path):
        self.models_dir = Path(models_dir)
        self.manifest_path = self.models_dir / "manifest.json"

    def manifest(self) -> dict:
        if not self.manifest_path.exists():
            return {"schema_version": 1, "updated_at": None, "models": {}}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def current_version(self, name: str) -> str:
        models = self.manifest().get("models", {})
        if name not in models:
            raise FileNotFoundError(f"Модель '{name}' отсутствует в манифесте {self.manifest_path}")
        return str(models[name]["version"])

    def list_versions(self, name: str) -> list[str]:
        model_dir = self.models_dir / name
        if not model_dir.exists():
            return []
        return sorted(p.name for p in model_dir.iterdir() if p.is_dir() and (p / "metadata.json").exists())

    def save(self, name: str, model: Any, metadata: dict, version: str | None = None) -> SavedModel:
        if not _NAME_RE.match(name):
            raise ValueError(f"Некорректное имя модели: {name!r}")
        if version is not None and not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", version):
            raise ValueError(f"Некорректная версия модели: {version!r}")

        base_version = version or utc_now().strftime("%Y%m%d-%H%M%S")
        resolved = base_version
        model_dir = self.models_dir / name / resolved
        suffix = 1
        while model_dir.exists() and version is None:
            suffix += 1
            resolved = f"{base_version}-{suffix}"
            model_dir = self.models_dir / name / resolved
        model_dir.mkdir(parents=True, exist_ok=True)

        saved_at = utc_now().isoformat()
        library_versions = metadata.get("library_versions") or collect_library_versions()
        full_metadata = {
            **metadata,
            "name": name,
            "version": resolved,
            "saved_at": saved_at,
            "library_versions": library_versions,
        }

        joblib.dump(model, model_dir / "model.joblib")
        _write_json(model_dir / "metadata.json", full_metadata)

        manifest = self.manifest()
        models = manifest.setdefault("models", {})
        models[name] = {
            "version": resolved,
            "saved_at": saved_at,
            "path": f"{name}/{resolved}",
            "metrics": metadata.get("metrics", {}),
        }
        manifest["schema_version"] = 1
        manifest["updated_at"] = saved_at
        _write_json(self.manifest_path, manifest)
        return SavedModel(name=name, version=resolved, path=model_dir, metadata=full_metadata)

    def metadata(self, name: str, version: str | None = None) -> dict:
        resolved = version or self.current_version(name)
        metadata_path = self.models_dir / name / resolved / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Метаданные модели '{name}' версии '{resolved}' не найдены в {metadata_path}")
        return json.loads(metadata_path.read_text(encoding="utf-8"))

    def load(self, name: str, version: str | None = None) -> tuple[Any, dict]:
        resolved = version or self.current_version(name)
        model_dir = self.models_dir / name / resolved
        model_path = model_dir / "model.joblib"
        metadata = self.metadata(name, resolved)
        if not model_path.exists():
            raise FileNotFoundError(f"Артефакт модели '{name}' версии '{resolved}' не найден в {model_dir}")
        return joblib.load(model_path), metadata
