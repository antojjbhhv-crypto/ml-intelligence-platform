"""Перестроить статические графики по уже сохранённым отчётам."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mlplatform.config import get_settings  # noqa: E402
from mlplatform.reports import build_figures  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Построение графиков в reports/figures")
    parser.add_argument("--reports-dir", default=None, help="каталог отчётов (по умолчанию из настроек)")
    args = parser.parse_args()
    reports_dir = Path(args.reports_dir) if args.reports_dir else get_settings().reports_dir
    created = build_figures(reports_dir)
    if not created:
        print(f"Нет данных для графиков в {reports_dir}. Сначала запустите обучение.")
        return
    for path in created:
        print(f"Создан график: {path}")


if __name__ == "__main__":
    main()
