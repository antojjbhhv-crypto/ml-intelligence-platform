"""Генерация синтетического датасета складских данных."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mlplatform.config import DataConfig, get_settings  # noqa: E402
from mlplatform.data.generator import generate_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Генерация синтетического датасета складских данных")
    parser.add_argument("--force", action="store_true", help="перегенерировать, даже если файлы уже существуют")
    parser.add_argument("--skus", type=int, default=None, help="количество SKU")
    parser.add_argument("--days", type=int, default=None, help="глубина истории в днях")
    parser.add_argument("--operations", type=int, default=None, help="число складских операций")
    parser.add_argument("--seed", type=int, default=None, help="seed генератора")
    parser.add_argument("--anomaly-rate", type=float, default=None, help="доля внедрённых аномалий")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    defaults = DataConfig()
    cfg = DataConfig(
        n_skus=args.skus or defaults.n_skus,
        days=args.days or defaults.days,
        start_date=defaults.start_date,
        seed=args.seed if args.seed is not None else defaults.seed,
        n_operations=args.operations or defaults.n_operations,
        anomaly_rate=args.anomaly_rate if args.anomaly_rate is not None else defaults.anomaly_rate,
        max_promo_events=defaults.max_promo_events,
    )
    settings = get_settings()
    out_dir = settings.raw_dir
    if (out_dir / "demand_history.csv").exists() and not args.force:
        print(f"Датасет уже существует: {out_dir}. Используйте --force для перегенерации.")
        return
    stats = generate_dataset(cfg, out_dir, overwrite=True)
    print(f"Датасет сохранён в {out_dir}")
    print(f"  SKU: {stats['skus']}, дней: {stats['days']}, строк истории: {stats['demand_history_rows']}")
    print(f"  операций: {stats['operations_rows']}, аномалий: {stats['anomalies']} ({stats['anomaly_rate']:.2%})")
    print(f"  доля дефицитов в размеченных днях: {stats['stockout_rate_labeled']:.2%}")


if __name__ == "__main__":
    main()
