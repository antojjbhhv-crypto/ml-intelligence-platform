# Чек-лист проверяющего — ML Intelligence Platform

Сборка: модели версии `20261221-101524`, ветка `main`, 8 коммитов. Время: ~5–7 минут (без Docker).

Шаги 2–9 выполняются в корне распакованного архива, где лежат эти элементы; шаг 1 — до распаковки, в папке с исходным ZIP:

```
CHECKLIST.md                      этот файл
ml-intelligence-platform.bundle   полная история git (ветка main)
ml-intelligence-platform/         код, тесты, docs, data/raw, artifacts/models, reports
```

Нужны Python 3.12 и git. Docker — только для шага 8.

## 1. Архив цел (до распаковки)

Выполните в папке, где лежит исходный `ml-intelligence-platform.zip`:

```bash
python -c "import zipfile; z=zipfile.ZipFile('ml-intelligence-platform.zip'); print(len(z.namelist()), z.testzip())"
```

Ожидаемо: `75 None` (75 записей, ошибок нет). SHA-256 архива — в сопроводительном сообщении.

Затем распакуйте архив и перейдите в корень распакованной папки — для шагов 2–9.

## 2. История коммитов из bundle

```bash
git clone ml-intelligence-platform.bundle repo-from-bundle
git -C repo-from-bundle log --oneline
git -C repo-from-bundle status --short
```

Ожидаемо: ветка `main`, **8 коммитов**, верхний — `Require replacing placeholder DB password before Docker start`; вывод `status` пустой. В логе также должны быть коммиты `340d5a6`, `41901bf`, `6af2188`, `1d7cdce`, `fa50c90`, `ca270f7`, `af6aa63`.

## 3. Окружение и зависимости

```bash
cd ml-intelligence-platform
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e . --no-deps
python -c "import sys, sklearn, streamlit, xgboost, pandas, numpy, joblib; print(sys.version.split()[0], sklearn.__version__, streamlit.__version__, xgboost.__version__, pandas.__version__, numpy.__version__, joblib.__version__)"
```

Ожидаемо: `3.12.x 1.10.0 1.68.0 3.4.1 3.1.2 2.5.5 1.6.0`. Важно: scikit-learn должен быть **1.10.x** — модели сохранены этой веткой.

## 4. Тесты и линтер

```bash
pytest
ruff check src scripts tests
```

Ожидаемо: `28 passed` (предупреждение Starlette про httpx безвредно) и `All checks passed!`.
Если Streamlit не установлен, `tests/test_dashboard.py` пропускается: `27 passed, 1 skipped` — это штатно.
Если установлен scikit-learn 1.8.x, тесты закономерно упадут: в среде неверные зависимости, а не дефект кода.

## 5. Версии библиотек в метаданных моделей

```bash
python -c "import json; from pathlib import Path; m=json.loads(Path('artifacts/models/manifest.json').read_text(encoding='utf-8')); [print(n, i['version'], json.loads((Path('artifacts/models')/i['path']/'metadata.json').read_text(encoding='utf-8'))['library_versions']) for n, i in m['models'].items()]"
```

Ожидаемо: у всех трёх моделей версия `20261221-101524`, в `library_versions` — `python 3.12.10`, `numpy 2.5.5`, `pandas 3.1.2`, `scikit-learn 1.10.0`, `xgboost 3.4.1`, `joblib 1.6.0`.

Понятная ошибка при несовместимой ветке любой чувствительной к сериализации зависимости (numpy, pandas, scikit-learn, xgboost, joblib) проверяется тестами:

```bash
pytest tests/test_compatibility.py
```

Ожидаемо: `10 passed`. При чужой ветке любой из этих библиотек `ModelService` не загружает модели и сообщает причину, API отвечает `degraded`/503 с пояснением в `/health.detail`.

## 6. Загрузка моделей и инференс

```bash
python -c "from mlplatform.config import get_settings; from mlplatform.serving.predictor import ModelService; s=ModelService(get_settings()); print([p['predicted_demand'] for p in s.predict_demand('SKU-001', 3)]); r=s.predict_stockout('SKU-001'); print(r['probability'], r['risk_level']); print(s.detect_anomalies([{'sku_id':'SKU-001','operation_type':'shipment','quantity':5000,'timestamp':'2026-06-01T02:15:00','duration_min':500,'unit_cost':100}])[0]['is_anomaly'])"
```

Ожидаемо три строки: `[57.8, 68.39, 65.55]`, `0.0002 low`, `True`.

## 7. REST API

```bash
uvicorn mlplatform.api.main:app --port 8000
```

Во втором терминале:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/api/v1/predict/demand -H "Content-Type: application/json" -d '{"sku_id":"SKU-001","horizon_days":3}'
```

Ожидаемо: `/health` → `"status":"ok"`, `"database":"ok"`, у всех трёх моделей `"20261221-101524"`; прогноз — `57.8`, `68.39`, `65.55`. В PowerShell используйте `Invoke-RestMethod` или Swagger UI: `http://127.0.0.1:8000/docs`.

## 8. Опционально

- **Дашборд:** `streamlit run src/mlplatform/dashboard/app.py` → `http://localhost:8501`, 5 вкладок.
- **Docker:** `cp .env.example .env` (PowerShell: `Copy-Item .env.example .env`), задайте непустой `POSTGRES_PASSWORD` в `.env`, затем `docker compose up --build` (нужен запущенный Docker) → API `:8000`, дашборд `:8501`, PostgreSQL. В шаблоне `.env.example` поле `POSTGRES_PASSWORD` пустое, поэтому `docker compose --env-file .env.example config --quiet` завершается ошибкой; CI это проверяет.
- **Gitleaks** (если установлен): `cd ../repo-from-bundle && gitleaks git . --redact --verbose --exit-code 1` → `no leaks found`.
- **MLflow:** `pip install -r requirements-mlops.txt && python scripts/train_models.py --mlflow` → 3 run'а в `mlflow.db`, артефакты в `mlartifacts/`.

## 9. Ожидаемые метрики (`reports/metrics.json`)

| Модуль | Модель | Метрики на test |
| --- | --- | --- |
| Demand Forecasting | XGBoost | RMSE 8.9855, MAE 5.3191, R² 0.9073 (baseline RMSE 12.8753) |
| Stockout Prediction | Random Forest | ROC-AUC 0.9105, F1 0.528, precision 0.4444, recall 0.6502 (порог 0.65) |
| Anomaly Detection | Isolation Forest | ROC-AUC 0.9075, F1 0.5545, precision 0.5385, recall 0.5714 |

**Итог:** шаги 1–7 должны пройти без ошибок; расхождение версии scikit-learn — единственная ожидаемая причина сбоя в чужой среде.
