# ML Intelligence Platform

Самостоятельный учебно-практический ML-проект для складских операций: **прогноз дневного спроса**, **предсказание риска дефицита** и **обнаружение аномалий** в складских операциях. Проект демонстрирует полный цикл машинного обучения: генерацию данных и конструирование признаков, обучение и сравнение моделей на хронологических выборках, оценку качества, версионирование моделей, сервис инференса на FastAPI, дашборд Streamlit, тесты и CI.

> Проект полностью автономен. Датасет синтетический и создаётся генератором из этого же репозитория; реальные данные компаний и внешние системы не используются.

[English version](README.md) · [Техническое задание](docs/TZ.md) · [Архитектура](docs/architecture.md) · [Описание API](docs/api.md)

## Что внутри

| Модуль | Задача | Алгоритмы | Метрики на test (реальный запуск) |
| --- | --- | --- | --- |
| Demand Forecasting | прогноз дневного спроса SKU на 1–14 дней вперёд | Linear Regression, Random Forest, XGBoost | RMSE **8.99**, MAE **5.32**, R² **0.907** |
| Stockout Prediction | вероятность дефицита SKU в пределах срока поставки | Logistic Regression, Random Forest | ROC-AUC **0.9105**, F1 **0.528**, precision **0.444**, recall **0.650** |
| Anomaly Detection | обнаружение подозрительных складских операций | Isolation Forest (без учителя) | ROC-AUC **0.9075**, F1 **0.5545**, precision **0.5385**, recall **0.5714** |

Все числа получены запуском `python scripts/train_models.py` на датасете по умолчанию (seed 42) и сохранены в [`reports/metrics.json`](reports/metrics.json). В репозитории нет придуманных метрик: `reports/metrics.json` и таблицы этого README заполнены по результатам реального обучения. При фиксированном seed запуск воспроизводим.

## Архитектура

```
Генератор данных ──► data/raw/{skus, demand_history, warehouse_operations}.csv
       │
       ▼
Feature engineering ──► хронологические разбиения train / validation / test
       │
       ▼
Пайплайн обучения (Demand, Stockout, Anomaly) ──► реестр моделей: artifacts/models/<module>/<version>/
       │                                              artifacts/models/manifest.json
       ├──► reports/metrics.json, reports/*.csv, reports/figures/*.png
       └──► MLflow (опционально, --mlflow)
       │
       ▼
ModelService ──► FastAPI (/api/v1/...) ──► prediction_logs (SQLite / PostgreSQL)
       │
       └──► дашборд Streamlit
```

Подробнее: [docs/architecture.md](docs/architecture.md).

## Датасет

Датасет генерируется модулем `mlplatform.data.generator`, полностью синтетический и детерминированный (`seed=42`):

| Файл | Содержимое | Объём |
| --- | --- | --- |
| `data/raw/skus.csv` | справочник SKU: категория, себестоимость, срок поставки, точка заказа, размер заказа, зона склада | 40 SKU |
| `data/raw/demand_history.csv` | дневной спрос, остаток на конец дня, промо-флаг, факт дефицита, метка дефицита в окне срока поставки | 21 600 строк (40 × 540 дней, 2025-01-01 — 2026-06-24) |
| `data/raw/warehouse_operations.csv` | журнал складских операций с внедрёнными аномалиями | 6 000 строк, 150 аномалий (2,5 %) |

Как устроена генерация:

- **Спрос**: базовый уровень SKU × день недели × годовая сезонность × тренд × промо-множитель × шум.
- **Остатки**: заказ при остатке ≤ точки заказа; поставка приходит через `lead_time_days` с возможной задержкой 0–2 дня. Дефицит возникает, когда дневной спрос превышает остаток. Цель классификации — был ли дефицит в следующие `lead_time_days` дней; последние `lead_time_days` дней каждого SKU остаются без метки.
- **Аномалии** (метки используются **только для оценки**, не для обучения): `quantity_spike` (54), `off_hours` (35), `value_mismatch` (35), `duration_outlier` (26).

Подробнее: [docs/TZ.md](docs/TZ.md), раздел 1.4.

## Результаты реального запуска обучения

Конфигурация: `DataConfig(n_skus=40, days=540, seed=42, n_operations=6000, anomaly_rate=0.025)`, `TrainConfig(seed=42)`. Версия моделей в запуске: `20261221-101524`.

### Demand Forecasting

Разбиение по времени: train 13 320 строк (по 2025-12-27), validation 3 080 строк (по 2026-03-14), test 4 080 строк (2026-03-15 — 2026-06-24). Модель выбирается по RMSE на validation, затем дообучается на train + validation и оценивается на test.

| Семейство (лучший конфиг семейства) | Validation RMSE | Validation MAE | Validation R² |
| --- | --- | --- | --- |
| Linear Regression | 10.7011 | 6.8249 | 0.8595 |
| Random Forest (`max_depth=None, min_samples_leaf=3, n_estimators=200`) | 9.1656 | 5.2913 | 0.8970 |
| **XGBoost** (`max_depth=4, lr=0.05, n_estimators=400`) — выбрана | **8.9405** | **5.3140** | **0.9020** |

Результаты на test:

| Модель | RMSE | MAE | R² | MAPE |
| --- | --- | --- | --- | --- |
| **XGBoost (выбрана)** | **8.9855** | **5.3191** | **0.9073** | **15.55 %** |
| Baseline: спрос неделю назад (`demand_lag_7`) | 12.8753 | 7.2240 | 0.8096 | 20.43 % |

![Прогноз спроса на тестовой выборке](reports/figures/demand_forecast_test.png)

![Сравнение моделей прогноза спроса](reports/figures/demand_model_comparison.png)

### Stockout Prediction

Разбиение по времени: train 13 280 строк, validation 3 040 строк, test 3 874 строки (7,31 % положительных на test). Модель выбирается по ROC-AUC на validation; порог вероятности подбирается на validation по F1 (0.65) и затем применяется на test.

| Семейство (лучший конфиг) | Validation ROC-AUC | Validation F1 @ 0.5 | Validation precision | Validation recall |
| --- | --- | --- | --- | --- |
| Logistic Regression (`alpha=10.0`, `class_weight="balanced"`) | 0.9436 | 0.5005 | 0.3440 | 0.9179 |
| **Random Forest** (`max_depth=8, min_samples_leaf=3, n_estimators=200`) — выбрана | **0.9476** | **0.5940** | **0.4575** | **0.8464** |

Результаты выбранной Random Forest на test при пороге 0.65:

| ROC-AUC | Precision | Recall | F1 | Положительных | TP / FP / FN / TN |
| --- | --- | --- | --- | --- | --- |
| 0.9105 | 0.4444 | 0.6502 | 0.5280 | 283 из 3 874 | 184 / 230 / 99 / 3 361 |

![Сравнение моделей риска дефицита](reports/figures/stockout_model_comparison.png)

### Anomaly Detection

Разбиение по времени: первые 4 200 операций — обучение (метки не используются), последние 1 800 — оценка. `IsolationForest(n_estimators=300, contamination=0.025, random_state=42)`; production-модель переобучена на всех 6 000 операциях.

| ROC-AUC | Precision | Recall | F1 | Истинных аномалий в test | Помечено в test (TP / FP) |
| --- | --- | --- | --- | --- | --- |
| 0.9075 | 0.5385 | 0.5714 | 0.5545 | 49 из 1 800 (2,72 %) | 52 (28 / 24) |

Обнаружение по типам внедрённых аномалий (test):

| Тип аномалии | Всего | Обнаружено |
| --- | --- | --- |
| `quantity_spike` | 15 | 14 |
| `off_hours` | 12 | 5 |
| `duration_outlier` | 11 | 5 |
| `value_mismatch` | 11 | 4 |

![Обнаружение аномалий](reports/figures/anomaly_detection.png)

## Быстрый старт

### Docker Compose (одна команда)

Нужны Docker с плагином Compose и запущенный Docker Engine.

```bash
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
# ОБЯЗАТЕЛЬНО: задайте непустой POSTGRES_PASSWORD в .env перед запуском Compose
docker compose up --build
```

Пароль PostgreSQL не хранится в `docker-compose.yml`: `POSTGRES_USER`, `POSTGRES_PASSWORD` и `POSTGRES_DB` берутся из `.env` (шаблон — `.env.example`, сам `.env` в `.gitignore`). В шаблоне `POSTGRES_PASSWORD` намеренно оставлен пустым, поэтому `docker compose up` остановится с подсказкой, пока вы не зададите собственный пароль. CI проверяет, что Compose отклоняет неизменённый `.env.example`.

Сервисы:

| Сервис | URL / назначение |
| --- | --- |
| `postgres` | PostgreSQL 16, база `mlplatform` для журнала предсказаний |
| `trainer` | генерирует датасет (если его нет) и обучает все модели; запускается один раз и завершается |
| `api` | http://127.0.0.1:8000 (Swagger: http://127.0.0.1:8000/docs) |
| `dashboard` | http://127.0.0.1:8501 |

Сервисы `api` и `dashboard` стартуют после успешного завершения `trainer`. Результаты появляются на хосте в `data/`, `artifacts/`, `reports/`.

### Локальный запуск

Нужен Python 3.12.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

pip install -r requirements-dev.txt
pip install -e . --no-deps

python scripts/generate_data.py
python scripts/train_models.py

# API
uvicorn mlplatform.api.main:app --port 8000

# Дашборд (во втором терминале)
streamlit run src/mlplatform/dashboard/app.py
```

Локальные значения по умолчанию: SQLite `data/mlplatform.db`, модели в `artifacts/models`, отчёты в `reports/`.

### MLflow (опционально)

```bash
pip install -r requirements-mlops.txt
python scripts/train_models.py --mlflow           # 3 run'а в ./mlflow.db, артефакты в ./mlartifacts
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000
```

### Тесты и линтер

Используйте Python 3.12 и зависимости из `requirements-dev.txt`: обученные модели — это joblib-артефакты, поэтому нужна ветка scikit-learn 1.10.x (при расхождении major.minor с версией обучения `ModelService` сообщает понятную ошибку, а API работает в состоянии `degraded`). Smoke-тест дашборда автоматически пропускается, если Streamlit не установлен.

```bash
pytest          # API, признаки, генератор, реестр, пайплайн обучения, совместимость, дашборд
ruff check src scripts tests
```

### Проверочный архив

Проверочный архив `ml-intelligence-platform.zip` содержит папку проекта и лежащий рядом `ml-intelligence-platform.bundle`. Bundle хранит полную историю git (сам каталог `.git` в папку проекта не включается):

```bash
git clone ml-intelligence-platform.bundle ml-intelligence-platform-git
cd ml-intelligence-platform-git && git log --oneline
```

Пошаговый чек-лист проверяющего — [docs/CHECKLIST.md](docs/CHECKLIST.md) и `CHECKLIST.md` в корне архива.

## Примеры API

Полное описание с контрактами и кодами ошибок: [docs/api.md](docs/api.md). Интерактивная документация: `http://127.0.0.1:8000/docs`.

```bash
# Статус и версии загруженных моделей
curl http://127.0.0.1:8000/health

# Прогноз спроса на 3 дня
curl -X POST http://127.0.0.1:8000/api/v1/predict/demand \
  -H "Content-Type: application/json" \
  -d '{"sku_id": "SKU-001", "horizon_days": 3}'

# Риск дефицита, сценарий what-if
curl -X POST http://127.0.0.1:8000/api/v1/predict/stockout \
  -H "Content-Type: application/json" \
  -d '{"sku_id": "SKU-001", "stock_on_hand": 0, "avg_demand_7": 45, "lead_time_days": 7}'

# Скоринг аномалий
curl -X POST http://127.0.0.1:8000/api/v1/detect/anomalies \
  -H "Content-Type: application/json" \
  -d '{"operations": [{"operation_id": "OP-1", "sku_id": "SKU-001", "operation_type": "shipment", "quantity": 5000, "timestamp": "2026-06-01T02:15:00", "duration_min": 500, "unit_cost": 100}]}'

# Реальные метрики обучения
curl http://127.0.0.1:8000/api/v1/models/metrics
```

Эндпоинты:

| Метод | Путь | Назначение |
| --- | --- | --- |
| GET | `/health` | статус сервиса, доступность БД, версии моделей |
| POST | `/api/v1/predict/demand` | рекурсивный прогноз спроса, горизонт 1–14 дней |
| POST | `/api/v1/predict/stockout` | вероятность дефицита, порог и уровень риска; what-if переопределения |
| POST | `/api/v1/detect/anomalies` | пакетный скоринг аномалий (1–1000 операций) |
| GET | `/api/v1/models/metrics` | метрики обучения из `reports/metrics.json` |
| GET | `/api/v1/skus` | справочник SKU |
| GET | `/api/v1/skus/{sku_id}/history?days=60` | история спроса и остатков |

Каждое успешное предсказание записывается в таблицу `prediction_logs` (локально SQLite, в Docker Compose — PostgreSQL).

## Структура репозитория

```
ml-intelligence-platform/
├── .env.example                 # шаблон переменных окружения для Docker Compose
├── .github/workflows/ci.yml     # линтер, генерация, обучение, тесты, docker build, gitleaks
├── artifacts/                   # реестр моделей (генерируется, gitignore)
├── data/                        # датасеты и SQLite (генерируются, gitignore)
├── docs/
│   ├── TZ.md                    # техническое задание
│   ├── architecture.md          # архитектура
│   └── api.md                   # описание API
├── reports/                     # metrics.json, предсказания на тесте, figures/
├── scripts/
│   ├── generate_data.py
│   ├── train_models.py
│   └── build_reports.py
├── src/mlplatform/
│   ├── config.py
│   ├── data/                    # generator.py, features.py
│   ├── models/                  # demand.py, stockout.py, anomaly.py, evaluation.py, registry.py
│   ├── training/                # pipeline.py, tracking.py (MLflow)
│   ├── serving/                 # predictor.py, schemas.py
│   ├── api/                     # main.py, db.py
│   ├── reports.py               # графики matplotlib
│   └── dashboard/app.py         # дашборд Streamlit
├── tests/                       # pytest
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── requirements-mlops.txt
└── Makefile
```

## Инженерные решения

- **Без утечки целевой переменной**: только хронологические разбиения; все признаки спроса на день `t` строятся по дням до `t` (проверяется тестом).
- **Общий код признаков**: обучение и инференс вызывают одни и те же `build_demand_features`, `build_stockout_features`, `build_anomaly_features`.
- **Выбор на validation, отчёт на test**: кандидаты сравниваются на validation, лучшая модель дообучается на train + validation и один раз оценивается на test; для спроса рядом показан наивный baseline.
- **Реестр с метаданными**: версия модели хранит `model.joblib` и `metadata.json` (признаки, параметры, метрики, порог/статистики); `manifest.json` определяет текущую версию для API.
- **Загрузка с учётом окружения**: каждый `metadata.json` хранит `library_versions` (Python, numpy, pandas, scikit-learn, xgboost, joblib). Перед загрузкой `ModelService` сверяет major.minor обучения и установленных версий для numpy, pandas, scikit-learn, xgboost и joblib и при расхождении выдаёт понятную ошибку со списком всех несовпадений вместо сбоя внутри joblib.
- **Деградация без падения**: если моделей нет или они несовместимы, API стартует в состоянии `degraded`, `/health` сообщает причину, а эндпоинты предсказаний отвечают 503; недоступность БД не блокирует предсказания.
- **Честное происхождение данных**: все данные синтетические и создаются кодом репозитория; метки внедрённых аномалий используются только для оценки.

## Ограничения и развитие

- Данные синтетические; метрики характеризуют этот генератор, а не реальный склад.
- Прогноз спроса точечный, без интервалов неопределённости.
- Isolation Forest требует ожидаемой доли аномалий (`contamination`).
- Пока нет аутентификации API, мониторинга дрейфа и автоматического переобучения.
- Возможные шаги: интервалы прогноза, MLflow Model Registry, переобучение по расписанию, интеграция с реальными источниками, метрики Prometheus.

## Лицензия

MIT — см. [LICENSE](LICENSE).
