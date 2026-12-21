# Архитектура ML Intelligence Platform

Документ описывает, как устроен проект: поток данных, признаки, схемы обучения, артефакты, сервис инференса и инфраструктуру.

## 1. Компоненты

| Компонент | Расположение | Назначение |
| --- | --- | --- |
| Генератор данных | `src/mlplatform/data/generator.py` | синтетические SKU, дневной спрос и остатки, журнал складских операций с внедрёнными аномалиями |
| Признаки | `src/mlplatform/data/features.py` | лаги, скользящие статистики, календарные признаки, производные признаки риска и аномалий; хронологическое разбиение |
| Модели | `src/mlplatform/models/` | обучение Demand Forecasting, Stockout Prediction, Anomaly Detection; метрики; реестр артефактов |
| Пайплайн | `src/mlplatform/training/pipeline.py` | сквозной запуск обучения, сохранение моделей, отчётов и графиков |
| MLflow-трекинг | `src/mlplatform/training/tracking.py` | опциональное логирование параметров, метрик и метаданных |
| Инференс | `src/mlplatform/serving/predictor.py`, `schemas.py` | загрузка артефактов и данных, рекурсивный прогноз, what-if риск дефицита, скоринг операций, Pydantic-контракты |
| REST API | `src/mlplatform/api/main.py`, `db.py` | FastAPI-приложение, журнал предсказаний в SQLAlchemy-БД |
| Дашборд | `src/mlplatform/dashboard/app.py` | Streamlit-интерфейс поверх артефактов и отчётов |
| Отчёты | `src/mlplatform/reports.py` | графики matplotlib в `reports/figures` |

## 2. Поток данных

```
generator ──► data/raw/{skus,demand_history,warehouse_operations}.csv
                    │
                    ▼
features.py ──► train / validation / test (строго по датам)
                    │
                    ▼
models/*.py ──► artifacts/models/<module>/<version>/{model.joblib, metadata.json}
                    │            artifacts/models/manifest.json
                    ├──► reports/metrics.json, reports/*.csv, reports/figures/*.png
                    └──► MLflow (опционально)
                              │
                              ▼
              ModelService ──► FastAPI ──► prediction_logs (SQLite/PostgreSQL)
                    │
                    └──► Streamlit dashboard
```

## 3. Данные

Генератор детерминирован (`numpy.random.default_rng(seed)`), параметры задаются `DataConfig`:

- 40 SKU в пяти категориях (`Electronics`, `Home Appliances`, `Tools`, `Office Supplies`, `Auto Parts`);
- 540 дней с `2025-01-01` по `2026-06-24`;
- спрос: базовый уровень SKU × день недели × годовая сезонность × тренд × промо-множитель × шум;
- остатки: политика пополнения «заказ при остатке ≤ точки заказа; поставка через `lead_time_days` с задержкой 0–2 дня»; дефицит фиксируется, когда дневной спрос превышает остаток;
- журнал операций: 6 000 строк, 2,5 % — внедрённые аномалии четырёх типов: `quantity_spike`, `off_hours`, `duration_outlier`, `value_mismatch`.

Метки аномалий используются только для оценки Isolation Forest и никогда — при обучении.

## 4. Признаки

### 4.1. Demand Forecasting

Для дня `t` используются только данные до `t-1` включительно:

- лаги спроса: 1, 7, 14, 28 дней;
- скользящие среднее и стандартное отклонение за 7 и 28 дней (сдвиг 1);
- число промо-дней за 7 дней (сдвиг 1);
- календарь: день недели, месяц, sin/cos дня года, выходной, индекс дня;
- статические признаки SKU: категория, срок поставки, точка заказа, себестоимость.

Цель — фактический спрос дня `t`. Признаки целевого дня не зависят от его собственного значения (это проверяется тестом `test_demand_features_do_not_leak_target_day`).

### 4.2. Stockout Prediction

Признаки на конец дня `t`: остаток, точка заказа, срок поставки, средний спрос за 7 и 28 дней, стандартное отклонение за 28 дней, число промо-дней за 7 дней, категория; производные: запас в днях, отношение остатка к точке заказа, тренд `avg7/avg28`, волатильность.

Цель `stockout_within_lead_time` — был ли дефицит в любой из дней `t+1 … t+lead_time_days`. Последние `lead_time_days` дней каждого SKU исключаются (будущее неизвестно).

### 4.3. Anomaly Detection

Признаки: тип операции, зона склада, количество и его логарифм, себестоимость, стоимость и её логарифм, стоимость за единицу, отношение стоимости за единицу к себестоимости, отношение количества к медиане для пары (SKU, тип операции), час, признак нерабочего часа, день недели, длительность и её логарифм.

Медианы типичного количества считаются по обучающей части (70 % по времени) и сохраняются в артефакте вместе с зонами склада; для неизвестного SKU используется медиана по типу операции.

## 5. Обучение и оценка

### 5.1. Разбиение

Все модули используют хронологическое разбиение без перемешивания:

- Demand: 65 % train / 15 % validation / 20 % test (по датам);
- Stockout: 65 % / 15 % / 20 % (по датам среди размеченных строк);
- Anomaly: 70 % train / 30 % test (по времени операций).

### 5.2. Demand Forecasting

| Семейство | Кандидаты гиперпараметров |
| --- | --- |
| Linear Regression | — |
| Random Forest | `max_depth ∈ {8, 14, None}`, `min_samples_leaf ∈ {2, 1, 3}`, 200 деревьев |
| XGBoost | `max_depth ∈ {4, 6, 8}`, `learning_rate ∈ {0.05, 0.05, 0.03}`, 400 деревьев |

Препроцессинг: `StandardScaler` для числовых признаков, `OneHotEncoder(handle_unknown="ignore")` для категорий. Лучший конфиг каждого семейства выбирается по RMSE на validation, затем лучшая модель дообучается на train + validation и оценивается на test. Baseline — наивный прогноз `demand_lag_7` (спрос неделю назад). Метрики: MAE, RMSE, R², MAPE.

### 5.3. Stockout Prediction

| Семейство | Кандидаты |
| --- | --- |
| Logistic Regression (`class_weight="balanced"`) | `alpha ∈ {0.1, 1.0, 10.0}` |
| Random Forest (`class_weight="balanced_subsample"`) | `max_depth ∈ {8, 12, None}`, `min_samples_leaf ∈ {3, 2, 5}`, 200 деревьев |

Семейство и конфиг выбираются по ROC-AUC на validation (при отсутствии обоих классов — по F1). Порог вероятности подбирается на validation максимизацией F1, затем модель дообучается на train + validation и оценивается на test. Метрики: precision, recall, F1, ROC-AUC, матрица ошибок.

### 5.4. Anomaly Detection

`IsolationForest(n_estimators=300, contamination=0.025, random_state=42)` в `Pipeline` с one-hot-преобразованием категорий. Модель для оценки обучается на первых 70 % операций, финальная модель для продакшена переобучается на всех операциях. Оценка — precision, recall, F1, ROC-AUC, разбивка обнаружения по типам аномалий.

## 6. Реестр и версионирование

```
artifacts/models/
├── manifest.json
├── demand_forecasting/<version>/{model.joblib, metadata.json}
├── stockout_prediction/<version>/{model.joblib, metadata.json}
└── anomaly_detection/<version>/{model.joblib, metadata.json}
```

- Версия по умолчанию — UTC-время запуска `YYYYMMDD-HHMMSS`.
- `metadata.json` содержит имя модели, параметры, метрики, порог (для stockout), списки признаков, разбиение, размер обучающей выборки, медианы (для anomaly) и `library_versions` — версии Python, numpy, pandas, scikit-learn, xgboost, joblib на момент обучения.
- `manifest.json` указывает текущую версию каждого модуля и её сводные метрики; сервис загружает модели только по манифесту.

## 7. Инференс

`ModelService` инициализируется один раз при старте API:

1. загружает три модели и метаданные из реестра;
2. загружает справочник SKU и историю спроса;
3. строит последние снимки признаков риска дефицита;
4. хранит медианы аномалий.

Перед загрузкой каждой модели `ModelService` сверяет ветки major.minor для numpy, pandas, scikit-learn, xgboost и joblib из `library_versions` с установленными версиями. При любом расхождении (или отсутствии библиотеки) выбрасывается `ModelsNotAvailableError` со списком всех несовпадений и подсказкой установить зависимости из `requirements.txt`; API переходит в `degraded`, а дашборд показывает ошибку. Это защищает от невнятных сбоев joblib при несовместимых версиях зависимостей.

- **Demand**: рекурсивный прогноз. Для каждого шага строится строка признаков на будущую дату (промо = 0) теми же функциями `build_demand_features`, что и при обучении; предсказание добавляется в историю и используется как лаг для следующего шага. Значение обрезается снизу нулём.
- **Stockout**: берётся последний снимок SKU; переданные в запросе первичные признаки заменяют снимок; производные пересчитываются `derive_stockout_features`. Уровень риска: `< 0.35` — low, `≥ 0.65` — high, иначе medium; `will_stockout = probability ≥ threshold`.
- **Anomalies**: вход преобразуется в DataFrame, признаки строятся `build_anomaly_features` с сохранёнными медианами; `anomaly_score = −decision_function`, флаг — `predict == −1`; дополнительно возвращаются эвристические `signals` (off-hours, необычный объём, несоответствие стоимости, необычная длительность) для объяснения пользователю.

## 8. API и журнал предсказаний

- `create_app(settings)` — фабрика FastAPI-приложения с `lifespan`: создаёт таблицы БД, инициализирует `ModelService`, при ошибке переводит сервис в деградированный режим (эндпоинты предсказаний отвечают 503, `/health` — `degraded`).
- Ошибки приводятся к единому виду `{"error": {"code": ..., "message": ...}}`; ошибки валидации — 422 с `details`.
- Каждое успешное предсказание пишется в таблицу `prediction_logs` (endpoint, sku_id, JSON запроса и ответа, модель и версия, время UTC). Ошибка записи логируется и не прерывает ответ.
- Локально используется SQLite (`data/mlplatform.db`), в Docker Compose — PostgreSQL по `MLP_DATABASE_URL`.

## 9. Инфраструктура

- `Dockerfile` — единый образ для API, обучения и дашборда; `PYTHONPATH=/app/src`, `MLP_ROOT=/app`.
- `docker-compose.yml`:
  - `postgres` — PostgreSQL 16 с healthcheck и томом `pgdata`;
  - `trainer` — генерация данных (если их нет) и обучение; завершается успешно до старта API и дашборда;
  - `api` — Uvicorn на порту 8000, зависит от `postgres` (healthy) и `trainer` (completed);
  - `dashboard` — Streamlit на порту 8501, зависит от `trainer`.
- Учётные данные PostgreSQL не хранятся в `docker-compose.yml`: `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` берутся из `.env` (шаблон — `.env.example`, сам `.env` в `.gitignore`); в шаблоне `POSTGRES_PASSWORD` пустой, поэтому без собственного непустого пароля Compose останавливается с подсказкой.
- Каталоги `data/`, `artifacts/`, `reports/` монтируются в контейнеры как тома.
- MLflow: `python scripts/train_models.py --mlflow` пишет run'ы в SQLite-хранилище `mlflow.db` (артефакты — в `mlartifacts/`; URI переопределяется флагом `--tracking-uri`); просмотр — `mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts`.
- CI (`.github/workflows/ci.yml`): job `test` — установка зависимостей, `ruff`, генерация данных, обучение, `pytest`, выгрузка `reports/`; job `docker` — проверка `docker compose config` и сборка образа; job `gitleaks` — скан истории репозитория на секреты (gitleaks 8.30.1).

## 10. Ограничения и возможные направления развития

- Данные синтетические; качество моделей характеризует именно этот генератор, а не реальный склад.
- Прогноз спроса точечный, без интервалов неопределённости.
- Isolation Forest требует указания ожидаемой доли аномалий (`contamination`).
- Нет аутентификации API, мониторинга дрейфа и автоматического переобучения.
- Возможные шаги: вероятностные интервалы, MLflow Model Registry, фоновое переобучение по расписанию, интеграция с реальными источниками данных, Prometheus-метрики.
