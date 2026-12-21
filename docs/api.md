# REST API — ML Intelligence Platform

Базовый URL локального запуска: `http://127.0.0.1:8000`.

- Интерактивная документация: `/docs` (Swagger UI), `/redoc`.
- Все эндпоинты предсказаний имеют префикс `/api/v1`.
- Формат ошибок:

```json
{
  "error": {
    "code": 404,
    "message": "SKU 'SKU-999' не найден"
  }
}
```

Ошибки валидации возвращаются с кодом `422` и дополнительным полем `details` (список ошибок Pydantic).

| HTTP-код | Когда возникает |
| --- | --- |
| 400/422 | невалидное тело или параметры запроса |
| 404 | неизвестный `sku_id` |
| 503 | модели не обучены, не загружены или несовместимы с установленными версиями зависимостей (numpy, pandas, scikit-learn, xgboost, joblib) |
| 500 | непредвиденная ошибка |

---

## GET /health

Статус сервиса, доступность БД и версии загруженных моделей.

```bash
curl http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "version": "1.0.0",
  "database": "ok",
  "models": {
    "demand_forecasting": "20261221-101524",
    "stockout_prediction": "20261221-101524",
    "anomaly_detection": "20261221-101524"
  },
  "detail": null
}
```

Если модели не загружены или несовместимы с окружением (например, другая ветка scikit-learn, numpy, pandas, xgboost или joblib), `status = "degraded"`, версии `null`, в `detail` — причина со списком несовпадений; эндпоинты предсказаний отвечают `503`.

---

## POST /api/v1/predict/demand

Рекурсивный прогноз спроса по SKU на 1–14 дней вперёд.

**Запрос**

```json
{
  "sku_id": "SKU-001",
  "horizon_days": 3
}
```

**Ответ**

```json
{
  "sku_id": "SKU-001",
  "horizon_days": 3,
  "generated_at": "2026-12-21T09:00:00Z",
  "predictions": [
    {"date": "2026-06-25", "predicted_demand": 57.8},
    {"date": "2026-06-26", "predicted_demand": 68.39},
    {"date": "2026-06-27", "predicted_demand": 65.55}
  ],
  "model_name": "xgboost",
  "model_version": "20261221-101524"
}
```

**Ошибки:** `404` — неизвестный SKU; `422` — `horizon_days` вне диапазона 1–14 или отсутствует `sku_id`.

---

## POST /api/v1/predict/stockout

Вероятность дефицита по последнему снимку состояния SKU. Любой из первичных признаков можно переопределить (what-if); производные признаки пересчитываются автоматически.

**Запрос (без переопределений)**

```json
{
  "sku_id": "SKU-001"
}
```

**Ответ**

```json
{
  "sku_id": "SKU-001",
  "generated_at": "2026-12-21T09:00:00Z",
  "probability": 0.0002,
  "threshold": 0.65,
  "will_stockout": false,
  "risk_level": "low",
  "features_used": {
    "stock_on_hand": 1101.0,
    "reorder_point": 310.0,
    "lead_time_days": 4.0,
    "avg_demand_7": 60.2857,
    "avg_demand_28": 61.8571,
    "demand_std_28": 12.9664,
    "promo_days_7": 0.0,
    "category": "Office Supplies",
    "stock_cover_days": 18.263,
    "stock_vs_reorder": 3.5516,
    "demand_trend": 0.9746,
    "demand_volatility": 0.2096
  },
  "model_name": "random_forest",
  "model_version": "20261221-101524"
}
```

**What-if запрос**

```json
{
  "sku_id": "SKU-001",
  "stock_on_hand": 0
}
```

Фактический ответ модели на этот сценарий: `probability = 0.7155`, `threshold = 0.65`, `will_stockout = true`, `risk_level = "high"`, `features_used.stock_cover_days = 0.0`, `features_used.stock_vs_reorder = 0.0`.

Можно переопределять несколько признаков одновременно, например `{"sku_id": "SKU-001", "stock_on_hand": 0, "avg_demand_7": 45, "lead_time_days": 7}`; производные признаки будут пересчитаны, а вероятность и уровень риска зависят от итогового набора признаков.

Правила:

- `will_stockout = probability >= threshold`;
- `risk_level`: `low` при `probability < 0.35`, `high` при `probability >= 0.65`, иначе `medium`;
- переопределяемые поля: `stock_on_hand`, `reorder_point`, `lead_time_days`, `avg_demand_7`, `avg_demand_28`, `demand_std_28`, `promo_days_7`, `category`.

---

## POST /api/v1/detect/anomalies

Скоринг пакета складских операций (от 1 до 1000 за запрос) моделью Isolation Forest.

**Запрос**

```json
{
  "operations": [
    {
      "operation_id": "normal-1",
      "sku_id": "SKU-001",
      "operation_type": "shipment",
      "quantity": 20,
      "timestamp": "2026-06-01T11:00:00",
      "duration_min": 15,
      "unit_cost": 100
    },
    {
      "operation_id": "bad-1",
      "sku_id": "SKU-001",
      "operation_type": "shipment",
      "quantity": 5000,
      "timestamp": "2026-06-01T02:15:00",
      "duration_min": 500,
      "unit_cost": 100,
      "total_value": 5000
    }
  ]
}
```

Поля: `operation_type ∈ {receipt, shipment, transfer, adjustment, write_off}`; `quantity > 0`; `timestamp` — ISO 8601; `duration_min ≥ 0`; `unit_cost ≥ 0`; `total_value` необязателен (по умолчанию `quantity * unit_cost`); `sku_id`, `operation_id`, `warehouse_zone` необязательны (зона подставляется из справочника SKU, для неизвестного SKU — зона по умолчанию `A`).

**Ответ**

```json
{
  "generated_at": "2026-12-21T09:00:00Z",
  "total": 2,
  "anomalies_count": 1,
  "results": [
    {
      "index": 0,
      "operation_id": "normal-1",
      "sku_id": "SKU-001",
      "is_anomaly": false,
      "anomaly_score": -0.09904,
      "signals": []
    },
    {
      "index": 1,
      "operation_id": "bad-1",
      "sku_id": "SKU-001",
      "is_anomaly": true,
      "anomaly_score": 0.1562,
      "signals": ["off_hours", "unusual_quantity", "value_mismatch", "unusual_duration"]
    }
  ],
  "model_name": "isolation_forest",
  "model_version": "20261221-101524"
}
```

`anomaly_score` — `−decision_function` Isolation Forest: чем больше значение, тем подозрительнее операция. `signals` — эвристические подсказки для пользователя (`off_hours`, `unusual_quantity`, `value_mismatch`, `unusual_duration`), они не влияют на решение модели.

---

## GET /api/v1/models/metrics

Возвращает содержимое `reports/metrics.json`: реальные метрики обучения, параметры лучших моделей, результаты кандидатов, baseline, разбиения и статистику датасета. Если обучение ещё не выполнялось — `503`.

```bash
curl http://127.0.0.1:8000/api/v1/models/metrics
```

---

## GET /api/v1/skus

Справочник SKU для запросов и дашборда.

```json
[
  {
    "sku_id": "SKU-001",
    "name": "Office Supplies 001",
    "category": "Office Supplies",
    "unit_cost": 24.35,
    "lead_time_days": 4,
    "reorder_point": 310,
    "warehouse_zone": "A"
  }
]
```

---

## GET /api/v1/skus/{sku_id}/history?days=60

Последние `days` (1–365) дней истории спроса и остатков SKU.

```json
[
  {
    "date": "2026-06-24",
    "demand": 54,
    "promo": 0,
    "stock_on_hand": 1101,
    "stockout_flag": 0
  }
]
```

---

## Журнал предсказаний

Каждый успешный вызов `POST /api/v1/predict/demand`, `POST /api/v1/predict/stockout` и `POST /api/v1/detect/anomalies` добавляет строку в таблицу `prediction_logs`:

| Колонка | Тип | Описание |
| --- | --- | --- |
| `id` | integer PK | идентификатор |
| `endpoint` | varchar(64) | имя операции |
| `sku_id` | varchar(64), nullable | SKU (для аномалий — `NULL`) |
| `request_json` | text | тело запроса |
| `response_json` | text | тело ответа |
| `model_name` | varchar(64) | модель |
| `model_version` | varchar(64) | версия |
| `created_at` | timestamptz | время UTC |

Пример проверки в SQLite:

```bash
sqlite3 data/mlplatform.db "SELECT endpoint, sku_id, model_name, created_at FROM prediction_logs ORDER BY id DESC LIMIT 5;"
```
