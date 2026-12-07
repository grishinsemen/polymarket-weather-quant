# Модель данных (Data Model & ERD)

Документ описывает логическую и физическую модель данных системы: разделение между операционным хранилищем (`SQLite`) и аналитическим архивом (`Apache Parquet`), ER-диаграмму всех 14 таблиц, словарь сущностей и ключевые инварианты целостности.

---

## 1. Стратегия хранения: OLTP (SQLite) vs OLAP/Replay (Parquet)

Система осознанно разделяет данные на два контура хранения:

| Контур | Хранилище | Назначение | Паттерн доступа |
|---|---|---|---|
| **Операционное состояние (OLTP)** | `SQLite` (`aiosqlite`, `PRAGMA foreign_keys = ON`) | Реестр версий моделей/стратегий, активные события, ордера, исполнения, позиции, CLV, аудит решений и результаты `Experiment Replay` | Частые точечные записи и фильтрация по `(model_version, strategy_version)`, `event_id`, `status` |
| **Потоковый архив (OLAP / Time-Series)** | `Apache Parquet` (`ParquetArchiveStore`, партиционировано по дате) | Миллионы снимков стаканов `CLOB`, траектории метеоансамблей (~120 членов + shadow-модели) и исторические `Routine METAR` | Append-only запись с авто-компакцией партиций; потоковое чанковое чтение в `Experiment Replay` и ML-пайплайне без OOM |

---

## 2. ER-диаграмма операционной БД (SQLite)

```mermaid
erDiagram
    model_versions {
        TEXT model_version PK
        TEXT model_type
        TEXT feature_schema_hash
        TEXT train_start_utc
        TEXT train_end_utc
        REAL brier_score
        REAL pinball_loss
        INTEGER is_active
        TEXT created_at_utc
    }

    strategy_versions {
        TEXT strategy_version PK
        REAL reference_bankroll
        REAL kelly_fraction
        REAL max_bucket_usd
        REAL max_city_exposure_usd
        REAL intraday_cash_reserve_ratio
        REAL min_edge
        INTEGER is_active
        TEXT created_at_utc
    }

    weather_events {
        TEXT event_id PK
        TEXT slug
        TEXT station_icao
        TEXT local_date
        TEXT polarity
        INTEGER remark_tenths_enabled
        TEXT unit
        TEXT buckets_json
        INTEGER fees_enabled
        INTEGER active
        TEXT discovered_at_utc
    }

    quarantined_events {
        TEXT event_id PK
        TEXT slug
        TEXT reason_code
        TEXT reason_detail
        TEXT quarantined_at_utc
    }

    metar_observations {
        INTEGER id PK
        TEXT station_icao
        TEXT raw_report
        TEXT observed_at_utc
        TEXT ingested_at_utc
        REAL temp_c
        INTEGER whole_temp_c
        REAL remark_tenths_c
        INTEGER is_routine
    }

    predictions {
        TEXT prediction_id PK
        TEXT event_id
        TEXT station_icao
        TEXT bucket_id
        REAL fair_probability
        INTEGER is_impossible
        TEXT model_version FK
        TEXT computed_at_utc
    }

    signals {
        TEXT signal_id PK
        TEXT event_id
        TEXT bucket_id
        TEXT phase
        TEXT side
        REAL fair_probability
        REAL limit_price
        REAL edge
        REAL suggested_size_usd
        TEXT model_version FK
        TEXT strategy_version FK
        TEXT created_at_utc
    }

    orders {
        TEXT order_id PK
        TEXT event_id
        TEXT bucket_id
        TEXT token_id
        TEXT side
        REAL limit_price
        REAL size_shares
        REAL size_usd
        INTEGER post_only
        TEXT phase
        TEXT status
        TEXT model_version FK
        TEXT strategy_version FK
        TEXT created_at_utc
        TEXT updated_at_utc
    }

    fills {
        TEXT fill_id PK
        TEXT order_id FK
        TEXT event_id
        TEXT bucket_id
        TEXT side
        REAL fill_price
        REAL fill_shares
        REAL fill_usd
        REAL fee_usd
        INTEGER is_maker
        TEXT model_version FK
        TEXT strategy_version FK
        TEXT filled_at_utc
    }

    positions {
        TEXT position_id PK
        TEXT event_id
        TEXT bucket_id
        REAL shares
        REAL avg_entry_price
        REAL cost_basis_usd
        REAL mark_price
        REAL unrealized_pnl_usd
        REAL realized_pnl_usd
        TEXT status
        TEXT model_version FK
        TEXT strategy_version FK
        TEXT updated_at_utc
    }

    clv_snapshots {
        TEXT clv_id PK
        TEXT fill_id FK
        TEXT event_id
        TEXT bucket_id
        REAL entry_price
        REAL benchmark_midpoint
        REAL clv
        INTEGER horizon_minutes
        TEXT model_version FK
        TEXT strategy_version FK
        TEXT captured_at_utc
    }

    experiment_runs {
        TEXT run_id PK
        TEXT model_version FK
        TEXT strategy_version FK
        TEXT dataset_start_utc
        TEXT dataset_end_utc
        REAL brier_score
        REAL avg_clv
        REAL fill_rate
        INTEGER trade_count
        REAL max_drawdown_usd
        REAL net_pnl_usd
        INTEGER is_promoted
        TEXT created_at_utc
    }

    strategy_audit_log {
        INTEGER audit_id PK
        TEXT event_id
        TEXT bucket_id
        TEXT decision
        TEXT reason_codes_json
        TEXT detail_json
        TEXT model_version FK
        TEXT strategy_version FK
        TEXT created_at_utc
    }

    strategy_state {
        TEXT key PK
        TEXT value
        TEXT updated_at_utc
    }

    model_versions ||--o{ predictions : "tags"
    model_versions ||--o{ signals : "tags"
    model_versions ||--o{ orders : "tags"
    model_versions ||--o{ fills : "tags"
    model_versions ||--o{ positions : "tags"
    model_versions ||--o{ clv_snapshots : "tags"
    model_versions ||--o{ experiment_runs : "evaluates"
    model_versions ||--o{ strategy_audit_log : "audits"

    strategy_versions ||--o{ signals : "governs"
    strategy_versions ||--o{ orders : "governs"
    strategy_versions ||--o{ fills : "governs"
    strategy_versions ||--o{ positions : "governs"
    strategy_versions ||--o{ clv_snapshots : "governs"
    strategy_versions ||--o{ experiment_runs : "evaluates"
    strategy_versions ||--o{ strategy_audit_log : "audits"

    weather_events ||--o{ predictions : "event_id"
    weather_events ||--o{ signals : "event_id"
    weather_events ||--o{ orders : "event_id"
    weather_events ||--o{ positions : "event_id"

    orders ||--o{ fills : "executes"
    fills ||--o{ clv_snapshots : "measures_clv"
```

> **Примечание по связям:** внешние ключи `model_version`, `strategy_version`, `order_id` и `fill_id` принудительно контролируются на уровне СУБД (`PRAGMA foreign_keys = ON`). Связь операционных таблиц с `weather_events` по `event_id` поддерживается на уровне доменного слоя, чтобы исторические сделки сохранялись независимо от жизненного цикла активных рынков.

---

## 3. Словарь сущностей (Data Dictionary)

### 3.1 Реестр версий и экспериментов (Governance)
- **`model_versions`** — иммутабельный реестр версий вероятностных моделей (тип модели, хеш схемы признаков `feature_schema_hash`, окно обучения `train_start_utc..train_end_utc`, метрики `brier_score`/`pinball_loss`, сериализованный `config_json`, флаг `is_active`).
- **`strategy_versions`** — иммутабельный реестр правил риск-менеджмента и торговли (`reference_bankroll`, `kelly_fraction`, `max_bucket_usd`, `max_city_exposure_usd`, `intraday_cash_reserve_ratio`, `min_edge`, `min_top_liquidity_usd`, `stale_feed_seconds`, `cutoff_minutes_before_settlement`, `config_json`).
- **`experiment_runs`** — итоговые метрики детерминированных прогонов `Experiment Replay` по паре `(model_version, strategy_version)` и диапазону дат, включая флаг `is_promoted`.

### 3.2 Обнаружение рынков и метеоданные (Discovery & Weather)
- **`weather_events`** — нормализованные валидные рынки Polymarket: ICAO-код станции (`station_icao`), метаданные ВПП (`station_json`), локальная дата, полярность (`HIGHEST`/`LOWEST`), единица измерения (`C`/`F`), массив исходов (`buckets_json`), правила `Remark Tenths` и комиссии (`taker_base_fee_bps`, `maker_base_fee_bps`).
- **`quarantined_events`** — изолированные контракты, не прошедшие валидацию (не-METAR источник расчёта, неоднозначный парсинг правил), с машиночитаемым `reason_code` и описанием `reason_detail`.
- **`metar_observations`** — квалифицируемые наблюдения `Routine METAR` с уникальным ограничением `UNIQUE(station_icao, observed_at_utc, raw_report)` для идемпотентности загрузки; хранит температуру строго в °C (`temp_c`, `whole_temp_c`, `remark_tenths_c`), ветер и облачность.

### 3.3 Вероятности, ордера, исполнение и аудит (Execution & Risk)
- **`predictions`** — пошаговые оценки `fair_probability` по каждому `Bucket` (сырой ансамбль, после `Station Bias`, после intraday `Routine METAR`, флаг `is_impossible`).
- **`signals`** — сгенерированные торговые сигналы с фазой (`PREMARKET`/`INTRADAY`), направлением, `edge`, расчётным размером `suggested_size_usd` и `reason_codes_json`.
- **`orders`** — виртуальные или живые заявки (`post_only`, `limit_price`, `size_shares`, `size_usd`, `status`).
- **`fills`** — факты исполнения ордеров (`fill_price`, `fill_shares`, `fee_usd`, `is_maker`), связанные с `orders(order_id)`.
- **`positions`** — агрегированные открытые и закрытые позиции по `Bucket` (`shares`, `avg_entry_price`, `cost_basis_usd`, `unrealized_pnl_usd`, `realized_pnl_usd`, `status`).
- **`clv_snapshots`** — замеры `Closing Line Value` после исполнения (`fill_id -> entry_price vs benchmark_midpoint` на заданном горизонте `horizon_minutes`).
- **`strategy_audit_log`** — структурированный журнал всех решений стратегии (включая причины отказов риск-фильтров: `CITY_EXPOSURE_CAP`, `STALE_FEED`, `INSUFFICIENT_EDGE` и т.д.) с индексами по `(decision, created_at_utc)` и `(created_at_utc DESC, audit_id DESC)`.
- **`strategy_state`** — key-value состояние оператора (например, ключ `operator_paused`).

---

## 4. Архивное хранилище (`ParquetArchiveStore`)

Файлы располагаются в `WEATHER_QUANT_ARCHIVE_DIR` (по умолчанию `data/archive/`) и разделены на 3 доменных потока:

| Поток | Директория | Содержимое | Ключевые поля временной целостности |
|---|---|---|---|
| **Стаканы CLOB** | `orderbook/` | Снимки top-5 Bid/Ask, midpoint, spread, глубина по каждому `token_id` / `bucket_id` | `captured_at_utc`, `ingested_at_utc` |
| **Сводки METAR** | `metar/` | Архив `Routine METAR` наблюдений по станциям ICAO | `observed_at_utc`, `ingested_at_utc` |
| **Ансамбли и MOS** | `ensemble/` | ~120 траекторий физических моделей (`ECMWF`, `GFS`, `ICON`), операционные MOS-якоря и `metadata["shadow_models"]` | `init_time_utc`, `ingested_at_utc` |

Для предотвращения фрагментации мелких файлов реализована фоновая авто-компакция партиций и потоковое чанковое чтение (`read_orderbook_snapshots`, `read_metar_observations`, `read_ensemble_snapshots`).

---

## 5. Ключевые инварианты целостности данных

1. **Изоляция версий:** любой запрос баланса, экспозиции, позиций, PnL и CLV обязан фильтроваться по паре `(model_version, strategy_version)` — смешение метрик разных версий запрещено.
2. **Канонические единицы измерения:** внутри БД и расчётного ядра все температуры хранятся строго в `°C`; конвертация в `°F` выполняется исключительно на границе API/UI DTO (`to_event_unit`).
3. **Идемпотентность наблюдений:** повторное получение той же сводки `METAR` от внешнего API не создаёт дубликатов благодаря составному `UNIQUE(station_icao, observed_at_utc, raw_report)`.
4. **Запрет утечки будущего:** все записи в `ParquetArchiveStore` снабжаются `ingested_at_utc`, чтобы `Experiment Replay` и `ML Dataset Builder` видели только факты, доступные строго до `decision_time`.
