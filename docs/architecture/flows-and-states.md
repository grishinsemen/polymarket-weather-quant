# Потоки данных и жизненные циклы (Sequence & State Diagrams)

Документ визуализирует динамическое поведение системы: конечные автоматы ключевых бизнес-сущностей (`Weather Event`, `Maker Order & Position`) и диаграммы последовательности сквозных сценариев (обработка `Routine METAR` / `SPECI`, цикл `Experiment Replay` и безопасный `Promote`).

---

## 1. Жизненный цикл рынка (`Weather Event` State Machine)

```mermaid
stateDiagram-v2
    [*] --> Discovered: Gamma API discovery

    Discovered --> Validating: Парсинг ICAO, правил METAR и Bucket
    Validating --> Quarantined: Не-METAR источник или неоднозначный парсинг
    Validating --> ActivePremarket: Валидация пройдена (ICAO + Routine METAR)

    Quarantined --> [*]: Изолирован в quarantined_events (торговля запрещена)

    ActivePremarket --> IntradayTracking: Начало локальных суток станции (приход METAR)
    IntradayTracking --> CutoffHold: Приближение окна расчёта (cutoff_minutes)
    CutoffHold --> Settled: Финальная суточная сводка Routine METAR
    Settled --> [*]: Архивация и расчёт итогового PnL / CLV
```

---

## 2. Жизненный цикл заявки и позиции (`Maker Order` & `Position`)

```mermaid
stateDiagram-v2
    [*] --> SignalGenerated: Edge >= min_edge

    SignalGenerated --> RejectedByRisk: Лимит $5/Bucket, $8/City, 40% Cash Reserve, Stale Feed или Pause
    RejectedByRisk --> [*]: Запись причины в strategy_audit_log

    SignalGenerated --> RestingPostOnly: Риск-фильтры пройдены (Post-Only Maker Order, 0% fee)

    RestingPostOnly --> Canceled: Приход SPECI / Stale Feed / Reprice / Cutoff
    Canceled --> [*]: Освобождение зарезервированного лимита

    RestingPostOnly --> OpenPosition: Касание или пробитие цены в стакане CLOB (Fill)
    OpenPosition --> IntradayRepricing: Новый Routine METAR или схождение Fair Probability

    IntradayRepricing --> OpenPosition: Удержание позиции (edge сохраняется)
    IntradayRepricing --> ClosedEarly: Passive Maker Exit (фиксация прибыли / сокращение риска)
    OpenPosition --> SettledPosition: Истечение локального дня станции

    ClosedEarly --> [*]: Запись realized_pnl_usd и clv_snapshots
    SettledPosition --> [*]: Расчёт по $1.00 / $0.00 и фиксация CLV
```

---

## 3. Sequence Diagram: Обработка `Routine METAR` vs `SPECI` в реальном времени

Сценарий иллюстрирует реактивную обработку метеособытий в `AutonomousRuntime` с защитой от неквалифицируемых сводок `SPECI` и строгим соблюдением риск-лимитов.

```mermaid
sequenceDiagram
    autonumber
    participant AW as AviationWeather / IEM
    participant RS as StationRadarService
    participant DB as SQLite + ParquetArchive
    participant PE as ProbabilityEngine
    participant SE as StrategyEngine & Risk
    participant EX as PaperExecutor (CLOB)
    participant UI as Web Terminal & Telegram

    AW->>RS: Сырой отчёт (METAR или SPECI)
    RS->>RS: Парсинг заголовка, ICAO и RMK Tenths

    alt Внеплановая сводка SPECI
        RS->>SE: Сигнал защитной отмены (SPECI_TRIGGER)
        SE->>EX: Отменить уязвимые активные Maker Orders
        EX->>DB: Обновить orders(status=CANCELED) + strategy_audit_log
        Note over RS,DB: SPECI не записывается в расчётный максимум
    else Плановая сводка Routine METAR
        RS->>DB: Сохранить наблюдение (UNIQUE check + Parquet append)
        RS->>PE: Пересчитать Fair Probability (Censored-Max + MOS)
        PE->>DB: Сохранить predictions (тег model_version, is_impossible)
        PE->>SE: Передать обновлённые вероятности (Intraday Repricing)
        SE->>SE: Проверить Risk Guardrails ($5/$8/40%/Stale/Pause)
        alt Лимиты пройдены и есть Edge
            SE->>EX: Разместить / обновить Post-Only Maker Order
            EX->>DB: Записать orders / fills / positions / clv_snapshots
            EX->>UI: Push-уведомление в Telegram (с дедупликацией)
        else Риск-фильтр заблокировал действие
            SE->>DB: Записать отказ в strategy_audit_log
        end
        RS->>UI: Broadcast обновлённого состояния через /ws/stream
    end
```

---

## 4. Sequence Diagram: Детерминированный `Experiment Replay` и `Promote`

Сценарий показывает, как исследователь безопасно проверяет новую пару `(Model Version, Strategy Version)` на исторических архивах `Parquet` без влияния на живой цикл и без потери исторической атрибуции.

```mermaid
sequenceDiagram
    autonumber
    participant Op as Оператор (Web Terminal)
    participant API as FastAPI (routes_replay)
    participant Worker as Thread Pool (asyncio.to_thread)
    participant PQ as ParquetArchiveStore
    participant Engine as Probability + Strategy + PaperExecutor
    participant DB as SQLite (Registry & Runs)

    Op->>API: POST /api/replay/run (model_v, strategy_v, date_range)
    API->>Worker: Вынести симуляцию из live event loop
    loop Чанковое чтение по хронологии (VirtualClock)
        Worker->>PQ: Загрузить чанк снимков (timestamp < decision_time)
        Worker->>Engine: Прогнать шаг (те же модули, что и в live)
    end
    Worker->>DB: Сохранить метрики в experiment_runs (Brier, CLV, Fill Rate, DD, PnL)
    Worker-->>API: Результат прогона
    API-->>Op: Отобразить сравнение в Experiment Lab

    Op->>API: POST /api/replay/promote (выбранный run_id)
    API->>DB: Переключить is_active в model_versions / strategy_versions
    Note over DB: Исторические predictions/orders/fills прежних версий остаются нетронутыми
    API-->>Op: Подтверждение активации новой версии
```
