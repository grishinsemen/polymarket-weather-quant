# Документация проекта (System Analysis & Architecture Portal)

Единая точка входа в системно-аналитические, архитектурные и исследовательские артефакты проекта **Polymarket Daily Weather Quant Engine & Pro Terminal**.

---

## Карта артефактов Системного Аналитика

| Слой анализа | Артефакт | Что внутри |
|---|---|---|
| **1. Доменный словарь** | [`GLOSSARY.md`](../GLOSSARY.md) | Единый язык предметной области (Ubiquitous Language) с явными анти-терминами (`_Avoid_`) |
| **2. Требования (SRS)** | [`docs/requirements/SRS.md`](requirements/SRS.md) | Бизнес-цели, стейкхолдеры, Scope/Out of Scope, **FR-01..FR-12**, измеримые **NFR-01..NFR-08** и **Матрица трассируемости (RTM)** |
| **3. Модель данных (ERD)** | [`docs/architecture/data-model.md`](architecture/data-model.md) | Полная **ER-диаграмма** 14 таблиц `SQLite`, словарь сущностей, стратегия `OLTP vs OLAP (Parquet)` и инварианты данных |
| **4. Интеграции и API** | [`docs/architecture/integrations.md`](architecture/integrations.md) · [`docs/api/openapi.yaml`](api/openapi.yaml) | Матрица 6 внешних интеграций (SLA, квоты, fallback), контракт WebSocket `/ws/stream`, экспортированная спецификация **OpenAPI 3.x** |
| **5. Поведение и процессы** | [`docs/architecture/flows-and-states.md`](architecture/flows-and-states.md) | **State Machines** (`Weather Event`, `Maker Order & Position`) и **Sequence Diagrams** (`METAR/SPECI`, `Experiment Replay & Promote`) |
| **6. Runtime-архитектура** | [`docs/architecture/runtime-wiring.md`](architecture/runtime-wiring.md) | Карта сервисов `app.state`, фоновых `asyncio`-воркеров и роутеров FastAPI |
| **7. Архитектурные решения (ADR)** | [`docs/adr/`](adr/) | 5 стандартизированных ADR (`Context / Decision / Alternatives Considered / Consequences`) |
| **8. Валидация гипотез** | [`docs/experiments/README.md`](experiments/README.md) | Журнал детерминированных экспериментов с метриками до/после (`LogLoss`, `Brier`, `CLV`, `Max DD`, `Net PnL`) |
| **9. Стандарты и Guardrails** | [`CODING_STANDARDS.md`](../CODING_STANDARDS.md) | Архитектурные правила, проверяемые автоматически в CI (`test_09_architecture_guardrails.py`) |

---

## Реестр ADR (Architecture Decision Records)

- [ADR-0001](adr/0001-pure-metar-station-scope.md) — Ограничение V1 строго рынками ICAO `Routine METAR` и карантин неоднозначных контрактов
- [ADR-0002](adr/0002-hybrid-mos-ensemble-plus-quantile-ml.md) — Гибридное 3-слойное ядро + leak-free Quantile ML MOS на топ-станциях
- [ADR-0003](adr/0003-two-phase-maker-paper-engine-and-executor-seam.md) — Двухфазный жизненный цикл Maker-заявок за швом `PaperExecutor`
- [ADR-0004](adr/0004-split-fastapi-backend-and-nextjs-terminal.md) — Разделение асинхронного FastAPI-движка и Next.js веб-терминала
- [ADR-0005](adr/0005-zero-dollar-mos-feeds-and-honest-init-time.md) — Бесплатные операционные MOS-фиды и честное обучение с `init_time + p95 pub_time`

---

## Углублённые R&D спецификации

- [`docs/architecture/hybrid-phys-ai-nowcast-v4.md`](architecture/hybrid-phys-ai-nowcast-v4.md) — Архитектура гибридного физико-AI nowcast-движка `v4`
- [`docs/architecture/p0-2-low-latency-nwp-feed.md`](architecture/p0-2-low-latency-nwp-feed.md) — Проектирование низколатентного NWP-фида
- [`docs/research/github-weather-prediction-systems.md`](research/github-weather-prediction-systems.md) — Обзор открытых систем прогнозирования погоды
- [`.scratch/weather-quant/spec.md`](../.scratch/weather-quant/spec.md) — Исходная декомпозиция V1 (30 User Stories и 7 тикетов реализации)
