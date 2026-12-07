# Документация проекта

Оглавление технической и аналитической документации проекта **Polymarket Daily Weather Quant Engine & Terminal**.

## Основные документы

| Документ | Что внутри |
|---|---|
| [`GLOSSARY.md`](../GLOSSARY.md) | Словарь терминов предметной области (погода, стакан, риск, версионирование) |
| [`docs/requirements/SRS.md`](requirements/SRS.md) | Требования: контекст, границы, **FR-01..FR-12**, **NFR-01..NFR-08** и матрица покрытия тестами (**RTM**) |
| [`docs/architecture/data-model.md`](architecture/data-model.md) | ER-диаграмма 14 таблиц `SQLite`, описание сущностей, структура `Parquet` и правила хранения |
| [`docs/architecture/integrations.md`](architecture/integrations.md) · [`docs/api/openapi.yaml`](api/openapi.yaml) | Таблица 6 внешних API (протоколы, квоты, fallback), WebSocket `/ws/stream` и спецификация **OpenAPI 3.x** |
| [`docs/architecture/flows-and-states.md`](architecture/flows-and-states.md) | Диаграммы состояний (`Weather Event`, `Maker Order`) и последовательности (`METAR/SPECI`, `Experiment Replay`) |
| [`docs/architecture/runtime-wiring.md`](architecture/runtime-wiring.md) | Схема сервисов `app.state`, фоновых воркеров и роутеров FastAPI |
| [`docs/experiments/README.md`](experiments/README.md) | Журнал экспериментов и сравнений моделей/стратегий (`LogLoss`, `Brier`, `CLV`, `Max DD`, `Net PnL`) |
| [`CODING_STANDARDS.md`](../CODING_STANDARDS.md) | Правила разработки и автопроверки в CI (`test_09_architecture_guardrails.py`) |

## Архитектурные решения (ADR)

- [ADR-0001](adr/0001-pure-metar-station-scope.md) — Ограничение V1 рынками ICAO `Routine METAR` и карантин неоднозначных контрактов
- [ADR-0002](adr/0002-hybrid-mos-ensemble-plus-quantile-ml.md) — Гибридное 3-слойное ядро + leak-free Quantile ML MOS на топ-станциях
- [ADR-0003](adr/0003-two-phase-maker-paper-engine-and-executor-seam.md) — Двухфазный жизненный цикл Maker-заявок за интерфейсом `PaperExecutor`
- [ADR-0004](adr/0004-split-fastapi-backend-and-nextjs-terminal.md) — Разделение асинхронного FastAPI-движка и Next.js веб-терминала
- [ADR-0005](adr/0005-zero-dollar-mos-feeds-and-honest-init-time.md) — Бесплатные операционные MOS-фиды и обучение с учётом задержки публикации (`init_time + p95 pub_time`)

## Исследования и заметки

- [`docs/architecture/hybrid-phys-ai-nowcast-v4.md`](architecture/hybrid-phys-ai-nowcast-v4.md) — Проектирование гибридного физико-AI nowcast-движка `v4`
- [`docs/architecture/p0-2-low-latency-nwp-feed.md`](architecture/p0-2-low-latency-nwp-feed.md) — Заметка по снижению задержки NWP-фидов
- [`docs/research/github-weather-prediction-systems.md`](research/github-weather-prediction-systems.md) — Обзор открытых систем прогнозирования погоды
