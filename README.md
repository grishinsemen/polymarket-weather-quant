<img width="1687" height="901" alt="image" src="https://github.com/user-attachments/assets/7b0e4de6-c7cd-45c8-ac26-7431b3207b5b" />

<h1 align="center">Polymarket Daily Weather Quant Engine & Pro Terminal</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/LightGBM-ML%20MOS-2E7D32" alt="LightGBM" />
  <img src="https://img.shields.io/badge/Next.js-React-000000?logo=nextdotjs&logoColor=white" alt="Next.js" />
  <img src="https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white" alt="TypeScript" />
  <img src="https://img.shields.io/badge/Apache%20Parquet-Replay%20Archive-50ABF1" alt="Parquet" />
  <img src="https://img.shields.io/badge/OpenAPI-3.x-6BA539?logo=openapiinitiative&logoColor=white" alt="OpenAPI" />
</p>

Событийная (event-driven) система оценки вероятностей, риск-менеджмента и симуляции исполнения ордеров (`PaperExecutor`), лаборатория детерминированных экспериментов (`Experiment Replay`), низкошумный Telegram-радар и веб-терминал (`Next.js`) для дневных температурных рынков прогнозов Polymarket, расчёт которых идёт строго по официальным авиационным сводкам `Routine METAR` конкретных аэропортов (`Station` ICAO).

> **Системная и архитектурная документация:**
> - **Портал документации:** [`docs/README.md`](docs/README.md)
> - **Требования и трассируемость (SRS / FR / NFR / RTM):** [`docs/requirements/SRS.md`](docs/requirements/SRS.md)
> - **Модель данных (ERD 14 таблиц SQLite + Parquet):** [`docs/architecture/data-model.md`](docs/architecture/data-model.md)
> - **Интеграции (6 внешних систем), WS и OpenAPI 3.x:** [`docs/architecture/integrations.md`](docs/architecture/integrations.md) · [`docs/api/openapi.yaml`](docs/api/openapi.yaml)
> - **Диаграммы процессов (State Machines & Sequence):** [`docs/architecture/flows-and-states.md`](docs/architecture/flows-and-states.md)
> - **Архитектурные решения (5 ADR) и Доменный словарь:** [`docs/adr/`](docs/adr/) · [`GLOSSARY.md`](GLOSSARY.md)

> **Статус безопасности:** публичный репозиторий работает в режиме симуляции (`PaperExecutor`) на открытых публичных API без реальных ключей и транзакций. Секреты, локальные базы и архивы исключены из Git и защищены автоматическим тестом-предохранителем.

## Постановка задачи и доменные ограничения

Дневные температурные рынки Polymarket (`Weather Event`, разделённые на взаимоисключающие `Bucket`-контракты) часто неэффективны из-за того, что розничные участники смотрят на бытовые прогнозы погоды, игнорируя правила расчёта биржи и микроструктуру стакана:

- **Точный источник истины (`Station` + `Routine METAR`):** расчёт рынка привязан к конкретному аэропорту ICAO (координаты и высота ВПП), а не «центру города». Принимаются только плановые сводки `METAR` (включая десятые доли из секции `RMK`), а внеплановые `SPECI` используются как быстрый защитный триггер отмены ордеров и не попадают в расчётные максимумы.
- **Отсутствие утечек во времени (Temporal Integrity):** все ML-признаки строятся строго из архивных прогнозов и наблюдений с `timestamp < decision_time`, с хронологическим разбиением выборок (`train < val < test`).
- **Микроструктура и контроль риска:** исполнение строится на пассивных `Post-Only` `Maker Order` заявках (`0%` комиссии, без taker-издержек `weather_fees`), `0.2x` Fractional Kelly, OOS-селективности по станциям и жёстких лимитах (`$5 / Bucket`, `$8 / City Exposure`, `40%` `Intraday Cash Reserve`).
- **Воспроизводимость решений:** каждое изменение модели или стратегии проверяется через детерминированный `Experiment Replay` по архивам `Parquet` по метрикам `Premarket LogLoss`, `Brier Score`, `Maker CLV 30m`, `Max Drawdown` и `Net PnL` (см. [журнал экспериментов](docs/experiments/README.md)).

> **Текущий боевой стек (LIVE):** вероятностная модель **`emos-phys-ai-v4.6`** (гибридный физико-AI `Student-t` EMOS + 50/50 `AIFS` + `Censored-Max` + операционные MOS-якоря NOAA `NBM` / `NWS` / DWD `MOSMIX` + калиброванный intraday nowcast) + стратегия **`kelly-multi-strict-v6.3.3`** (Pure `Post-Only` Maker с `0%` комиссии, `enable_selective_taker=False`, OOS-селективность по станциям, ранжирование по `ROI`, авто-снятие устаревших `SELL`-выходов).

## Архитектура системы

```mermaid
flowchart LR
    subgraph Sources["Внешние источники (Public APIs)"]
        G["Polymarket Gamma API"]
        C["Polymarket CLOB WS / REST"]
        M["AviationWeather / IEM (METAR / SPECI)"]
        E["Open-Meteo Ensembles + AI Shadow"]
        MOS["NOAA NBM / NWS & DWD MOSMIX"]
    end

    subgraph Backend["Backend · Python 3.11 + FastAPI"]
        D["Discovery & Quarantine"]
        P["Hybrid Phys+AI EMOS, Nowcast & ML MOS"]
        S["Two-Phase Maker Strategy & Risk Guardrails"]
        EX["PaperExecutor (Executor Seam)"]
        AR["Parquet Archive & Experiment Replay"]
        DB[("SQLite State DB (14 tables)")]
    end

    subgraph Interfaces["Интерфейсы оператора"]
        UI["Pro Web Terminal (Next.js + /ws/stream)"]
        TG["Low-Noise Telegram Radar"]
    end

    G --> D
    M --> D
    D --> P
    E --> P
    MOS --> P

    C --> S
    C --> EX
    M --> S

    P --> S --> EX --> DB
    D --> DB

    C --> AR
    M --> AR
    E --> AR
    AR --> DB

    DB --> UI
    AR --> UI
    EX --> TG
    D --> TG
```

## Аналитические и инженерные артефакты

| Артефакт | Назначение |
|---|---|
| [docs/README.md](docs/README.md) | Единый портал документации и карта артефактов Системного Аналитика |
| [docs/requirements/SRS.md](docs/requirements/SRS.md) | Системные требования: **FR-01..FR-12**, измеримые **NFR-01..NFR-08** и **Матрица трассируемости (RTM)** |
| [docs/architecture/data-model.md](docs/architecture/data-model.md) | Полная **ER-диаграмма** 14 таблиц `SQLite`, словарь сущностей и стратегия `OLTP vs OLAP (Parquet)` |
| [docs/architecture/integrations.md](docs/architecture/integrations.md) | Матрица 6 внешних интеграций (SLA, квоты, fallback) и контракт WebSocket `/ws/stream` |
| [docs/api/openapi.yaml](docs/api/openapi.yaml) | Актуальная спецификация **OpenAPI 3.x** (автогенерация из FastAPI через `scripts/export_openapi.py`) |
| [docs/architecture/flows-and-states.md](docs/architecture/flows-and-states.md) | **State Machines** (`Weather Event`, `Maker Order & Position`) и **Sequence Diagrams** ключевых сценариев |
| [GLOSSARY.md](GLOSSARY.md) | Единый доменный глоссарий (Ubiquitous Language): термины погоды, ордербука, риска и версионирования |
| [docs/adr/](docs/adr/) | 5 стандартизированных Architecture Decision Records ([0001](docs/adr/0001-pure-metar-station-scope.md), [0002](docs/adr/0002-hybrid-mos-ensemble-plus-quantile-ml.md), [0003](docs/adr/0003-two-phase-maker-paper-engine-and-executor-seam.md), [0004](docs/adr/0004-split-fastapi-backend-and-nextjs-terminal.md), [0005](docs/adr/0005-zero-dollar-mos-feeds-and-honest-init-time.md)) |
| [docs/architecture/runtime-wiring.md](docs/architecture/runtime-wiring.md) | Карта сервисов, фоновых воркеров, `app.state` и HTTP/WebSocket-роутеров |
| [docs/experiments/README.md](docs/experiments/README.md) | Журнал гипотез и сравнений `Experiment Replay` (метрики до/после по версиям моделей) |
| [CODING_STANDARDS.md](CODING_STANDARDS.md) | Стандарты разработки и автоматические архитектурные guardrails (`test_09_architecture_guardrails.py`) |

## Модули проекта

- **Backend (`backend/src/weather_quant/`, Python 3.11 + FastAPI)**:
  - **Discovery & METAR (`discovery/`, `metar/`)**: фильтрация рынков по строгому правилу `Routine METAR` (с отбрасыванием `SPECI` и разбором десятых долей `Remark Tenths`), точные координаты и высота ВПП `Station`, карантин неоднозначных контрактов.
  - **Hybrid Probability & MOS (`probability/`, `ml/`, `feeds/`):** гибридный физико-AI `Student-t` EMOS (`emos-phys-ai-v4.6`) + 50/50 `AIFS` + 3-слойное ядро (~120 траекторий `ECMWF` + `GFS` + `ICON`, `Station Bias`, `Censored-Max` по `Routine METAR`, калиброванный intraday nowcast, операционные MOS-якоря `NBM`/`NWS`/`MOSMIX`) и квантильные ML-модели (`LightGBM`) без утечек во времени.
  - **Pure Maker Strategy & PaperExecutor (`strategy/`, `clob/`):** двухфазный жизненный цикл (`Premarket Entry` и `Intraday Repricing`) на базе `kelly-multi-strict-v6.3.3` (Pure `Post-Only` Maker с `0%` комиссии, OOS-селективность по станциям, ранжирование по `ROI`, авто-отмена устаревших `SELL`-заявок при восстановлении эджа или `ZEROED`), `0.2x` Fractional Kelly, лимиты `$5 / Bucket`, `$8 / City Exposure`, `40%` `Intraday Cash Reserve`, трекинг `Maker CLV 30m`.
  - **Event-Driven 24/7 Runtime & Parquet Replay (`api/runtime.py`, `archive/`, `replay/`, `replays/`):** 20-секундный поллер `METAR/SPECI`, коалесцированные WebSocket-реакции `CLOB` с приоритетом фоновых циклов, авто-компакция `Parquet`, индексы `SQLite`, потоковый чанковый `Experiment Replay` (без загрузки миллионов стаканов в RAM целиком) и параллельный CLI-раннер `replays/run_batch.py`.
  - **Low-Noise Telegram Radar (`telegram/radar_bot.py`, `api/routes_telegram.py`)**: дедуплицированные карточки на значимые переходы (`Edge >= 5¢`, исполнения и ранние выходы `PaperExecutor`, резкие сдвиги `Routine METAR`, дневной отчёт PnL и `CLV`) + команды `/status`, `/positions`, `/pause`, `/resume`.
- **Frontend (`frontend/`, Next.js + React)**:
  - Тёмный торговый терминал: портфельная шапка с фильтрацией по `Model Version` и `Strategy Version`, мульти-городской Screener по `Edge` с фильтром по датам расчёта, 11-`Bucket` City X-Ray с глубиной `CLOB` и интерактивным фан-графиком `Ensemble Distribution` + `Routine METAR`, таблица сравнения `Experiment Replay`.

## Быстрый запуск на Windows в 1 клик

1. (Опционально) скопируйте `.env.example` в `.env` и заполните ключи:
   ```powershell
   Copy-Item .env.example .env
   ```
   Если `TELEGRAM_BOT_TOKEN` и `TELEGRAM_CHAT_ID` не заданы, движок и терминал запускаются штатно, а Telegram-радар автоматически работает в безопасном отключённом режиме (`enabled: false`).

2. Запустите систему двойным кликом по [`start-terminal.bat`](start-terminal.bat) или через PowerShell:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start-all.ps1
   ```

Скрипт `scripts/start-all.ps1`:
- загрузит переменные из `.env` (если файл создан);
- выставит `PYTHONPATH=backend\src`;
- автоматически создаст `.venv` и установит зависимости `frontend/node_modules`, только если они отсутствуют;
- запустит FastAPI backend (`http://127.0.0.1:8000`) и Next.js терминал (`http://localhost:3000`) в отдельных окнах;
- дождётся ответа `/api/health` и откроет `http://localhost:3000` в браузере.

### Основные адреса

- **Pro Web Terminal**: `http://localhost:3000`
- **FastAPI Swagger UI**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/api/health`
- **Telegram Radar Status**: `http://127.0.0.1:8000/api/telegram/status`

## Настройка Telegram-радара

1. Создайте бота у `@BotFather` в Telegram и получите `TELEGRAM_BOT_TOKEN`.
2. Узнайте ваш `TELEGRAM_CHAT_ID` и пропишите оба значения в `.env` (файл `.env` исключён из git через `.gitignore`).
3. После старта проверьте статус и тестовую карточку через REST API:
   - `GET http://127.0.0.1:8000/api/telegram/status`
   - `POST http://127.0.0.1:8000/api/telegram/test-card`
   - `POST http://127.0.0.1:8000/api/telegram/command` с телом `{"command": "/status"}`

Поддерживаемые команды оператора в Telegram:
- `/status` — баланс, `Intraday Cash Reserve`, здоровье фидов, статус паузы, активные `Model Version` и `Strategy Version`.
- `/positions` — открытые `Bucket`-позиции и активные `Maker Order` заявки по городам.
- `/pause` / `/resume` — безопасная остановка или возобновление новых входов (фаза защиты риска остаётся активной).

## Запуск сравнений Experiment Replay

1. В веб-терминале (`http://localhost:3000`) откройте вкладку **Experiment Lab**, выберите `Model Version`, `Strategy Version` и диапазон дат, затем запустите симуляцию и сравните `Brier Score`, средний `Closing Line Value (CLV)`, fill rate, число сделок, max drawdown и чистый PnL.
2. Либо используйте REST API напрямую:
   - Запуск: `POST http://127.0.0.1:8000/api/replay/run`
   - История прогонов: `GET http://127.0.0.1:8000/api/replay/runs`
   - Промоут победителя: `POST http://127.0.0.1:8000/api/replay/promote`

## Проверки, pre-commit, безопасность и CI

Единая проверка всего проекта (бэкенд-тесты + архитектурные и security-предохранители, проверка типов TypeScript и тесты фронтенда):
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\check.ps1
```

Установить локальный Git `pre-commit` хук (запускает `scripts\check.ps1` автоматически перед каждым коммитом):
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-git-hooks.ps1
```

При запуске через `start-terminal.bat` живые логи обоих серверов пишутся в `logs\backend.log` и `logs\frontend.log` (папка `logs/` игнорируется git). На GitHub настроен workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

### Защита секретов и безопасность

- Файл `.gitignore` исключает `.env`, `.env.*` (кроме `.env.example`), `.venv/`, `node_modules/`, `.next/`, `*.tsbuildinfo`, локальные базы `data/*.db*`, модели `data/models/` и архивы `data/*.parquet`.
- Тест `test_no_tracked_secrets_or_private_keys` в [`backend/tests/test_09_architecture_guardrails.py`](backend/tests/test_09_architecture_guardrails.py) автоматически проверяет все отслеживаемые Git-файлы на случайное попадание `.env`, приватных ключей и токенов на каждом pre-commit и в GitHub CI.
- На GitHub рекомендуется дополнительно включить **Settings → Code security → Secret scanning & Push protection**.
