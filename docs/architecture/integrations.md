# Спецификация интеграций и API-контрактов

Документ описывает внешние системные интеграции (протоколы, форматы, квоты, обработку сбоев и стратегии деградации), внутренние REST API контракты (с экспортируемой OpenAPI-спецификацией) и протокол реального времени WebSocket.

---

## 1. Реестр внешних интеграций (External Systems Matrix)

Все внешние вызовы выполняются исключительно через документированные публичные API без обхода гео-ограничений и без хранения секретов в коде.

| Система / Провайдер | Назначение | Протокол и формат | Частота / Триггер | Ограничения и SLA | Обработка ошибок и Fallback |
|---|---|---|---|---|---|
| **Polymarket Gamma API** (`gamma-api.polymarket.com`) | Обнаружение активных дневных температурных `Weather Event`, метаданных и правил расчёта | HTTPS REST / JSON | Периодический цикл discovery + ручной `POST /api/stations/sync` | Публичный read-only API | Невалидные/не-METAR контракты переводятся в `quarantined_events`; при сетевом сбое используются кэшированные события из SQLite |
| **Polymarket CLOB** (`wss://ws-subscriptions-clob.polymarket.com/ws/market` + REST) | Стриминг top-5 стакана Bid/Ask (`CLOB`), проверка ликвидности и симуляция исполнения `Maker Order` | WebSocket + HTTPS REST / JSON | Непрерывный поток + heartbeat `PING` каждые `10 с` | Зависимость от стабильности WS-соединения | Авто-переподключение с backoff; отслеживание возраста снимка (`stale_feed_seconds`): при устаревании фида новые входы блокируются риск-фильтром |
| **AviationWeather.gov / Iowa State Mesonet (IEM)** | Получение официальных авиационных сводок `Routine METAR` (live и архивных `report_type=3`) и отсечение `SPECI` | HTTPS REST / Raw METAR & JSON | Каждые ~`20 с` (live poller) и пакетно для ML-обучения | Публичные метеосервисы (NOAA/IEM) | Идемпотентная дедупликация в SQLite (`UNIQUE`); внеплановые `SPECI` не попадают в расчётные максимумы, а инициируют защитную отмену пассивных заявок |
| **Open-Meteo APIs** (`ensemble-api`, `historical-forecast-api`, `previous-runs-api`) | ~120 траекторий физических ансамблей (`ECMWF`, `GFS`, `ICON`) и архивные прогнозы по координатам ВПП `Station` | HTTPS REST / JSON | По расписанию циклов NWP + кэширование в `ParquetArchiveStore` | Дневные/минутные квоты запросов (rate limits) | Оптимизация квот, кэширование и shadow-архивация; учёт эмпирической `p95`-задержки публикации для исключения lookahead bias (`ADR-0005`) |
| **Операционные MOS-фиды** (DWD `MOSMIX_L`, NOAA `NBM` / `LAMP`, `api.weather.gov`) | Нулевые по стоимости ($0) операционные MOS-якоря для калибровки хвостов распределения | HTTPS / KMZ (XML), ASCII Bulletins, GeoJSON | По циклам обновления провайдеров | Опциональные источники (разные регионы покрытия) | Graceful degradation: при недоступности MOS-якоря модель продолжает работу на базовом 3-слойном ансамбле без остановки цикла |
| **Telegram Bot API** (`api.telegram.org`) | Низкошумные алерты оператору (`Edge`, исполнения, сдвиги `METAR`, дневной отчёт) и приём команд `/status`, `/positions`, `/pause`, `/resume` | HTTPS REST / JSON (async `httpx`) | Event-driven (дедупликация по переходам состояния) | Лимиты на частоту сообщений Telegram | Если `TELEGRAM_BOT_TOKEN` не задан — безопасный режим `enabled: false` (no-op); сбой отправки алерта логируется и не блокирует торговый контур |

---

## 2. Внутренние REST API контракты (OpenAPI 3.x)

Полная машиночитаемая спецификация REST API автоматически генерируется из Pydantic-схем и роутеров FastAPI:
- **OpenAPI-спецификация:** [`docs/api/openapi.yaml`](../api/openapi.yaml)
- **Интерактивный Swagger UI (локально):** `http://127.0.0.1:8000/docs`
- **Скрипт актуализации контракта:** `scripts/export_openapi.py`

### Карта доменных групп эндпоинтов

| Доменный роутер | Префикс / Ключевые эндпоинты | Назначение |
|---|---|---|
| **Health & Stream** (`app.py`) | `GET /api/health`, `WS /ws/stream` | Проверка работоспособности сервисов и поток обновлений терминала |
| **Stations & Discovery** (`routes_stations.py`) | `GET /api/stations`, `POST /api/stations/sync`, `GET /api/quarantined` | Список активных ICAO-станций, принудительный синк, реестр карантина |
| **CLOB & Archive** (`routes_clob.py`) | `GET /api/clob/books`, `POST /api/clob/books/ingest`, `GET /api/clob/events/{event_id}`, `GET /api/clob/archive/health` | Состояние стаканов, приём снимков, здоровье партиций `ParquetArchiveStore` |
| **Probability Engine** (`routes_probability.py`) | `GET /api/probability/events`, `GET /api/probability/events/{event_id}`, `POST /api/probability/recompute` | Распределение `Fair Probability` по `Bucket`, принудительный пересчёт |
| **ML MOS & Drift** (`routes_ml.py`) | `GET /api/ml/versions`, `GET /api/ml/covered-stations`, `GET /api/ml/benchmarks`, `POST /api/ml/train`, `GET /api/ml/drift` | Реестр `Model Version`, запуск leak-free обучения, мониторинг дрейфа |
| **Strategy, Risk & Paper Execution** (`routes_strategy.py`) | `GET /api/strategy/portfolio`, `/state`, `/orders`, `/fills`, `/positions`, `/signals`, `/audit`, `/clv`, `POST /api/strategy/pause`, `/resume`, `/tick` | Мониторинг портфеля в разрезе `(model_version, strategy_version)`, журнал аудита решений, управление паузой |
| **Experiment Replay & Terminal** (`routes_replay.py`) | `POST /api/replay/run`, `GET /api/replay/runs`, `/status`, `POST /api/replay/promote`, `/calibration-audit`, `/compare-exit-modes`, `GET /api/terminal/snapshot` | Запуск детерминированных симуляций, аудит калибровки, безопасный промоут победителя, агрегированный снапшот UI |
| **Telegram Radar** (`routes_telegram.py`) | `GET /api/telegram/status`, `POST /api/telegram/test-card`, `POST /api/telegram/command` | Диагностика бота, отправка тестовой карточки, эмуляция/обработка команд оператора |

---

## 3. Контракт реального времени: WebSocket `/ws/stream`

Веб-терминал (`Next.js`) подключается к `ws://127.0.0.1:8000/ws/stream` для получения событий без агрессивного polling:

| Тип события | Триггер генерации | Регулирование частоты (Throttling) | Назначение на стороне UI |
|---|---|---|---|
| **Полный снимок состояния (`broadcast_state`)** | Завершение цикла `radar_service.sync_once()` или полного прохода `AutonomousRuntime.run_cycle()` | По завершению цикла (~20 с или по новому `METAR`) | Обновление списка активных `Weather Event`, последних `Routine METAR` и сводки Screener |
| **Живой тик стакана (`broadcast_live_tick`)** | Поступление нового снимка `CLOB` или пересчёт стратегии на тике | Коалесцированный throttle (`min_interval_seconds = 1.0–2.0 с`) | Мягкий рефреш глубины `CLOB`, `Edge` и статусов активных `Maker Order` без перегрузки браузера |

---

## 4. Сквозные правила интеграционной безопасности и надёжности

1. **Единицы измерения на границе API:** все температуры внутри бэкенда хранятся в `°C`, а в ответах REST/WS DTO переводятся в единицы конкретного события (`°C` или `°F`) через `to_event_unit(..., event.unit)`.
2. **Неблокирующий I/O:** все внешние интеграции работают на асинхронных клиентах (`httpx.AsyncClient`, `websockets`); тяжёлые операции (`Parquet`, `LightGBM`, `Experiment Replay`) изолированы через `asyncio.to_thread`.
3. **Идемпотентность:** повторная доставка сводок `METAR` и дублирующиеся переходы Telegram-оповещений подавляются на уровне БД и дедупликатора состояния.
