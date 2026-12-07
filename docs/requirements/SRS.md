# Software Requirements Specification (SRS)

**Проект:** Polymarket Daily Weather Quant Engine & Pro Terminal  
**Тип системы:** Event-Driven Decision, Risk Management & Order Execution Simulation Platform  
**Версия документа:** 1.0  
**Связанные документы:** [GLOSSARY.md](../../GLOSSARY.md) · [Data Model](../architecture/data-model.md) · [Integrations & API](../architecture/integrations.md) · [Flows & States](../architecture/flows-and-states.md) · [ADRs](../adr/)

---

## 1. Бизнес-контекст и цели системы

### 1.1 Проблема
Дневные температурные рынки Polymarket (`Weather Event`, состоящие из взаимоисключающих `Bucket`-контрактов) рассчитываются строго по официальным авиационным сводкам `Routine METAR` конкретных аэропортов (`Station` ICAO). Ручное управление капиталом в режиме 24/7 по часовым поясам Азии, Европы и Америки невозможно без автоматизации:
- сопоставления правил расчёта контракта (ICAO-станция, полярность Highest/Lowest, `Remark Tenths`, комиссии `weather_fees`);
- объединения метеоансамблей (~120 траекторий) и оперативных сенсоров `Routine METAR`;
- контроля микроструктуры стакана (`CLOB`) и жёстких риск-лимитов;
- воспроизводимой валидации изменений до вывода в боевой контур (`Experiment Replay`).

### 1.2 Стейкхолдеры и роли
| Роль | Цель в системе | Точки взаимодействия |
|---|---|---|
| **Оператор / Квантовый аналитик** | Мониторинг портфеля, анализ расхождений (`Edge`), сравнение версий моделей и стратегий, управление паузой/промоутом | Web Terminal (`Next.js`), Telegram Radar (`/status`, `/positions`, `/pause`, `/resume`) |
| **Исследователь (R&D)** | Обучение и валидация `Model Version` и `Strategy Version` без утечек во времени | REST API (`/api/ml/*`, `/api/replay/*`), `replays/run_batch.py`, Parquet Archive |
| **Автономный контур (`AutonomousRuntime`)** | Непрерывный 24/7 сбор данных, расчёт вероятностей, риск-контроль и симуляция исполнения | Фоновые `asyncio`-воркеры, `PaperExecutor`, SQLite + Parquet |

### 1.3 Границы системы (Scope & Out of Scope)
- **Входит в Scope (V1+):** рынки Polymarket с расчётом строго по ICAO `Routine METAR`; публичные санкционированные API; симуляция исполнения (`PaperExecutor`) за чистым интерфейсом `Executor`; 24/7 архивация и детерминированный `Experiment Replay`; веб-терминал и Telegram-радар.
- **Исключено (Out of Scope):** рынки с расчётом по не-METAR обсерваториям (например, Hong Kong Observatory); любой обход гео-ограничений или недокументированные API; реальная отправка подписанных ордеров с приватными ключами в публичном репозитории; не-погодные категории Polymarket.

---

## 2. Функциональные требования (Functional Requirements)

| ID | Домен | Требование | Ключевые бизнес-правила и инварианты |
|---|---|---|---|
| **FR-01** | Discovery & Quarantine | Система должна непрерывно обнаруживать активные дневные температурные `Weather Event` через Gamma API и извлекать структурированные параметры контракта. | Извлекаются 4-буквенный ICAO-код `Station`, координаты/высота ВПП, локальная дата расчёта, полярность (`HIGHEST`/`LOWEST`), границы `Bucket`, флаг `Remark Tenths` и параметры `weather_fees`. Неоднозначные или не-METAR рынки автоматически переводятся в `quarantined_events` с `reason_code`. |
| **FR-02** | METAR/SPECI Ingestion | Система должна опрашивать авиационные сводки каждые ~20 секунд (live) и сохранять квалифицируемые наблюдения. | Принимаются только плановые сводки `Routine METAR` (включая десятые доли из секции `RMK T-group`). Внеплановые сводки `SPECI` **никогда** не попадают в расчётный максимум/минимум, но используются как защитный триггер отмены активных ордеров. |
| **FR-03** | CLOB Orderbook Stream & Archive | Система должна поддерживать WebSocket-подписку на стаканы `CLOB` (top-5 Bid/Ask) и архивировать все потоки данных. | Поддержание keepalive (`PING` каждые 10 с), отслеживание устаревания фида (`stale_feed_seconds`), запись снимков стакана, METAR и ансамблей в партиционированный `ParquetArchiveStore` с метками `ingested_at_utc` и авто-компакцией. |
| **FR-04** | Hybrid Probability Engine | Система должна рассчитывать калиброванное распределение `Fair Probability` по всем `Bucket` события. | Сумма вероятностей по `Weather Event` нормализуется к `1.00`. Используется 3-слойное ядро (~120 траекторий `ECMWF` + `GFS` + `ICON`, 30–45-дневный `Station Bias`, `Censored-Max` по intraday `Routine METAR`), EMOS (`Student-t`), операционные MOS-якоря (`DWD MOSMIX`, `NOAA NBM/NWS`) и квантильный ML (`LightGBM`). Невозможные по уже зафиксированному METAR `Bucket`-исходы обнуляются (`is_impossible = 1`). |
| **FR-05** | Leak-Free ML Training & Drift | Система должна поддерживать обучение и аудит версий ML MOS строго без утечек из будущего. | Признаки формируются только из архивных прогнозов и наблюдений с `timestamp < decision_time`, с хронологическим разбиением (`train_end < val_start < test_start`). Каждая модель фиксируется в `model_versions` с `feature_schema_hash`, окном обучения, `Brier Score` и `Pinball Loss`. |
| **FR-06** | Two-Phase Strategy Engine | Система должна оценивать сигналы в двух фазах: `Premarket Entry` и `Intraday Repricing`. | Базовый вход — пассивные `Post-Only` `Maker Order` (`0%` комиссии) при превышении порога `Edge`. В фазе `Intraday Repricing` при приходе нового `Routine METAR` система фиксирует прибыль при схождении цены или сокращает экспозицию при расхождении сенсора с прогнозом. |
| **FR-07** | Risk Guardrails & Position Sizing | Система должна принудительно ограничивать риск до выставления каждого ордера. | `0.2x` Fractional Kelly; лимит на один `Bucket` (`$5`), лимит `City Exposure` на один `Weather Event` (`$8` на `$100` банкролла), защищённый `Intraday Cash Reserve` (`40%`), проверка минимальной ликвидности top-of-book, блокировка новых входов при stale-фиде, `operator_paused` или перед окном settlement cutoff. Все решения и причины логируются в `strategy_audit_log`. |
| **FR-08** | Realistic Paper Execution & CLV | Система должна симулировать исполнение заявок через `PaperExecutor` и считать качество входов (`CLV`). | Пассивный `Maker Order` исполняется **только** при касании (touch) или пробитии (trade-through) цены встречной стороной стакана. После каждого исполнения рассчитывается `Closing Line Value (CLV)` на заданных горизонтах (`clv_snapshots`). |
| **FR-09** | Version Attribution & Auditability | Система должна обеспечивать полную раздельную атрибуцию метрик по версиям моделей и стратегий. | Все операционные сущности (`predictions`, `signals`, `orders`, `fills`, `positions`, `clv_snapshots`, `strategy_audit_log`) содержат внешние ключи `(model_version, strategy_version)`. Смена активной версии не перезаписывает и не смешивает исторические записи. |
| **FR-10** | Deterministic Experiment Replay & Promote | Система должна воспроизводить работу любой пары `(Model Version, Strategy Version)` по архивам `Parquet` и позволять безопасно промоутить победителя. | Повторный прогон на одном датасете и версии с `VirtualClock` даёт детерминированный результат. Вычисляются `Brier Score`, `Avg CLV`, `Fill Rate`, `Trade Count`, `Max Drawdown`, `Net PnL`. `POST /api/replay/promote` переключает активную версию с сохранением истории. |
| **FR-11** | Low-Noise Telegram Radar | Система должна уведомлять оператора о значимых переходах и принимать команды управления. | Дедупликация карточек (высокий `Edge`, исполнения, резкие сдвиги `Routine METAR`, дневной отчёт). Поддержка команд `/status`, `/positions`, `/pause`, `/resume`. При отсутствии токена — безопасный режим `enabled: false`. |
| **FR-12** | Pro Web Terminal | Система должна предоставлять веб-интерфейс в реальном времени для мониторинга и экспериментов. | Портфельная шапка с фильтрацией по версиям, Screener городов по `Edge`, 11-`Bucket` City X-Ray (глубина `CLOB`, `Fair Probability`, фан-график ансамбля + `Routine METAR`, аудит решений), вкладка Experiment Lab. Конвертация температур на границе UI (`°C` / `°F`) в единицы события. |

---

## 3. Нефункциональные требования (Non-Functional Requirements)

| ID | Категория | Требование и целевой показатель | Механизм обеспечения в архитектуре |
|---|---|---|---|
| **NFR-01** | Производительность (Non-Blocking Hot Path) | Живой цикл обработки стакана `CLOB` и `WebSocket`-рассылки не должен блокироваться тяжёлыми операциями (ML-обучение, Replay, дисковый I/O `Parquet`). | Полностью асинхронный `FastAPI` (`httpx`, `websockets`, `aiosqlite`); вынос CPU/Disk-bound задач (`LightGBM`, `Parquet` чтение/запись, `Experiment Replay`) в пул потоков через `asyncio.to_thread`. |
| **NFR-02** | Память и масштабируемость Replay | Прогон `Experiment Replay` по многодневным архивам стаканов (миллионы строк) не должен приводить к OOM. | Потоковое чанковое чтение партиционированных `Parquet`-файлов + периодическая авто-компакция партиций (`ParquetArchiveStore`). |
| **NFR-03** | Временная целостность (Temporal Integrity) | Нулевая утечка будущих данных (`0` lookahead leaks) в ML-обучении и `Experiment Replay`. | Жёсткий инвариант `timestamp < decision_time`, хронологические сплиты, учёт `p95` задержки публикации NWP-моделей (`ADR-0005`), автоматические тесты на нарушение временной границы. |
| **NFR-04** | Детерминизм и воспроизводимость | Повторный запуск `Experiment Replay` с одинаковыми входными параметрами должен выдавать идентичные метрики. | Абстракция `Clock` (`SystemClock` в live vs `VirtualClock` в тестах/replay), иммутабельные `model_versions` и `strategy_versions`. |
| **NFR-05** | Отказоустойчивость и деградация (Graceful Degradation) | Отказ второстепенного внешнего сервиса не должен останавливать ядро системы или приводить к ошибочным сделкам. | Пауза новых входов при stale-фидах; перевод невалидных рынков в `quarantined_events`; no-op режим Telegram без токена; опциональные MOS-якоря с fallback на базовый ансамбль. |
| **NFR-06** | Консистентность единиц и версий | Исключение ошибок смешения `°C`/`°F` и смешения портфелей разных версий. | Внутреннее хранение строго в `°C`, конвертация на границе DTO (`to_event_unit`); все запросы портфеля/экспозиции/PnL фильтруются по `(model_version, strategy_version)`. |
| **NFR-07** | Безопасность и комплаенс | Нулевое попадание секретов/ключей в Git; строго санкционированные публичные API без обхода гео-ограничений. | `.gitignore` для `.env`, БД и архивов; автоматический guardrail-тест `test_no_tracked_secrets_or_private_keys` в `pre-commit` и GitHub Actions CI; режим `PaperExecutor`. |
| **NFR-08** | Поддерживаемость и архитектурная чистота | Чёткое разделение слоёв (тонкие роутеры, глубокие доменные модули, инверсия зависимостей). | Автоматические архитектурные тесты (`test_09_architecture_guardrails.py`), `CODING_STANDARDS.md`, единая команда проверки `scripts/check.ps1`. |

---

## 4. Матрица трассируемости требований (Requirements Traceability Matrix — RTM)

| ID | Название | Модули реализации (`backend/src/weather_quant/` & `frontend/`) | API / Интерфейсы | Автоматическая верификация |
|---|---|---|---|---|
| **FR-01** | Discovery & Quarantine | `discovery/`, `storage/database.py` | `GET /api/stations`, `POST /api/stations/sync`, `GET /api/quarantined` | `test_01_station_metar_skeleton.py`, `test_08_review_regressions.py` |
| **FR-02** | METAR/SPECI Ingestion | `metar/`, `api/service.py` | `GET /api/stations`, `/ws/stream` | `test_01_station_metar_skeleton.py`, `test_17_data_pipeline_integrity.py` |
| **FR-03** | CLOB Stream & Parquet Archive | `clob/`, `archive/parquet_store.py` | `GET /api/clob/books`, `GET /api/clob/archive/health` | `test_02_clob_and_parquet.py`, `test_16_archive_compaction_and_hygiene.py` |
| **FR-04** | Hybrid Probability Engine | `probability/`, `feeds/` | `GET /api/probability/events`, `POST /api/probability/recompute` | `test_03_ensemble_probability.py`, `test_10_phase_a_quantization_and_censored_max.py`, `test_16_student_t_emos_v2.py`, `test_19_emos_phys_ai_v4.py` |
| **FR-05** | Leak-Free ML Training & Drift | `ml/` | `GET /api/ml/versions`, `POST /api/ml/train`, `GET /api/ml/drift` | `test_04_quantile_ml_mos.py`, `test_12_phase_c_residual_mos_and_drift.py` |
| **FR-06** | Two-Phase Strategy Engine | `strategy/engine.py` | `GET /api/strategy/signals`, `POST /api/strategy/tick` | `test_05_strategy_and_paper_executor.py`, `test_13_phase_d_multi_kelly_guards_and_strict_paper.py`, `test_22_v6_1_2_strategy_guards.py` |
| **FR-07** | Risk Guardrails & Audit | `strategy/engine.py` | `GET /api/strategy/portfolio`, `GET /api/strategy/audit`, `POST /api/strategy/pause` | `test_05_strategy_and_paper_executor.py`, `test_19_tier0_prod_fixes.py`, `test_25_p2_v6_2_strategy.py` |
| **FR-08** | Paper Execution & CLV | `strategy/paper_executor.py` | `GET /api/strategy/orders`, `GET /api/strategy/fills`, `GET /api/strategy/clv` | `test_05_strategy_and_paper_executor.py`, `test_23_replay_eval_accuracy_fixes.py` |
| **FR-09** | Version Attribution | `storage/database.py`, `strategy/engine.py` | Параметры `model_version`, `strategy_version` во всех GET-эндпоинтах | `test_06_experiment_replay.py`, `test_08_review_regressions.py` |
| **FR-10** | Experiment Replay & Promote | `replay/runner.py`, `api/routes_replay.py` | `POST /api/replay/run`, `GET /api/replay/runs`, `POST /api/replay/promote` | `test_06_experiment_replay.py`, `test_15_two_contour_replay_metrics.py`, `test_27_fast_and_brain_only_replay.py` |
| **FR-11** | Low-Noise Telegram Radar | `telegram/radar_bot.py`, `api/routes_telegram.py` | `GET /api/telegram/status`, `POST /api/telegram/command` | `test_07_telegram_radar.py` |
| **FR-12** | Pro Web Terminal | `frontend/src/` | `GET /api/terminal/snapshot`, `/ws/stream` | `frontend` Vitest suite (`21` test files) + `tsc --noEmit` |
| **NFR-01..08** | Quality, Security, Architecture | `api/runtime.py`, `api/app.py`, `.github/workflows/ci.yml` | `GET /api/health` | `test_09_architecture_guardrails.py`, `scripts/check.ps1` |
