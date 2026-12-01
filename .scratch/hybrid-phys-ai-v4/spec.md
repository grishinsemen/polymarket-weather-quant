# Feature Spec: Hybrid Phys + AI + Autonomous Nowcast (`emos-phys-ai-v4`)

## Контекст и цель
Перевод вероятностного движка с медленной глобальной тройки Open-Meteo (`ECMWF IFS / GFS / ICON`) на двухсемейную гибридную архитектуру **`emos-phys-ai-v4`** («Физика High-Res + MOS/NBP» + «AI-ансамбли `ECMWF AIFS` / `NOAA AIGEFS`») с бесшовным автономным переходом `Premarket → Intraday Nowcast` и двухмоторным исполнением (`BUY NO` ядро + `Event-Driven BUY YES Taker` снайпер после `ΔLL > 0`).

**Полная архитектурная спецификация:** [docs/architecture/hybrid-phys-ai-nowcast-v4.md](../../docs/architecture/hybrid-phys-ai-nowcast-v4.md)

## Точка отсчёта (`2026-12-01`)
- Активная связка: `emos-student-t-v2` + `kelly-multi-strict-v6.1.1`.
- 7-дневный Replay (`exp-51923b3a1f92`): `Net PnL = +$7.80`, `Sharpe = +3.73`, `Max DD = 22.39%`, `Maker CLV 30m = +0.0¢`, `TakerDrift 30m = +0.7¢`, но `Premarket ΔLL = -0.167` (а перед `00:00` на `n=129`: `-0.339 ± 0.054`, хвост `1–5%`: модель `2.45%` vs факт `5.08%`).
- Предварительные фиксы от `2026-12-01` уже в `main` (`144` backend + `20` frontend tests passed): 5 аэропортовых MOSMIX ID (`EGLC -> P0478`, `RKSI -> 47113`, `SBGR -> 83779`, `UUEE -> 27613`, `NZWN -> 93436`), единое округление Polymarket `round_half_up` и парсер `METAR COR` / `RMK`-фолбэк.

## Тикеты по порядку реализации
1. [`01-shadow-ingest-ai-and-highres-models.md`](./issues/01-shadow-ingest-ai-and-highres-models.md) (`ready-for-agent`) — тихий shadow-сбор `ecmwf_aifs025`, `ncep_aigefs025` и региональных high-res моделей в архив `ensemble.metadata`.
2. [`02-mos-anchor-ablation-dec-3-5.md`](./issues/02-mos-anchor-ablation-dec-3-5.md) (`ready-for-human`) — плановая абляция MOS-якорей `03–05.12` с очищенными ID.
3. [`03-nbm-s3-quantiles-and-lamp-us.md`](./issues/03-nbm-s3-quantiles-and-lamp-us.md) (`ready-for-agent`, blocked by `02`) — парсинг `TXN/XND/TSD` + `NBP (P05..P95)` + `LAMP (LAV)` с AWS S3 / IEM.
4. [`04-emos-phys-ai-v4-benchmark-and-tail-calibration.md`](./issues/04-emos-phys-ai-v4-benchmark-and-tail-calibration.md) (`ready-for-agent`, blocked by `01, 02`) — честный бэктест и калибровка `emos-phys-ai-v4` (межсемейная дисперсия + хвосты `1–25%`).
5. [`05-autonomous-intraday-nowcast-upgrade.md`](./issues/05-autonomous-intraday-nowcast-upgrade.md) (`ready-for-agent`, blocked by `04`) — апгрейд intraday-режима (`dT/dt`, облачность/ветер METAR, `HRRR 15m`) с плавным Kalman-переходом.
6. [`06-two-motor-execution-and-inventory-skew.md`](./issues/06-two-motor-execution-and-inventory-skew.md) (`ready-for-human`, blocked by `04, 05`) — включение `BUY YES` Taker-снайпера, inventory skew и (опционально) прямого S3 `.idx` HRRR-фетчера.
