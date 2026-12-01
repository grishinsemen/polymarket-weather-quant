# Issue 03: Парсинг `NBM NBS (TXN/XND/TSD)`, квантилей `NBP (P05..P95)` и `LAMP (LAV)` для США

Status: ready-for-agent
Blocked by: 02

## Цель
Усилить американский станционный MOS-слой (без тяжёлых GRIB2-зависимостей типа `cfgrib`/`eccodes`), используя публичные текстовые бюллетени NOAA на открытом AWS S3 (`https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.{YYYYMMDD}/{CC}/text/`) и резервно IEM MOS API (`mesonet.agron.iastate.edu/api/1/mos.json`).

## Проблемы текущей реализации (`backend/src/weather_quant/feeds/noaa_text.py`)
1. `nomads.ncep.noaa.gov` периодически отдаёт `403 Forbidden` и хранит только ~1–2 дня, тогда как `noaa-nbm-grib2-pds.s3.amazonaws.com` отдал `HTTP 206` и хранит историю.
2. `NoaaTextMosClient` ставит `uncertainty_c=None`, игнорируя `TXN`, `XND`, `TSD` (стандартное отклонение температуры от NOAA).
3. Отсутствует парсинг вероятностного бюллетеня **`blend_nbptx.t{CC}z` (`NBP`)** с официальными процентилями **`P05, P10, P25, P50, P75, P90, P95`** и часового intraday-бюллетеня **`LAMP (LAV)`**.

## Задачи
- Добавить S3-источник (`noaa-nbm-grib2-pds`) как primary/fallback в `noaa_text.py` с учётом publication latency.
- Извлекать `TXN` и `XND`/`TSD` -> заполнять `uncertainty_c` (для обратной дисперсии аналогично `E_TTT` в MOSMIX).
- Добавить парсер `blend_nbptx` (`P05..P95` по станциям `K*`/`P*`) для прямой калибровки хвостов `P(YES) < 25%` на US-рынках.
- Добавить лёгкий часовой `LAMP (LAV)` клиент (`fetch_lamp_lav`) для intraday-корректировок в США.
- Покрыть парсеры реальными текстовыми фикстурами и прогнать `scripts\check.ps1`.

## Comments
- 2026-12-01: Проверен `HTTP 206` доступ к `blend_nbptx.t12z` на `noaa-nbm-grib2-pds.s3.amazonaws.com` и `TXN/XND/TSD` через IEM MOS JSON.
