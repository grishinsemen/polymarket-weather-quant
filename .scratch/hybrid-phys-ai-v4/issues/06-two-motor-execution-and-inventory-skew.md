# Issue 06: Двухмоторное исполнение (`BUY NO` + `BUY YES Taker`), `inventory skew` и AWS S3 `.idx` speed-tier

Status: ready-for-human
Blocked by: 04, 05

## Цель
После того как Мозг (`emos-phys-ai-v4` + `Intraday Nowcast`) докажет устойчивый `ΔLogLoss > 0` на OOS Replay, раскрыть полную доходность Контура 2.

## Состав работ (в порядке приоритета)
1. **Мотор №2 — `Event-Driven BUY YES` (`Selective IOC Taker` только):**
   - Разблокировать `BUY YES` **строго для taker-скачков** (при `ΔLL > 0` в `Entry`, вне `blackout` / `SPECI`, с жёстким порогом `net_edge_taker >= 12..15¢` и свежестью стакана `< N` сек) после свежего `METAR` / `HRRR 15m` / `UKMO 2km`.
   - Пассивный `Post-Only BUY YES` не возвращать, пока `Maker CLV YES` не доказан положительным.
   - Урегулировать конфликт `max_anomaly_divergence = 0.18` × `market_shrinkage_us = 0.30` (см. backlog `docs/experiments/README.md`), чтобы не душить чистые высоко-эджевые сигналы в США.
2. **Лёгкий `Inventory Skew` (по мотивам Avellaneda–Stoikov, без перехода в HFT MM):**
   - При приближении позиции по городу к лимиту `$8` (`City Exposure`) повышать требуемый `min_edge` на докупку и сдвигать целевую цену частичного `SELL` ближе к touch, чтобы быстрее разгружать инвентарь.
3. **Опциональный уровень скорости (AWS S3 `.idx` byte-range pull для `HRRR` / `NBM`):**
   - Если Мотор №1/№2 устойчиво зарабатывает на `HRRR`/`NBM` и задержка Open-Meteo (~10–15 мин) режет `TakerDrift`, добавить прямой byte-range запрос `TMP:2 m above ground` из `noaa-hrrr-bdp-pds.s3.amazonaws.com` (паттерн **Herbie** по `.grib2.idx` или чистый парсер без тяжёлых зависимостей, либо отдельный лёгкий сервис).

## Критерий приёмки
- Полный многодневный `Experiment Replay` проходит **все 4 гейта (`Overall Pass = True`)**: `Brain beats Market`, `Max DD <= 20%`, `Markout OK` (Maker CLV & TakerDrift), `Fill Rate OK`, положительный `Realized Log-Growth` и `Sharpe`.

## Comments
- 2026-12-01: Зависит строго от прохождения гейта `ΔLogLoss > 0` в тикетах `04` и `05`.
