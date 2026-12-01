# Целевая архитектура `emos-phys-ai-v4`: Гибрид Физики High-Res + AI-ансамбли + Автономный Nowcast + Двухмоторное исполнение

**Статус:** Архитектурный план (зафиксирован `2026-12-01`)  
**Исполнительный трекер:** [`.scratch/hybrid-phys-ai-v4/spec.md`](../../.scratch/hybrid-phys-ai-v4/spec.md) и тикеты `01..06`  
**Текущий production-baseline:** `emos-student-t-v2` + `kelly-multi-strict-v6.1.1`

---

## 1. Точка отсчёта (`2026-12-01`)

### 1.1 Текущие результаты и диагноз
- **Лучший 7-дневный Replay (`exp-51923b3a1f92`, `2026-11-25..12-01`, `4.35M` снимков стакана):**
  - **Контур 2 (Исполнение):** `Net PnL = +$7.80`, `Sharpe = +3.73`, `Sortino = +7.14`, `56` сделок, `Fill Rate = 77.5%`, `Max DD = 22.39%`, `Maker CLV 30m = +0.0¢`, `TakerDrift 30m = +0.7¢`. Защитный стек `v6.1.1` (`NO-Only`, `spread=0`, `blackout + cancel_resting_on_blackout`, `TTL 45m`, `crash_cancel`, `SPECI cancel`, `selective NO taker >= 12¢`, `cancel_stale_exit_orders`, `rank_candidates_by_roi`) почти полностью вылечил токсичный поток.
  - **Контур 1 (Мозг):** `Premarket LogLoss = 1.491` vs рынок `1.324` (**`ΔLL = -0.167`**, `Brier = 0.690`) — единственный системный гейт, который ещё не пройден.
- **Срез диагностики `2026-12-01` (снимок перед `00:00` локального времени, `n = 129` рыночных событий):**
  - Рынок между ранним премаркетом и `00:00` локального времени резко умнеет (`1.327 → 1.182`), а глобальная тройка Open-Meteo (`ecmwf_ifs025`, `gfs_seamless`, `icon_seamless`) стоит на месте (`1.486 → 1.521`), из-за чего **`ΔLL` к `00:00` падает до `-0.339 ± 0.054` (`95% ДИ [-0.448, -0.239]`)**.
  - Разбивка по регионам к `00:00`: `US` (`n=42`) `-0.219 ± 0.094`, `ASIA_OTHER` (`n=53`) `-0.342 ± 0.070`, **`EU` (`n=34`) `-0.484 ± 0.129`**.
  - **Главная ошибка для `BUY NO` — недооценка дальних хвостов `1–5%` в 2–2.8 раза:** на `394` активных хвостовых бакетах средняя вероятность модели **`2.45%`** при фактической частоте **`5.08%`** (в `EU`: `2.48%` vs **`6.84%`**).

### 1.2 Что уже исправлено `2026-12-01` (до старта этого плана)
1. **Точные аэропортовые ID DWD `MOSMIX_L` (`mosmix.py`):** исправлены `EGLC -> P0478` (`LONDON/CITY INTL`, вместо загородного Farnborough в 55.2 км), `RKSI -> 47113`, `SBGR -> 83779`, `UUEE -> 27613`, `NZWN -> 93436`; подтверждён `UUWW -> P0567`. Все 41 станция в каталоге имеют `82/82` warm-start пула и `29/29` не-US MOSMIX ID.
2. **Единое округление Polymarket (`engine.py`, `quantile_mos.py`):** по всем 33/33 городам в Gamma API подтверждено правило *half-up к $+\infty$* (`round_half_up`: `math.floor(x + 0.5 + 1e-12)`, т.е. `-8.5°C -> -8°C`, `-22.5°C = -8.5°F -> -8°F`).
3. **Парсер `METAR COR` и `RMK`-фолбэк (`parser.py`):** поддержаны сводки формата `METAR COR <ICAO>` / `COR <ICAO>` и извлечение температуры из `RMK T...` при отсутствии `TT/DD` в теле.
4. **Именование новой линейки:** будущая гибридная модель именуется **`emos-phys-ai-v4`**, чтобы не пересекаться с ранее отклонённым кандидатом `emos-student-t-v3` (`exp-77ecbe4c4400`).

---

## 2. Воронка приёмки (Acceptance Funnel)

Каждая итерация Мозга и Стратегии принимается только по последовательной тройке критериев на OOS / хронологическом Replay:

1. **`ΔLogLoss vs Market > 0` и `BSS > 0`** отдельно в `Premarket` и `Decision / Entry` (по всему рынку и без систематического провала по регионам `US / EU / ASIA_OTHER`).
2. **Честная калибровка хвостов `P(YES) < 25%`:** не только низкий `Tail ECE`, но и **безопасный знак смещения** (`mean_prob >= empirical_rate` в бинах `1–5%` и `5–15%`, чтобы `BUY NO` не покупал риск `6–7%` по цене `2.5%`), а также **`PIT std ≈ 0.289`** (без переуверенности).
3. **Контур 2 на исполненных сделках:** положительный **`$-weighted CLV 30m`** (раздельно `Maker CLV 30m > 0` и `TakerDrift 30m > 0`), положительный `Realized Log-Growth`, `Max Drawdown <= 20%`.

---

## 3. Архитектура «Мозга» (`emos-phys-ai-v4`)

### 3.1 Двухсемейная синергия «Физика High-Res + AI-ансамбли»

Новая модель разделяет источники на **два независимых семейства** и объединяет их математически — **без жёсткого бинарного фильтра «обе обязаны подтвердить»** (жёсткий фильтр тормозит реакцию на фронты, пока медленная модель ждёт следующего 6-часового цикла):

#### Семейство A — Локальная физика High-Res + станционный MOS (доминанта локальной детализации и скорости)
Все Open-Meteo модели проверены живыми запросами `HTTP 200` (`48/48` или `96/96`) и имеют историю в `previous-runs-api.open-meteo.com` (отсутствие утечек):
- **США (12 станций):**
  - `api.open-meteo.com/v1/forecast`: **`gfs_hrrr`** (3 км, часовое обновление + **`minutely_15`** `96/96` шагом 15 минут против срезания дневного пика), **`ncep_nbm_conus`** (3 км, часовой цикл), `gem_hrdps_continental` (2.5 км, покрывает и `CYYZ`).
  - Станционный NBM / LAMP (`$0` AWS S3 + IEM): **`noaa-nbm-grib2-pds`** → `NBS` (`TXN`, `XND`, `TSD`) + **`NBP`** (официальные вероятностные квантили **`P05..P95`** от NOAA), а также часовой intraday **`LAMP (LAV)`** и fallback через `mesonet.agron.iastate.edu/api/1/mos.json`.
- **Европа / UK (17 станций):**
  - **`ukmo_uk_deterministic_2km`** (ключевая 2-км модель для Лондона `EGLC` и морских фронтов), **`icon_d2`** (20-членный 2.2-км ансамбль на `ensemble-api`), **`icon_eu`** (40-членный ансамбль), **`meteofrance_arome_france`**, **`meteofrance_arpege_europe`**, `knmi_harmonie_arome_europe` / `dmi_harmonie_arome_europe`.
  - Станционный MOS: очищенный **`DWD MOSMIX_L`** с `E_TTT` (уже исправлены `P0478`, `27613` и др.).
- **Азия / Мир (12 станций):**
  - **`jma_msm`** (`RJTT`), `kma_gdps` (`RKSI`, `RKPK`), **`ukmo_global_ensemble_20km`** (18 членов), **`gem_global`** (21 член), очищенный **`DWD MOSMIX_L`** (`47113`, `83779`, `93436` и др.).

#### Семейство B — Глобальные нейросетевые AI-ансамбли (`ensemble-api.open-meteo.com`)
- **`ecmwf_aifs025`** — **51-членный** AI-ансамбль ECMWF (`48/48`, есть в `previous-runs-api`).
- **`ncep_aigefs025`** — **31-членный** AI-ансамбль NOAA (`48/48`) + детерминированный `ncep_aigfs025`.
- Итого **82 независимые нейросетевые траектории** от двух центров с низкой корреляцией ошибок к классической физике.

### 3.2 Математика объединения: как решается проблема хвостов `1–5%`
Внутри `EMOS Student-t` (`emos-phys-ai-v4`) оба семейства дают свои оценки центра и разброса $(\mu_{\text{phys}}, \sigma_{\text{phys}})$ и $(\mu_{\text{AI}}, \sigma_{\text{AI}})$ с регионально обученными весами:

$$\mu_{\text{mix}} = w_{\text{phys}}\mu_{\text{phys}} + w_{\text{AI}}\mu_{\text{AI}}, \qquad w_{\text{phys}} + w_{\text{AI}} = 1$$

$$\sigma_{\text{total}}^2 = \underbrace{a_{\text{reg}} + b_{\text{reg}}\cdot\big(w_{\text{phys}}\sigma_{\text{phys}}^2 + w_{\text{AI}}\sigma_{\text{AI}}^2\big)}_{\sigma_{\text{intra}}^2\text{ (внутрисемейная неопределённость)}} + \underbrace{\lambda_{\text{disagree}}(\mu_{\text{phys}} - \mu_{\text{AI}})^2}_{\text{межсемейный конфликт}}$$

- **Когда Физика и AI согласны** ($\mu_{\text{phys}} \approx \mu_{\text{AI}}$): разброс минимален, $\sigma_{\text{total}}$ не раздувается, сохраняется чистый edge.
- **Когда Физика и AI спорят** (например, в Лондоне на атлантическом фронте `UKMO 2km = 13°C`, а `AIFS = 10°C`): член $\lambda_{\text{disagree}}(\mu_{\text{phys}} - \mu_{\text{AI}})^2$ **автоматически расширяет хвосты Student-t**, убирая ложные дешёвые `BUY NO` на опасных бакетах.
- **Опционально после 365-дневного валидационного прогона на high-res+AI фичах:** замена параметрической дисперсии на лёгкую **Distributional ML (`DRN` / `LightGBM-LSS` / `NGBoost`)**, предсказывающую $(\Delta\mu, \log\sigma, \nu)$ с учётом ветра, облачности и перепада давления (фронтальные дни).

---

## 4. Автономное переключение `Premarket ↔ Intraday Nowcast` (24/7 без человека)

Единая модель работает **непрерывно для каждого события независимо** в его локальном часовом поясе (`station.timezone`), без ручных переключателей и без резких скачков вероятностей «по будильнику»:

1. **Фаза `Premarket` (`local_day_metars == 0`):**
   - Вес `Nowcast = 0%`, вес **`Premarket / Strategic`** (`Физика High-Res + AI + MOS/NBP`) **`= 100%`**.
   - Реакция только на обновления циклов NWP/HRRR/MOS.
2. **Утро → день (поступают рутинные `METAR` с шагом поллинга 15–20 сек в `runtime.py`):**
   - `Premarket` не выключается, а становится **априорным фоном (Prior)** для оставшейся части суток.
   - Каждый `METAR` (`T_obs`, скорость прогрева $dT/dt$, облачность `FEW/SCT/BKN/OVC`, ветер) + 15-минутный `HRRR` пересчитывают прогноз через **Kalman gain** (обратную дисперсию):
     - Утром (далеко до пика): преобладает `Premarket` (~80–85%).
     - Вблизи окна пика / после смены облачности: $\sigma_{\text{rem}}$ сжимается, корреляция текущего `METAR` с максимумом растёт, и **вес автоматически перетекает в `Nowcast` (75–95%)**.
   - Жёсткое физическое цензурирование (`censored_max.py`) обнуляет все бакеты, уже пробитые `max(METAR)` / `min(METAR)` за локальные сутки.
3. **После прохождения пика → до `cutoff`:**
   - Остаточная дисперсия $\sigma_{\text{rem}} \to 0$, фактически остаётся `Nowcast + Censored Max` (~95–100%).
4. **Отказоустойчивость (Graceful degradation):**
   - Если любой внешний фид (`HRRR`, `MOSMIX`, `NBM`, `AIFS`) устарел или отвалился, его эффективная дисперсия полагается равной $\infty$, вес автоматически уходит в `0`, а расчёт продолжается на оставшихся источниках без остановки торговли.

---

## 5. Двухмоторная архитектура исполнения (Контур 2)

| Мотор | Роль и доля | Логика входа | Условие активации |
| :--- | :---: | :--- | :--- |
| **Мотор №1 — Ядро: `BUY NO`** | **75–85%** | `Post-Only Maker` (сбор *favorite-longshot bias* на `P(YES) < 25%`) + `Selective NO IOC Taker` (`net_edge >= 12¢`, вне blackout/SPECI) | **Уже в работе (`kelly-multi-strict-v6.1.1`)**, усиливается переходом на Мозг `emos-phys-ai-v4` |
| **Мотор №2 — Снайпер: Event-Driven `BUY YES`** | **15–25%** | **Только `Selective IOC Taker`** в первые секунды после резкого сдвига по свежему `METAR` / `HRRR 15m` / `UKMO 2km`, без пассивного стояния в стакане | **Строго за гейтом:** только после подтверждения `Decision/Entry ΔLogLoss > 0` и `CLV > 0` на OOS Replay |

Поверх обоих моторов сохраняются:
- **Риск-слой:** `0.2x` Multi-Outcome Fractional Kelly, `$5` на бакет, `$8` `City Exposure`, `40%` `Intraday Cash Reserve`, все защиты `v6.1.1` (`blackout + cancel_resting`, `TTL 45m`, `crash_cancel`, `SPECI cancel`, `cancel_stale_exit_orders`).
- **Будущее усиление (по мотивам Avellaneda–Stoikov):** лёгкий *inventory skew* — при росте позиции города `q` ближе к лимиту `$8` плавно повышается требуемый порог `min_edge` на докупку и поджимается целевой уровень частичного выхода `SELL`.
- **Опциональный уровень скорости (только после доказанного `ΔLL > 0`):** прямой pull `TMP:2m` для `HRRR` / `NBM` с `noaa-hrrr-bdp-pds` / `noaa-nbm-grib2-pds` на AWS S3 (паттерн **Herbie** через `.idx` byte-range), чтобы убрать 10–15-минутную задержку Open-Meteo.

---

## 6. Поэтапный план реализации (порядок выполнения)

| Этап | Тикет | Суть работ | Зависимости | Критерий готовности (Gate) |
| :---: | :--- | :--- | :--- | :--- |
| **1** | [`01-shadow-ingest-ai-and-highres-models`](../../.scratch/hybrid-phys-ai-v4/issues/01-shadow-ingest-ai-and-highres-models.md) | «Тихий» shadow-сбор `ecmwf_aifs025` (51), `ncep_aigefs025` (31) и региональных high-res (`gfs_hrrr` + `minutely_15`, `ncep_nbm_conus`, `ukmo_uk_deterministic_2km`, `icon_d2`, `icon_eu`, `arome`, `arpege`, `jma_msm`, `ukmo_global_ensemble_20km`) в `ensemble.metadata`, **не меняя прогнозов `emos-student-t-v2`**. | Нет | Данные пишутся в Parquet по расписанию; активные предсказания `v2` побитово не изменились; `check.ps1` зелёный |
| **2** | [`02-mos-anchor-ablation-dec-3-5`](../../.scratch/hybrid-phys-ai-v4/issues/02-mos-anchor-ablation-dec-3-5.md) | **3–5 декабря:** абляция `mos_anchor_weight` (`0.0` vs `0.30` vs `dynamic E_TTT`) и сравнение `v2` / `v3` на чистом архиве после фиксов `P0478 / 47113 / 83779 / 93436` и `round_half_up`. | Накопление данных `02–05.12` | Статистически значимый вывод (95% ДИ) по весам MOS-якорей и решению по `v3` |
| **3** | [`03-nbm-s3-quantiles-and-lamp-us`](../../.scratch/hybrid-phys-ai-v4/issues/03-nbm-s3-quantiles-and-lamp-us.md) | Доработка США MOS-фида (`noaa_text.py` + `noaa-nbm-grib2-pds` S3 / IEM): парсинг `NBS` (`TXN`, `XND`, `TSD`), официальных квантилей **`NBP` (`P05..P95`)** и часового **`LAMP (LAV)`** для US. | Этап 2 | Юнит-тесты парсеров + `TXN`/`NBP` попадают в shadow metadata без задержек цикла |
| **4** | [`04-emos-phys-ai-v4-benchmark-and-tail-calibration`](../../.scratch/hybrid-phys-ai-v4/issues/04-emos-phys-ai-v4-benchmark-and-tail-calibration.md) | Сбор честного 365-дневного/мультимесячного бенчмарка на `previous-runs-api` (`HRRR`, `NBM`, `UKMO 2km`, `ICON-D2`, `AIFS`, `AIGEFS`) + OOS Replay накопленных shadow-дней; обучение весов `emos-phys-ai-v4` и калибровка $\nu, \lambda_{\text{disagree}}$ (при необходимости + `DRN/LSS` для $\sigma$). | Этапы 1, 2 | `Premarket` и `Entry` **`ΔLL > 0`**, хвосты `1–5%` и `5–15%` с безопасным знаком (`model >= empirical`), `PIT std ≈ 0.289` |
| **5** | [`05-autonomous-intraday-nowcast-upgrade`](../../.scratch/hybrid-phys-ai-v4/issues/05-autonomous-intraday-nowcast-upgrade.md) | Апгрейд intraday-перехода (`censored_max` + скорость нагрева $dT/dt$ + облачность/ветер из `METAR` + 15-мин `HRRR`) с плавным Kalman-переключением. | Этап 4 | Улучшение `Decision/Entry ΔLogLoss` и `TakerDrift` на Replay по часовым тикам без просадки `Maker CLV` |
| **6** | [`06-two-motor-execution-and-inventory-skew`](../../.scratch/hybrid-phys-ai-v4/issues/06-two-motor-execution-and-inventory-skew.md) | Подключение **Мотора №2 (`Event-Driven BUY YES Taker`)**, лёгкого **inventory skew** у лимита города и, при положительном эффекте, прямого **AWS S3 `.idx` байт-рейндж** фетчера HRRR/NBM. | Этапы 4, 5 | Полный 7+ дневный Replay проходит **все** гейты (`Overall Pass`: Brain beats Market + `DD <= 20%` + `Markout OK`) |

---

## 7. Неприкосновенные инварианты (Guardrails)

1. **Temporal Integrity:** любые ML/EMOS-фичи строятся строго из `timestamp < decision_time`, с разделением на `train / val / test` по датам без заглядывания вперёд.
2. **Exact Settlement Truth:** только рутинные `METAR` (включая `AUTO` и `COR`), игнорировать `SPECI` для settlement (использовать только как cancel-триггер), приоритет `T`-ремарки в десятых, округление `round_half_up` к $+\infty$.
3. **Sanctioned APIs Only:** только официальные публичные источники (`gamma-api`, `clob`, `open-meteo`, `aviationweather.gov`, `mesonet.agron.iastate.edu`, `opendata.dwd.de`, `api.weather.gov`, `nomads.ncep.noaa.gov`, публичные S3 бакеты `noaa-*-pds`).
4. **Проверка после каждого шага:** `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\check.ps1`.
