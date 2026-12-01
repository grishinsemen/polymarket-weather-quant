# Issue 01: Тихий shadow-сбор AI-ансамблей (`AIFS` / `AIGEFS`) и региональных high-res моделей

Status: resolved

## Цель
Начать копить в Parquet-архиве (`ensemble.metadata`) почасовые прогнозы (и 15-мин `HRRR` для US) новых семейств моделей, **никак не меняя расчёты и торговые решения активной модели `emos-student-t-v2`** (чтобы не загрязнить текущую абляцию MOS 3–5 декабря).

## Проверенные $0 источники (все `HTTP 200` по состоянию на `2026-12-01`)
1. **AI-ансамбли (`https://ensemble-api.open-meteo.com/v1/ensemble`):**
   - `ecmwf_aifs025` (51 член, все 41 станция)
   - `ncep_aigefs025` (31 член, все 41 станция)
   - Дополнительно high-res/региональные ансамбли там же по географии: `icon_d2` (20 чл., Центральная Европа), `icon_eu` (40 чл., вся Европа), `ukmo_global_ensemble_20km` (18 чл., глобально), `gem_global` (21 чл., глобально).
2. **Детерминированные high-res и 15-мин ряды (`https://api.open-meteo.com/v1/forecast`):**
   - `US` (12 станций): `gfs_hrrr` (`hourly` + `minutely_15`), `ncep_nbm_conus`, `gem_hrdps_continental` (также `CYYZ`).
   - `EU` (17 станций): `ukmo_uk_deterministic_2km` (`EGLC`), `meteofrance_arome_france`, `meteofrance_arpege_europe`, `knmi_harmonie_arome_europe` / `dmi_harmonie_arome_europe`.
   - `ASIA_OTHER` (12 станций): `jma_msm` (`RJTT`), `jma_gsm` / `kma_gdps` (`RKSI`, `RKPK`).

## Задачи
- Добавить неблокирующий кэшированный shadow-фетчер (отдельно от `DEFAULT_ENSEMBLE_MODELS` в `ensemble_fetcher.py`), пишущий компактные агрегаты в `ensemble.metadata`:
  - для ансамблей (`ecmwf_aifs025`, `ncep_aigefs025`, `icon_d2`, `icon_eu`, `ukmo_global_ensemble_20km`, `gem_global`): почасовые `mean_c` и `std_c` + daily max/min;
  - для детерминированных high-res (`gfs_hrrr` hourly + `minutely_15` max/min, `ncep_nbm_conus`, `ukmo_uk_deterministic_2km`, `arome`, `arpege`, `jma_msm`): почасовой ряд + `fetched_at_utc` для честного `timestamp < decision_time`.
- Строгая изоляция ошибки: таймауты или ошибки Open-Meteo `forecast`/доп. моделей никогда не срывают основной цикл `EnsembleProbabilityEngine` и не бросают исключений.
- Сохранять побитовую неизменность вероятностей `emos-student-t-v2` (отдельный юнит-тест, что добавление shadow metadata не меняет output `v2`).
- Обязательно прогнать `scripts\check.ps1` и проверить, что в `data/archive/ensemble/dt=...` реально появились shadow-ключи.

## Comments
- 2026-12-01: Создан после аудита доступных моделей Open-Meteo и диагностики `n=129`.
- 2026-12-01: Реализован в ветке `feat/shadow-highres-ai` (`feeds/shadow_models.py`, wiring в `api/runtime.py`, тест `tests/test_17_shadow_highres_ai_ingest.py` с проверкой побитовой инвариантности `emos-student-t-v2`).
- 2026-12-01: Live-проверка выявила жёсткий дневной лимит `ensemble-api.open-meteo.com` (`10,000/day`, общий с боевым `OpenMeteoEnsembleFetcher`), тогда как `api.open-meteo.com/v1/forecast` имеет отдельный пул и весит `cost=1.0` на батч из 5–7 моделей. Поэтому дефолт Stage 1 (`enable_shadow_ensembles=False`) собирает `ecmwf_aifs025_single` + `ncep_aigfs025` + региональный `icon_d2`/`icon_eu` + локальные high-res (`gfs_hrrr` + `minutely_15`, `ukmo_uk_deterministic_2km` и др.) одним дешёвым запросом на `api.open-meteo.com/v1/forecast` с раздельными 429 cooldown по эндпоинтам, чтобы никогда не душить квоту `emos-student-t-v2`.
- 2026-12-02: Оптимизация квот перед коммитом: в боевом `OpenMeteoEnsembleFetcher` оставлена только `temperature_2m` и окно `forecast_days=3` (~6x экономия `ensemble-api`), а в `ShadowModelFeedHub` добавлен региональный TTL (`60m` US под часовой `HRRR` / `180m` global).
