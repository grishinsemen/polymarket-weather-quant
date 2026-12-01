# Issue 04: Сборка и калибровка `emos-phys-ai-v4` (365d/история + OOS Replay + калибровка хвостов)

Status: ready-for-agent
Blocked by: 01, 02

## Цель
Создать модель нового поколения **`emos-phys-ai-v4`**, объединяющую два независимых семейства:
- **Семейство A:** Локальная физика High-Res + станционный MOS (`HRRR 15m`, `NBM CONUS`, `UKMO 2km`, `ICON-D2/EU`, `AROME/ARPEGE`, `JMA MSM`, `MOSMIX`, `NBM NBP`),
- **Семейство B:** Глобальные AI-ансамбли (`ECMWF AIFS 51`, `NOAA AIGEFS 31`),
и устранить 2-кратную недооценку дальних хвостов `1–5%` (`2.45%` модель vs `5.08%` факт в диагностике `2026-12-01`).

## Задачи
1. **Честный исторический бенчмарк (строго без утечек):**
   - Подгрузить прошлые прогоны с `previous-runs-api.open-meteo.com` (`gfs_hrrr`, `ncep_nbm_conus`, `ukmo_uk_deterministic_2km`, `icon_d2`, `ecmwf_aifs025`, `jma_msm`, `arome`, `arpege`) + локальный shadow-архив из Issue 01.
   - Хронологический сплит `train_end < val_start < test_start`.
2. **Двухсемейная формула и калибровка хвостов `1–25%`:**
   - Регионально обученные веса $(\mu_{\text{phys}}, \mu_{\text{AI}})$ и гетероскедастичная дисперсия $\sigma_{\text{total}}^2 = \sigma_{\text{intra}}^2 + \lambda_{\text{disagree}}(\mu_{\text{phys}} - \mu_{\text{AI}})^2$.
   - Тюнинг степеней свободы $\nu \in [4, 7]$ и $\lambda_{\text{disagree}}$ до достижения **безопасного знака** калибровки в хвостах (`mean_prob >= empirical_rate` в бинах `1–5%` и `5–15%`) и `PIT std ≈ 0.289`.
   - Опциональный этап (после базовой линейной смеси): эксперимент с **Distributional ML (`DRN` / `LightGBM-LSS`)** для $\sigma(\text{ветер, облачность, перепад давления})$ в фронтовые дни (проверять строго по OOS `ΔLL` и `Tail ECE`).
3. **Зарегистрировать `emos-phys-ai-v4` в реестре** (сначала `is_active=0`), прогнать полный `Experiment Replay` против `emos-student-t-v2` на связке с `kelly-multi-strict-v6.1.1`.

## Критерий приёмки
- `Premarket ΔLogLoss > 0` (в целом и без системного провала по регионам `US`, `EU`, `ASIA_OTHER`).
- Безопасный `Tail ECE` (`model_prob >= empirical_rate` на `1–15%`).
- Улучшение или сохранение `Maker CLV 30m > 0`, `Net PnL` и `Max DD <= 20%`.

## Comments
- 2026-12-01: Названо `v4` во избежание конфликта с ранее отклонённой `emos-student-t-v3`.
