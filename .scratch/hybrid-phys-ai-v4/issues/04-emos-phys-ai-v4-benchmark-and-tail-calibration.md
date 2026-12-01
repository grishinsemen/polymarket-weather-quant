# Issue 04: Сборка и калибровка `emos-phys-ai-v4` (365d/история + OOS Replay + калибровка хвостов)

Status: ready-for-human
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
- 2026-12-02: Загружен честный 365d архив AI (`ecmwf_aifs025_single`, `ncep_aigfs025`) и 15 региональных high-res моделей с `previous-runs-api.open-meteo.com` (`scripts/fetch_shadow_history_365d.py`, 29,912 записей). Проведён walk-forward бенчмарк `scripts/benchmark_phys_ai_v4_365d.py` (`n=13,160`, карантин `<= 2026-11-24`): двухсемейная смесь `V4c_phys_ai_mean` снизила `LogLoss` с `1.4976` до **`1.4356` (`-0.0620`)**, победив `v2` во всех 3 регионах и во всех 4 сезонах (OOS `07+`: `-0.0602`), с безопасной калибровкой хвостов (`TailECE=0.00416`, `1-5%: 2.50% -> 2.33%`). Отказались от дополнительного `λ·|Phys-AI|^2` поверх `t-MLE` (двойной учёт дисперсии). Интегрировано в `student_t_emos.py` + `engine.py`, сгенерирован `emos_phys_ai_v4_warmstart_2026-11-24.json`, зарегистрирована `emos-phys-ai-v4` (`is_active=0`), тесты в `test_19_emos_phys_ai_v4.py`.
- 2026-12-02: Проверка `V4c` по `nu ∈ {5, 6, 7}` показала оптимум на **`student_t_df = 6.0`** (`LL=1.4354`, `OOS 07+ LL=1.3858`, `TailECE=0.00334`, -20% ошибки хвостов при сохранении безопасного знака `2.48% -> 2.29%` и `9.25% -> 8.71%`). Кодовая интеграция и 365d бэктест завершены; тикет ждёт OOS Replay по закрытым рынкам с `shadow_models` (`02–05.12`) перед переключением `is_active=1`.
