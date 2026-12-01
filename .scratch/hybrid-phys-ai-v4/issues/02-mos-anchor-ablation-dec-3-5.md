# Issue 02: Плановая абляция MOS-якорей (`2026-12-03` — `2026-12-05`)

Status: ready-for-human

## Цель
После накопления 3–5 суток данных с исправленными DWD MOSMIX ID (`EGLC -> P0478`, `RKSI -> 47113`, `SBGR -> 83779`, `UUEE -> 27613`, `NZWN -> 93436`) и округлением `round_half_up` провести статистически достоверную абляцию MOS-якорей и закрыть решение по `emos-student-t-v3`.

## Связанный тикет
- Детальный чек-лист уже описан в [`.scratch/mos-anchor-ablation/issues/01-ablate-mos-anchor-weights.md`](../../mos-anchor-ablation/issues/01-ablate-mos-anchor-weights.md).

## Что проверяем
1. `mos_anchor_weight = 0.0` vs `fixed 0.30` vs `dynamic E_TTT` на окне `>= 2026-12-02` (чистые `P0478`, `47113`, `83779`, `93436` + полный `model_hourly_means_c`).
2. Разрез `ΔLogLoss ± SE` и 95% bootstrap ДИ по регионам (`US / EU / ASIA_OTHER`), отдельно проверка, ушёл ли системный провал `EGLC` (`-0.998` до фикса).
3. Проверка `Tail ECE` и знака калибровки хвостов `1–5%` / `5–15%` при обновлении `v2` / `v3` на `kelly-multi-strict-v6.1.1`.

## Comments
- 2026-12-01: Вынесено как этап 2 общего роадмапа; ждёт накопления чистого архива 2–5 декабря (и рестарта backend-сервера после обновления `mosmix.py`).
