# Журнал экспериментов (Experiment Replay Log)

Хронологический журнал гипотез по изменению вероятностной модели (`Model Version`) и торговой стратегии (`Strategy Version`).  
Все сравнения выполняются на неизменяемых исторических архивах `Parquet` через `Experiment Replay` без утечек во времени (`timestamp < decision_time`, хронологический сплит).

> **Для новых чатов / агентов:** перед тем как предлагать новые R&D-идеи или запускать тесты, обязательно прочитай этот файл **и** проверь последние папки/отчёты в `.scratch/` (отсортируй по дате изменения — там лежат свежие JSON/MD прогоны 90d walk-forward, 5m baked A/B, форензики и уже закрытые ветки, чтобы не тратить время на повторно отклонённые гипотезы).

## Ключевые метрики оценки

| Метрика | Зачем отслеживаем | Целевое направление |
|---|---|---|
| **Brier Score** | Калибровка вероятностей `Fair Probability` против фактического `Routine METAR` исхода | Ниже — лучше |
| **Mean CLV** | Средний `Closing Line Value` — сдвиг цены рынка в нашу сторону после входа (качество сигнала независимо от удачи одного дня) | Выше — лучше (`> 0`) |
| **Fill Rate** | Доля исполненных пассивных `Post-Only` `Maker Order` заявок | Баланс между исполнением и `Edge` |
| **Max Drawdown** | Максимальная просадка портфеля на историческом окне | Ниже — лучше |
| **Net PnL** | Итоговый финансовый результат симуляции `PaperExecutor` | Выше — лучше |

## Реестр прогонов

> **Текущий боевой стек (бумажный LIVE, с 2026-12-20):** `emos-phys-ai-v4.6.2b` (гибридный физико-AI `Student-t(6)` EMOS + `NWS/NBM/LAMP` + без P0-утечки) + `kelly-multi-strict-v6.5.0` (`no_tp` + `symF4` US/EU `LOWEST dist>=2` + коридор BUY NO `70–84¢`, `EARLY_EXIT` ON, `40%` резерв, LIVE `stale_feed_seconds=30`).  
> **Предыдущий чемпион / база сравнения:** `kelly-multi-strict-v6.3.4b`. Устаревшие версии скрыты через `config_json.ui_hidden=true` с сохранением целостности БД.

### Эволюция `v4.4 → v4.6.4` и `v6.3.2 → v6.3.6` (честный 5-минутный Replay, `2026-12-02T00:00Z .. 2026-12-06T17:10:19Z`, `5.98M` стаканов)

Все прогоны выполнены в детерминированном `replay_mode="fast"` (`step_minutes=0`, с учётом суб-барных исполнений `Post-Only` и без утечек во времени, кэш отчётов в `data/cache/ab_matrix_*.json`):

| Model Version | Strategy Version | Net PnL | Max DD | Sharpe | Sortino | Pre ΔLL | Dec ΔLL (`BSS`) | Maker CLV 30m | Fills (`Mk/Tk`) | Станции | Статус / Вывод |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`emos-phys-ai-v4.6.2`** | **`kelly-multi-strict-v6.3.4`** | **`+$12.69`** | `$10.85` | **`+0.80`** | **`+1.22`** | **`-0.2031`** | `-0.0434` (`+1.0%`) | `-0.02¢` | `26` (`16M/0T`) | **`9/13`** | **LIVE (топ по PnL, Sharpe и станциям)** |
| `emos-phys-ai-v4.6.4` | `kelly-multi-strict-v6.3.4` | `+$12.69` | `$10.85` | `+0.80` | `+1.22` | `-0.2031` | `-0.0434` (`+1.0%`) | `-0.02¢` | `26` (`16M/0T`) | `9/13` | Идентичен `v4.6.2` в премаркете (`v4.5` включается только в интрадее) |
| **`emos-phys-ai-v4.6.2`** | **`kelly-multi-strict-v6.3.6`** | **`+$9.45`** | **`$7.19`** | `+0.64` | `+0.96` | **`-0.2031`** | **`+0.0284` (`+6.1%`)** | `-0.31¢` | `22` (`13M/0T`) | `7/11` | **Резерв: лучшая `DD` и `Dec ΔLL > 0`** |
| `emos-phys-ai-v4.6.4` | `kelly-multi-strict-v6.3.6` | `+$9.45` | `$7.19` | `+0.64` | `+0.96` | `-0.2031` | `+0.0284` (`+6.1%`) | `-0.31¢` | `22` (`13M/0T`) | `7/11` | Резерв (равен `v4.6.2` в премаркете) |
| `emos-phys-ai-v4.6.1` | `kelly-multi-strict-v6.3.6` | `+$9.45` | `$7.19` | `+0.64` | `+0.96` | `-0.2054` | `+0.0284` (`+6.1%`) | `-0.31¢` | `22` (`13M/0T`) | `7/11` | Премаркет хуже `v4.6.2` |
| `emos-phys-ai-v4.6.1` | `kelly-multi-strict-v6.3.4` | `+$9.03` | `$9.31` | `+0.61` | `+0.93` | `-0.2054` | `-0.0150` (`+2.4%`) | `-0.11¢` | `23` (`14M/0T`) | `7/11` | Предыдущий `LIVE` (уступил `v4.6.2` на `-$3.66`) |
| `emos-phys-ai-v4.4` | `kelly-multi-strict-v6.1.2` | `+$0.93` | `$20.00` | `+0.17` | `+0.25` | `-0.2946` | `-0.1777` (`-2.6%`) | `+2.84¢` | `41` (`27M/3T`) | `11/20` | Архив |
| `emos-phys-ai-v4.6.2` | `kelly-multi-strict-v6.3.3` | `-$2.36` | `$13.48` | `-0.03` | `-0.04` | `-0.2031` | `-0.1390` (`-3.8%`) | `+1.41¢` | `28` (`18M/0T`) | `7/12` | Отклонено (интрадей `BUY NO` токсичен) |
| `emos-phys-ai-v4.6` | `kelly-multi-strict-v6.3.2` | `-$3.16` | `$15.01` | `-0.01` | `-0.01` | `-0.2383` | `-0.1249` (`+2.0%`) | `+4.59¢` | `33` (`19M/1T`) | `8/15` | Архив |
| `emos-phys-ai-v4.6` | `kelly-multi-strict-v6.3.3` | `-$6.25` | `$15.65` | `-0.22` | `-0.31` | `-0.2383` | `-0.0430` (`+7.3%`) | `+4.59¢` | `31` (`19M/0T`) | `7/14` | Архив |
| `emos-phys-ai-v4.6.4` | `kelly-multi-strict-v6.3.5` | `-$10.54` | `$16.74` | `-0.50` | `-0.69` | `-0.2031` | `-0.1046` (`+0.4%`) | `-3.66¢` | `21` (`13M/0T`) | `5/10` | Отклонено (`v6.3.5` без `forbid_intraday_buy_no`) |
| `emos-phys-ai-v4.6.2` | `kelly-multi-strict-v6.3.5` | `-$10.63` | `$16.77` | `-0.51` | `-0.70` | `-0.2031` | `-0.1045` (`-1.1%`) | `+1.53¢` | `20` (`13M/0T`) | `5/10` | Отклонено (`v6.3.5` без `forbid_intraday_buy_no`) |
| `emos-phys-ai-v4.6` | `kelly-multi-strict-v6.4.0` | `-$13.95` | `$31.35` | `-0.31` | `-0.44` | `-0.2383` | `-0.0370` (`+1.7%`) | `+4.88¢` | `40` (`26M/0T`) | `6/14` | Отклонено (широкий `BUY YES LOWEST` удвоил `DD`) |
| `emos-phys-ai-v4.6.1` | `kelly-multi-strict-v6.3.3` | `-$17.34` | `$24.88` | `-0.81` | `-1.14` | `-0.2054` | `-0.0861` (`+2.8%`) | `+3.32¢` | `27` (`17M/0T`) | `5/13` | Отклонено (`LFPB` и др. интрадей-заливки `BUY NO`) |

*(Кандидаты Треков A/B на том же 5-минутном окне — все скрыты через `ui_hidden=true`, LIVE оставлен `v4.6.2 + v6.3.4`, резерв `v4.6.2 + v6.3.6`:)*
- `v4.7.0 + v6.3.4` *(TempScale `tau=0.9515`)*: `+$6.95`, `MaxDD $8.66`, `Sharpe +0.50`, `Pre ΔLL -0.2096`, **`Dec ΔLL +0.0045` (`+5.5%`)**, `MkCLV30 -0.03¢`, `18 (11M/0T)`, `6/10` — подняла `Dec ΔLL`, но ниже `v4.6.2 + v6.3.4` по `PnL` (`+$6.95` vs `+$12.69`).
- `v4.7.1 + v6.3.4` *(SHASH `scale_mult=0.75`)*: `+$8.49`, `MaxDD $10.75`, `Sharpe +0.51`, `Pre ΔLL -0.2031`, `Dec ΔLL -0.1941` (`-5.2%`), `MkCLV30 -1.61¢`, `25 (17M/0T)`, `9/12` — избыточная уверенность на краях (`scale_mult=0.75`).
- `v4.6.2 + v6.3.8` *(ClusterCap `$8/$18` + Compounding)*: `+$1.84`, `MaxDD $7.22`, `Sharpe +0.19`, `Dec ΔLL -0.0340` (`-0.3%`), `MkCLV30 -0.85¢`, `26 (15M/0T)`, `6/12` — срезала `DD`, но задушила оборот при банкролле `$100`.
- `v4.6.2 + v6.3.7` *(FLB NO `<=0.78` + Logit-AS)*: `-$2.28`, `MaxDD $9.06`, `Sharpe -0.01`, `Dec ΔLL -0.1801` (`-20.0%`), `MkCLV30 -2.03¢`, `29 (20M/0T)`, `10/15` — провальное расширение дорогого премаркет `BUY NO`.

*(На чуть более длинном окне `2026-12-02 .. 2026-12-07T17:14Z` также тестировалась `v4.6.1 + v6.4.1`: `+$7.93`, `MaxDD $21.92`, `Sharpe +0.39`, `12/22` станций, но без `forbid_intraday_buy_no=True`.)*

### Исторический реестр ранних прогонов (`v1 → v2 / v6.1.1`)

| Дата | Ветка / Run ID | Model Version | Strategy Version | Окно данных | Premarket LL (ΔLL) | Brier | Wtd CLV (30m) | Trades / Fill | Max DD | Net PnL | Решение |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-27 | `exp-13c99b466e8d` | `ensemble-3layer-v1` | `conservative-kelly-100-v1` | `2026-11-25..27` | `1.766` (`-0.624`) | `0.762` | `-0.37¢` (`-2.7¢`) | `84` (`85%`) | `78.21%` | `-$67.01` | Отклонено (истор. baseline) |
| 2026-11-27 | `exp-e0b4a26b5a9f` | `emos-student-t-v2` | `kelly-multi-strict-v2` | `2026-11-25..27` | `1.353` (`-0.207`) | `0.673` | `-5.48¢` (`-6.1¢`) | `43` (`70%`) | `57.73%` | `-$48.81` | **Модель v2 принята** (`LL 1.792→1.353`) |
| 2026-11-27 | `exp-66773f520959` | `emos-student-t-v2-nocens` | `kelly-multi-strict-v3` | `2026-11-25..27` | `1.348` (`-0.205`) | `0.681` | `-3.58¢` (`-4.3¢`) | `13` (`46%`) | `18.90%` | `-$15.68` | Отклонено (`Censored-Max` нужен) |
| 2026-11-27 | `exp-12278ebd9f09` | `emos-student-t-v2` | `kelly-multi-strict-v3` | `2026-11-25..27` | `1.344` (`-0.201`) | `0.673` | `-2.04¢` (`-1.6¢`) | `18` (`52%`) | `18.77%` | `-$0.75` | Promoted ранее (заменён на v5→v6→v6.1) |
| 2026-11-27 | `exp-fc641db5efdf` | `emos-student-t-v2` | `kelly-multi-strict-v3` | `2026-11-25..27` (расш.) | `1.314` (`-0.197`) | `0.657` | `-2.04¢` (`-1.6¢`) | `19` (`46%`) | `18.77%` | `-$3.41` | Архивный baseline `v2 + v3` |
| 2026-11-28 | `exp-ba7fb1567b2f` | `emos-student-t-v2` | `kelly-multi-strict-v4` | `2026-11-25..28` (`1223t`) | — | — | `-4.77¢` (`-3.11¢`) | `39` (`66.0%`) | `19.21%` | `-$0.64` | Кандидат (`is_active=0`, `Sharpe +0.197`) |
| 2026-11-28 | `exp-c1ddd31af184` | `emos-student-t-v2` | `kelly-multi-strict-v5` | `2026-11-25..28` (`1630t`) | `1.248` (`-0.178`) | `0.625` | `-2.76¢` (`-1.63¢`) | `45` (`78.4%`) | `15.07%` | `+$3.44` | Принят этапно (`TAKER_NO_ONLY`, `Sharpe +0.286`) |
| 2026-11-28 | `--suite v6_roi` | `emos-student-t-v2` | `kelly-multi-strict-v6` | `2026-11-25..28` (`1641t`) | — (`-0.670` Entry) | — | `+0.58¢` (`Maker +0.98¢`) | `31` (`64.6%`) | `10.57%` | `+$8.01` | `NO-Only` + `spread=0` (`Sharpe +0.443`, обе контур-метки CLV > 0) |
| 2026-11-29 | `--suite v6_roi` | `emos-student-t-v2` | `kelly-multi-strict-v6.1` | `2026-11-25..28` (`1641t`) | — (`-0.670` Entry) | — | `+1.18¢` (`Maker +0.97¢` / `TakerDrift +1.91¢`) | `30` (`63.8%`) | `9.55%` | `+$9.82` | Заменена на `v6.1.1` (см. ниже) |
| 2026-12-01 | `exp-269c5d153c35` | `emos-student-t-v2` | `kelly-multi-strict-v6.1` | `2026-11-25..12-01` (`4.35M` books) | `1.491` (`-0.167`) | `0.690` | `-0.4¢` (`Maker +0.1¢` / `TakerDrift +1.0¢`) | `62` (`76.5%`) | `21.61%` | `+$0.30` | Baseline на 7-дн архиве (`Sharpe +0.92`) |
| 2026-12-01 | `exp-51923b3a1f92` | **`emos-student-t-v2`** | **`kelly-multi-strict-v6.1.1`** | `2026-11-25..12-01` (`4.35M` books) | `1.491` (`-0.167`) | `0.690` | `-0.5¢` (`Maker +0.0¢` / `TakerDrift +0.7¢`) | `56` (`77.5%`) | `22.39%` | **`+$7.80`** | Promoted ранее (заменён на `v4.6 + v6.3.3`; `Sharpe +3.73`, `Sortino +7.14`) |
| 2026-11-27 | `exp-77ecbe4c4400` | `emos-student-t-v3` | `kelly-multi-strict-v3` | `2026-11-25..27` (расш.) | `1.351` (`-0.235`) | `0.670` | `-5.20¢` (`0.0¢`) | `23` (`62%`) | `22.41%` | `-$15.13` | Кандидат (`is_active=False`, см. ниже) |

---

## Матрица выводов: что сработало и что отклонено

### Что подтверждённо дало плюс (не терять)

1. **Контур 1 — Student-t(7) CDF + EWMA-bias + t-MLE scale + warm-start (`emos-student-t-v2`):**
   `Premarket LogLoss` упал с `1.792` до `1.314–1.353`, `Brier` с `0.768` до `0.657–0.673`.
2. **Контур 1 — Intraday `Censored-Max` (`use_censored_max=True`):**
   Без него на `kelly-multi-strict-v3` `PnL` падает с `-$0.75` до `-$15.68` (`exp-12278ebd9f09` vs `exp-66773f520959`), а `WtdCLV` с `-2.04¢` до `-3.58¢`.
3. **Контур 1 — `dual-basis` выравнивание без `model_hourly_means_c` (`align_warmstart_bias_basis=True`):**
   На 76 премаркет-событиях без `wNWP` изолированный `dual-basis` снизил средний `LogLoss` (`2.0504 → 2.0382`, на `2026-11-27`: `2.2597 → 2.2187`).
4. **Контур 2 — Фильтр входов `kelly-multi-strict-v3` (`blackout` + `TTL 45m` + `crash guard` + `anomaly 0.18` + `fresh executor books`):**
   Сократил просадку с `57.7%` (`-$48.81`) до `18.77%` (`-$0.75` / `-$3.41`), `Sharpe` вырос с `-1.34` до `+0.12` / `+0.03`, `WtdCLV` улучшился с `-5.48¢` до `-2.04¢`.
5. **Контур 2 — Шаг внутрь широкого спреда (`spread_inside_edge_share=0.25, >=4¢, reprice 2t`, [ablate_strategy_v4.py](../../scripts/research/ablate_strategy_v4.py)):**
   Против `1_v3_baseline` (`-$3.41`, `DD 18.77%`, `Sharpe +0.032`) улучшил `PnL` до **`-$0.46`**, снизил **`DD` до `14.75%`** и поднял `Sharpe` до **`+0.168`** (минус: `CLV 30m` просел до `-3.54¢`).
6. **Контур 2 — Селективный IOC Taker при `net_edge_taker >= 12¢` вне blackout (`3_v4_spread_taker12`):**
   Вывел стратегию в **`+$1.95`** (`+0.257 Sharpe`, `+0.0193 LogG`, `33` сделки, `fill 63.6%`, `DD 19.21%`, `6/14` станций в плюсе). Но `CLV 30m = -4.29¢` против `midpoint` из-за уплаты полспреда при входе по `ask`.

### Что подтверждённо ухудшило результат (не повторять без веской причины)

1. **Не отменять пассивные ордера в `blackout_windows` (`cancel_resting_on_blackout=False` / `5_v4_spread_keepfifo`):**
   Поток токсичных заливок вырос (`38` сделок, `fill 71.1%`), `PnL` рухнул до **`-$18.77`**, `DD` выросла до `25.23%`, **`WtdCLV = -5.40¢`**. Авто-отмена ордеров перед выходом METAR/NWP — обязательна.
2. **Низкий порог Taker `net_edge_taker >= 8¢` (`4_v4_spread_taker08`):**
   `63` сделки, **`-$28.07`**, `DD 36.82%`, `Sharpe -0.165`. Комиссия `weather_fees` (`1000 bps`) + полспреда съедают слабые сигналы.
3. **Преждевременный промоут `emos-student-t-v3` с коротким `hl=10d / shrk=4d` и сильным `mos_sigma_shrink=0.65`:**
   Несмотря на победу на 365d (`LL 1.5178 → 1.5149`, `18,816` дней), на коротком 3-дн OOS дал `-$15.13` и `DD 22.41%`. Оставлен в реестре как `is_active=False` до накопления 5–7 дней с живыми `mos_anchors_by_date`.

### Открытые гипотезы и изолированные прогоны Taker (`--suite isolate`, `emos-student-t-v2`)

| Вариант | Trades | Fill% | Net PnL | Max DD | Sharpe | CLV 30m | WtdCLV | Gates (Контур 2) | Вывод |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `1_v3_baseline` | 19 | 39.0% | -$3.41 | 18.77% | +0.032 | -1.62¢ | -2.04¢ | `DD OK, Markout OK` | База |
| `2_v3_taker12_no_spread` | 35 | 59.6% | -$5.21 | 22.32% | +0.039 | -2.70¢ | -2.63¢ | `DD>20%, ADVERSE_MARKOUT` | Taker 12¢ без шага в спред проседает |
| `3_v3_taker15_no_spread` | 20 | 41.5% | -$4.38 | 18.77% | -0.001 | -1.62¢ | -2.03¢ | `DD OK, Markout OK` | Почти не срабатывает (+1 сделка) |
| `4_v4_mild_spread15_taker12` | 20 | 52.6% | -$4.66 | **11.36%** | -0.146 | -1.91¢ | **-1.87¢** | `DD OK, Markout OK` | Лучший риск-профиль (DD 11.36%), но `EHAM` увела PnL |
| **`kelly-multi-strict-v4`** (`3_v4_spread_taker12`) | **33** | **63.6%** | **+$1.95** | 19.21% | **+0.257** | -4.29¢ | -3.10¢ | `DD OK`, `ADVERSE_MARKOUT` | **Зарегистрирован в БД (`is_active=0`) как лучший по PnL / Sharpe / LogG (+0.0193)** |

### Декомпозиция `Maker vs Taker` в `kelly-multi-strict-v4` ([diagnose_maker_vs_taker_v4.py](../../scripts/diagnose_maker_vs_taker_v4.py), `1,609` тиков, `44` BUY-фила)

| Срез | Fills | Объём | Комиссия | Закрыто (`wins`) | Реал. PnL | `fill - mid0` | `midDrift30` | `CLV 30m` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL BUY FILLS` | 44 | $140.56 | $4.55 | 26 (`12`) | **+$3.06** | +2.12¢ | -0.34¢ | -2.28¢ |
| `MAKER (post_only=T)` | 22 | $60.79 | $0.00 | 16 (`7`) | **-$2.60** | +2.55¢ | -0.19¢ | -2.43¢ |
| `TAKER (post_only=F)` | 22 | $79.77 | $4.55 | 10 (`5`) | **+$5.65** | +1.69¢ | -0.46¢ | -2.16¢ |
| ↳ `TAKER NO` | 10 | $46.75 | $1.84 (`3.9%`) | 6 (`4`) | **+$9.22** | +1.80¢ | -1.40¢ | -3.21¢ |
| ↳ `TAKER YES` | 12 | $33.02 | $2.71 (`8.2%`) | 4 (`1`) | **-$3.56** | +1.59¢ | +0.88¢ | -0.69¢ |
| ↳ `MAKER US / NON-US` | 7 / 15 | $17.19 / $43.60 | $0 / $0 | 5 (`3`) / 11 (`4`) | **+$3.54** / **-$6.14** | +3.57¢ / +2.07¢ | -0.92¢ / +0.10¢ | -3.52¢ / -2.01¢ |

- **Главный вывод:** Тейкер при `>= 12¢` суммарно зарабатывает (**`+$5.65`** после комиссий), причём 100% прибыли даёт **`TAKER NO` (`+$9.22`)**, тогда как `TAKER YES` (`-$3.56`) сжигает `8.2%` комиссий на дешёвых хвостах. При этом `midDrift30 = -0.34¢` (`+0.67¢` на `TAKER NON-US`) доказывает отсутствие массового выноса инсайдерами — отрицательный `CLV 30m` вызван в основном тем, что и тейкер (`+1.69¢`), и шаг внутрь спреда (`+2.55¢`) на момент заливки фиксируются выше `mid0`.

### Абляция `TAKER_NO_ONLY` (`--suite v5`, `1,329,149` книг, `1,617` тиков, `emos-student-t-v2`)

| Вариант | Trades | Fill% | Net PnL | Max DD | Sharpe | LogG | CLV 30m | WtdCLV | Gates (Контур 2) | Вывод |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `1_v3_baseline` | 26 | 52.3% | -$5.00 | 18.77% | -0.022 | -0.0513 | **-1.26¢** | **-1.89¢** | `DD OK, Markout OK` | Пассивная база |
| `2_v4_spread_taker12_both` (`v4`) | 57 | **78.5%** | -$7.96 | 19.21% | +0.043 | -0.0830 | -2.35¢ | -2.69¢ | `DD OK`, `ADVERSE_MARKOUT` | `TAKER YES` просаживает PnL и Markout |
| **`3_v5_spread_taker_no_only` (`kelly-multi-strict-v5`)** | **45** | 70.2% | **+$1.64** | **15.07%** | **+0.243** | **+0.0162** | **-1.63¢** | -2.76¢ | **`DD OK, Markout OK`** | **Лучший баланс: плюс к `v3`/`v4`, минимальный `DD`, Markout без флага (`exp-c1ddd31af184`: `+$3.44`, `78.4%`, `Sharpe +0.286`)** |
| `4_v5_taker_no_only_min5` | 49 | 70.5% | +$4.53 | 16.92% | +0.304 | +0.0443 | -3.34¢ | -2.44¢ | `DD OK`, `ADVERSE_MARKOUT` | `min_entry_shares=5.0` добавляет токсичных мелких заливок |
| `5_v5_no_spread_taker_no_only` | 40 | 63.2% | +$4.10 | 20.35% | +0.286 | +0.0402 | -2.40¢ | -2.39¢ | `DD>20%`, `ADVERSE_MARKOUT` | Без `spread_inside` просадка выше `20%` |

- **Решение по Контуру 2:** Зарегистрирована версия **`kelly-multi-strict-v5`** (`is_active=False`, [`engine.py`](../../backend/src/weather_quant/strategy/engine.py)) с `taker_no_only=True` и сохранённым `min_entry_shares=6.0` + `spread_inside` (`0.25`).

### Проверка идей `v3.1` поверх `v5` (`--suite v51`, `1,348,388` книг, `1,634` тиков, `emos-student-t-v2`)

| Вариант | Trades | Fill% | Net PnL | Max DD | Sharpe | LogG | Maker CLV 30m | Taker Drift 30m | Taker CLV 30m | Вывод |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1_v31_baseline` (`v3.1`) | 28 | 55.6% | -$3.11 | 19.86% | +0.086 | -0.0316 | **-0.78¢** | — | — | Пассивная `v3.1` уступает `v5` по PnL/DD |
| **`2_v5_baseline` (`kelly-multi-strict-v5`)** | **46** | **67.2%** | **+$6.66** | **15.07%** | **+0.361** | **+0.0645** | -2.49¢ | **+1.46¢** | **-0.40¢** | **`TAKER NO` бьёт рынок (`+1.46¢`), просадка минимальна** |
| `3_v5_pt4c_only` (`+profit_take_min=0.04`) | 46 | 67.2% | +$6.66 | 15.07% | +0.361 | +0.0645 | -2.49¢ | +1.46¢ | -0.40¢ | Идентично `v5` (ни одна сделка не изменилась) |
| `4_v5_pt4c_cap65` (`+max_buy_no=0.65`) | 36 | 58.8% | -$0.99 | 19.48% | +0.228 | -0.0099 | -4.11¢ | -0.23¢ | -2.04¢ | **Отклонено:** режет прибыльные `TAKER NO > 65¢` |

- **Вывод по `v51`:** оставляем `kelly-multi-strict-v5` без `max_buy_no_price=0.65` (`v6` не создаём). Раздельный маркаут также подсветил, что `TakerDrift30 = +1.46¢` чистый, а `-2.49¢` сидит в `MakerCLV30` из-за шага `spread_inside`.

### Проверка гипотезы `BUY NO`-Only, отключения `spread_inside` и ранжирования по `ROI` (`--suite no_only`, `1,348,388` книг, `1,634` тиков, `emos-student-t-v2`)

1. **Декомпозиция `kelly-multi-strict-v5` ([diagnose_maker_vs_taker_v4.py](../../scripts/diagnose_maker_vs_taker_v4.py) `--strategy kelly-multi-strict-v5`, `34` BUY-фила, общий `PnL = +$12.19`):**
   - `MAKER YES`: `11` филов (`10` закрыто, `3` победы), `$16.62`, **`-$5.78`**, `midDrift30 = -3.07¢`, **`CLV 30m = -4.96¢`** (дешёвые хвосты `YES` по `12–19¢` в `EHAM/EGLC/CYYZ/KLAX`).
   - `MAKER NO`: `12` филов (`5` закрыто, `3` победы), `$51.43`, `-$1.26` (`7 OPEN`), `midDrift30 = +1.29¢`, `CLV 30m = -0.74¢`.
   - `TAKER NO`: `11` филов (`6` закрыто, `5` побед), `$52.10` (`$1.94` fee), **`+$10.39`**, `midDrift30 = -0.02¢`, `CLV 30m = -1.84¢`.
   - `ALL NO (px > 0.65)`: `12` филов (`6` закрыто, `5` побед), **`+$3.11`**, **`midDrift30 = +2.21¢`**, **`CLV 30m = +0.41¢`**.

2. **Сравнительная таблица `--suite no_only`:**

| Вариант | Trades | Fill% | Net PnL | Max DD | Sharpe | LogG | Maker CLV 30m | Taker Drift 30m | WtdCLV | Станции | Вывод |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1_v5_baseline` (`kelly-multi-strict-v5`) | 44 | 90.7% | +$12.19 | 15.07% | +0.484 | +0.1150 | -2.49¢ | +1.46¢ | -2.76¢ | 10 / 18 | База (`ADVERSE_MARKOUT` на Maker YES) |
| `2_no_only_v5` (`enable_buy_yes=False`) | 38 | 92.5% | +$12.80 | 11.60% | +0.544 | +0.1205 | -1.53¢ | +1.46¢ | -2.27¢ | 13 / 18 | Лучше DD и Markout OK без YES |
| **`3_no_only_no_spread`** (`YES=F, spread=0`) | **29** | **93.5%** | **+$20.78** | **8.89%** | **+0.953** | **+0.1888** | **+0.98¢** | **+1.91¢** | **+0.58¢** | **10 / 13** | **Лидер по риску/чистоте: DD 8.89%, Sharpe +0.95, оба CLV > 0!** |
| `4_no_only_min5` (`YES=F, min_shares=5`) | 45 | 93.6% | +$10.14 | 15.09% | +0.447 | +0.0966 | -2.63¢ | -1.13¢ | -3.76¢ | 12 / 18 | Худший маркаут (`ADVERSE_MARKOUT`) |
| `5_no_only_passive` (`YES=F, Taker=F`) | 25 | 95.8% | +$0.86 | 12.79% | +0.169 | +0.0086 | -1.60¢ | — | -4.01¢ | 9 / 13 | Без `TAKER NO` теряется почти весь плюс |
| `6_v5_no_spread_yes` (`spread_yes=False`) | 35 | 89.5% | +$10.49 | 13.78% | +0.471 | +0.0998 | -1.45¢ | +1.30¢ | -2.34¢ | 12 / 19 | Снимает `ADVERSE_MARKOUT`, лучше `DD` |
| `7_v5_no_spread_all` (`spread=0`, YES+NO) | 22 | 88.0% | +$16.26 | 9.32% | +0.842 | +0.1506 | **+1.71¢** | +1.47¢ | +0.12¢ | 7 / 12 | Сильно, но уступает чистому `NO-Only` (`+$20.78`, `10/13`) |
| `8_v5_roi_ranked` (`rank_by_roi=True`) | 48 | 91.3% | **+$25.45** | 17.70% | +0.760 | +0.2267 | -2.64¢ | +1.40¢ | -1.34¢ | 12 / 19 | Макс. PnL/LogG, но `ADVERSE_MARKOUT` от `spread_inside` |

- **Главный вывод:** два самых сильных независимых улучшения поверх `v5`: (а) отказ от переплаты в спред (`spread_inside_edge_share=0.0` на пассивных лимитках), который вывел `Maker CLV 30m` из `-2.49¢` в `+0.98..+1.71¢` и срезал просадку до `~9%`; (б) отключение `MAKER YES` (`enable_buy_yes=False`), добавившее ещё `+$4.52` и повысившее стабильность станций с `7/12` до `10/13` (`Worst = -$1.40`). Конфигурация `3_no_only_no_spread` зарегистрирована как **`kelly-multi-strict-v6`** (`is_active=False`).

### Комбинация с `rank_candidates_by_roi=True` (`--suite v6_roi`, `1,352,080` книг, `1,641` тик, `emos-student-t-v2`)

| Вариант | Trades | Fill% | Net PnL | Max DD | Sharpe | LogG | Maker CLV 30m | Taker Drift 30m | WtdCLV | Entry dLL | Станции | Вывод |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1_v6_baseline` (`kelly-multi-strict-v6`) | 31 | 64.6% | +$8.01 | 10.57% | +0.443 | +0.0771 | **+0.98¢** | **+1.91¢** | +0.58¢ | -0.670 | 7 / 14 | База `v6` (`NO-Only`, `spread=0`) |
| **`2_v6_roi_ranked` (`kelly-multi-strict-v6.1`)** | 30 | 63.8% | **+$9.82** | **9.55%** | +0.516 | +0.0937 | **+0.97¢** | **+1.91¢** | **+1.18¢** | -0.670 | 7 / 13 | **Зарегистрирован как `kelly-multi-strict-v6.1` (`is_active=False`): улучшает `v6` по PnL, DD, Sharpe и удваивает `WtdCLV`!** |
| `3_v5_nospread_roi` (`YES+NO, spread=0, roi=T`) | 26 | 54.3% | **+$11.91** | 10.24% | **+0.636** | **+0.1125** | -0.16¢ | +1.67¢ | -0.24¢ | **+0.060** | 6 / 13 | Макс. PnL/Sharpe и `Entry dLL > 0`, но слабее по `CLV` |

### Внедрено и осталось в бэклоге (`2026-11-28` — `2026-12-01`)

1. **[Сделано] `TAKER_NO_ONLY` (`kelly-multi-strict-v5`, [`engine.py`](../../backend/src/weather_quant/strategy/engine.py)):**
   - Селективный IOC Taker (`net_edge_taker >= 12¢`, вне blackout/SPECI) работает только для `BUY NO`; покупки `BUY YES` остаются строго `Post-Only` Maker (`0%` комиссии). Прогон `min_entry_shares = 5.0` отклонён из-за `ADVERSE_MARKOUT` (`CLV 30m = -3.34¢`).
2. **[Сделано] `NO-Only` + `spread=0` + `ROI` (`kelly-multi-strict-v6` & `kelly-multi-strict-v6.1`):**
   - Отключены убыточные хвосты `MAKER YES` (`enable_buy_yes=False`) и шаг внутрь спреда на пассивных лимитках (`spread_inside_edge_share=0.0`), что перевело `Maker CLV 30m` из `-2.49¢` в `+0.97¢`.
   - В `v6.1` добавлено ранжирование кандидатов по `ROI` (`rank_candidates_by_roi=True`), что дало `+$9.82`, `DD 9.55%`, `Sharpe +0.516` и удвоило `WtdCLV` (`+0.58¢ → +1.18¢`).
3. **[Сделано] Авто-отмена устаревших `SELL`-выходов (`kelly-multi-strict-v6.1.1` — LIVE с `2026-12-01`, [`engine.py`](../../backend/src/weather_quant/strategy/engine.py)):**
   - Исправлен баг исполнения, при котором пассивные `SELL NO` (от `EARLY_EXIT_METAR_EROSION` или `PROFIT_TAKE_CONVERGENCE`) оставались висеть в стакане после восстановления `Fair` или обнуления `YES` (`ZEROED`) и заливались в минус/дисконт на отскоке.
   - На полном 7-дневном архиве (`4.35 млн` стаканов, `2026-11-25..12-01`, `replays/run_batch.py`) **`v6.1.1` против `v6.1`**: `Net PnL` вырос с **`+$0.30` до `+$7.80`** (`+$7.50`), `Sharpe` с **`+0.92` до `+3.73`**, `Sortino` с **`+1.46` до `+7.14`**, `Log-Growth` с `+0.0030` до `+0.0751`, `Avg Actual Edge` с `+7.0¢` до `+7.8¢`.
4. **[Сделано] Потоковый `Parquet` реплей, параллельный батч-раннер `replays/` и фикс `Calibration Audit` (`2026-12-01`):**
   - В [`parquet_store.py`](../../backend/src/weather_quant/archive/parquet_store.py) и [`runner.py`](../../backend/src/weather_quant/replay/runner.py) добавлено потоковое чтение `orderbook` чанками по 360 тиков с кэшированием уровней стакана (устранено раздувание `pagefile.sys` на ~47 ГБ при `All Archive` с побитовой эквивалентностью результатов), оптимизирован `settle_expired_events`, исправлена обработка ранних ASOS METAR (`ingested_at_utc < observed_at_utc`).
   - Создан параллельный CLI-раннер [`replays/run_batch.py`](../../replays/run_batch.py) с выгрузкой всех метрик Experiment Lab в `replays/results/*.txt`.
   - В [`calibration.py`](../../backend/src/weather_quant/probability/calibration.py) исправлен выбор ансамбля для `Model Calibration Audit` (теперь берётся самый свежий премаркет-ансамбль до начала локальных суток, а не 3–4-дневный старый прогноз): честный премаркет `emos-student-t-v2` на 108 станция-днях — `Brier 0.721`, `Log-Loss 1.526`, `P10–P90 76.9%`, `Bias +0.15°C`, `MAE 0.87°C`.
5. **[Сделано] Раздельная диагностика `Maker CLV 30m` и `Taker Midpoint Drift 30m` ([metrics.py](../../backend/src/weather_quant/replay/metrics.py), [ExperimentLabPanel.tsx](../../frontend/src/components/ExperimentLabPanel.tsx)):**
   - Фиксируется `entry_midpoint` (`mid0`) в `FillRecord`, гейт `ADVERSE_MARKOUT` проверяет `maker_clv_30m` и `taker_midpoint_drift_30m` раздельно.
6. **[Сделано] Event-driven архитектура и стабильность 24/7 в [AutonomousRuntime](../../backend/src/weather_quant/api/runtime.py):**
   - Подписка `ClobOrderBookStream.add_snapshot_callback` ([orderbook_ws.py](../../backend/src/weather_quant/clob/orderbook_ws.py)) с коалесцированной очередью `_pending_ws_event_ids`, фильтром микродребезга внутри `<= 0.05` и приоритетом (`_priority_waiters`) для `run_cycle` и 20-секундного поллера `METAR/SPECI`;
   - индексы SQLite ([database.py](../../backend/src/weather_quant/storage/database.py), [`engine.py`](../../backend/src/weather_quant/strategy/engine.py)) + векторизованный `_build_ensemble_fan` и 5-секундный single-flight JSON-кэш `/api/terminal/snapshot` ([routes_replay.py](../../backend/src/weather_quant/api/routes_replay.py)).
7. **Бэклог Контура 2 (после накопления статистики на `v6.1.1`):**
   - Разобрать отрицательный `Entry dLL` (`-0.55..-0.67` у `v6.1`/`v6.1.1` против `+0.060` у `3_v5_nospread_roi`) на большем объёме свежих дней.
   - Проверить конфликт `max_anomaly_divergence = 0.18` × `market_shrinkage_us = 0.30` (который режет потолок `net_edge_taker` на US до `~8.5–9.5¢`) и тейкер-выход на `R_EARLY_EXIT` при порче эджа свежим METAR.
8. **Контур 1 (`2026-12-03+`, см. [`.scratch/mos-anchor-ablation/issues/01-ablate-mos-anchor-weights.md`](../../.scratch/mos-anchor-ablation/issues/01-ablate-mos-anchor-weights.md)):**
   - После накопления `5–7` дней закрытых событий с живыми `model_hourly_means_c` и `mos_anchors_by_date` (уже с исправленными `2026-12-01` ID аэропортов `EGLC->P0478`, `RKSI->47113`, `SBGR->83779`, `UUEE->27613`, `NZWN->93436`, единым округлением `round_half_up` и парсингом `METAR COR`) сравнить `emos-student-t-v2`, чистый `dual-basis`, `mos_anchor_weight` (`0.0` vs `fixed 0.30` vs `dynamic E_TTT`) и `emos-student-t-v3`.
9. **Целевая архитектура нового поколения `emos-phys-ai-v4` (см. [`docs/architecture/hybrid-phys-ai-nowcast-v4.md`](../architecture/hybrid-phys-ai-nowcast-v4.md) и [`.scratch/hybrid-phys-ai-v4/spec.md`](../../.scratch/hybrid-phys-ai-v4/spec.md)):**
   - Двухсемейная синергия «Физика High-Res (`HRRR 15m`, `NBM`, `UKMO 2km`, `ICON-D2`, `AROME/ARPEGE`, `JMA MSM`) + AI-ансамбли (`ECMWF AIFS 51`, `NOAA AIGEFS 31`)» с инфляцией $\sigma_{\text{total}}$ от межсемейного конфликта, плавным автономным переходом `Premarket → Intraday Nowcast` и двухмоторным исполнением (`BUY NO` ядро + `BUY YES Taker` после `ΔLL > 0`).
10. **[Обновлено 2026-12-08] Что подтвердилось в `v4.6.1..v4.6.4` и `v6.3.3..v6.4.1` (для следующего чата R&D):**
    - **Что работает и нужно сохранять (`v4.6.2 + v6.3.4 / v6.3.6`):**
      - `forbid_intraday_buy_no=True` (`v6.3.4`, `v6.3.6`) — главный драйвер выхода в устойчивый плюс (`-$17.34 → +$12.69`, `MaxDD $24.88 → $7.19..$10.85`): пассивный интрадей `BUY NO` приносит токсичные заливки (`LFPB -$9.99`).
      - В `emos-phys-ai-v4.6.2` фиксы `dedupe_nbm_anchor=True`, `skip_legacy_lamp_shift=True`, `use_log_opinion_nowcast_blend=True` улучшили премаркет (`Pre ΔLL -0.2054 → -0.2031`) и дали `+$3.66` поверх `v4.6.1` на `v6.3.4`.
      - Набор фиксов в `v6.3.6` (`fix_passive_limit_and_modal_quote`, `use_log_opinion_market_shrinkage`, `fix_multi_kelly_event_cap`, более быстрый zero-fee `Maker Profit-Take` + `forbid_intraday_buy_no=True`) дал минимальную просадку **`$7.19`** и впервые вывел **`Dec ΔLL` в `+0.0284` (`BSS +6.1%`)**.
    - **Что НЕ сработало / удалено или отклонено (не повторять):**
      - `emos-phys-ai-v4.6.3` удалена из БД и кэша: снижение `horizon_sigma_floor` до `0.75` + `d1_boundary_corr=0.45` сделало премаркет-хвосты самоуверенными и ухудшило `Pre ΔLL` (`-0.1805 → -0.1895` на `30m`). При возврате к интрадей-апгрейдам брать **`v4.6.4`** (`v4.6.2 + use_v4_5_intraday_nowcast=True` при `horizon_sigma_floor=0.90`).
      - Широкий пассивный `BUY YES LOWEST` в премаркете (`v6.4.0`) удвоил просадку (`$31.35`, `-$13.95`).
      - Отказ от запрета интрадей `BUY NO` (`v6.3.3`, `v6.3.5`) на 5m сетке стабильно уходит в минус (`-$2.36 .. -$17.34`).
      - Грубая 30-минутная сетка реплея (`--step-minutes 30`) искусственно занижает `Maker CLV 30m` на `~10–12¢` из-за задержки отмены ордеров; принимать решения о промоуте только по честному **5m** реплею (`--step-minutes 0`).
    - **Статус R&D треков A/B/C (2026-12-08, подробная база гипотез в [`docs/research/v4-6-1-v6-3-3-delta-ll-pnl-boost.md`](../research/v4-6-1-v6-3-3-delta-ll-pnl-boost.md)):**
      - **Трек A (Bucket Temperature Scaling + SHASH):** реализован и протестирован под флагами ([`student_t_emos.py`](../../backend/src/weather_quant/probability/student_t_emos.py), [`engine.py`](../../backend/src/weather_quant/probability/engine.py), [`fit_and_register_v4_7_tracks.py`](../../scripts/fit_and_register_v4_7_tracks.py)). На pre-OOS `val` (`N=4,079`) оба подхода снизили Bucket NLL (`1.42078 → 1.41956` у `tau=0.9515` и `1.41844` у `SHASH`), однако на честном 5m-реплее проиграли по PnL связкам `v4.6.2 + v6.3.4/v6.3.6` (`v4.7.0`: `+$6.95`, но с положительным `Dec ΔLL +0.0045`; `v4.7.1`: `+$8.49`, `Dec ΔLL -0.1941`). Обе модели оставлены скрытыми (`ui_hidden=true`). Вывод: не использовать `SHASH` с `scale_mult=0.75` без жёсткой регуляризации масштаба; `tau < 1` тестировать только при большем запасе сделок.
      - **Трек B (Cluster Cap `$8/$18` + Compounding + Premarket FLB `0.78`):** реализован под флагами ([`strategy/engine.py`](../../backend/src/weather_quant/strategy/engine.py)). На честном 5m-реплее `v6.3.7` (`FLB 0.78 + Logit-AS`) дала `-$2.28` и `Dec ΔLL -0.1801` — дорогой premarket `BUY NO > 0.70` на текущей модели токсичен. `v6.3.8` (`ClusterCap $18` + `Compounding`) урезала `MaxDD` до `$7.22`, но обрушила PnL до `+$1.84` из-за дефицита оборота на `$100` портфеле. Обе стратегии скрыты (`ui_hidden=true`).
      - **Трек C (Direct NWP `p0-2` — принято в shadow):** завершён в [`direct_nwp.py`](../../backend/src/weather_quant/feeds/direct_nwp.py): добавлена билинейная интерполяция GRIB2 (`compute_bilinear_grid_stencil`, default `bilinear`), `HRRR` расширен до `F01..F30` + декодирование 15-минутного `hrrr_subh`, подключены бесплатные прямые shadow-клиенты `ECMWF Open Data AIFS` и `DWD ICON-D2` (не меняют `LIVE`-вероятности, накапливают свежие данные в Parquet).
11. **[Обновлено 2026-12-13] Аудит `Dec 2–8`, живые итоги `Dec 9–13` и изолированный 5m-тест патча P1 (база для нового чата R&D):**
    > **Где лежат свежие локальные прогоны:** помимо `data/cache/ab_*.json`, результаты и скрипт изолированного теста P1 сохранены в gitignored-папке [`.scratch/p1-boost-patch/`](../../.scratch/p1-boost-patch/) (`run_p1_patch_benchmark.py`, `results_dec9_13.json`, `results_dec2_6.json`). В новом чате можно смело заглядывать в `.scratch/` для деталей последних прогонов.
    - **Живая работа LIVE (`v4.6.2 + v6.3.4`, `Dec 8–13 11:07Z`) и здоровье данных:**
      - Портфель: `7` закрытых (`5W / 2L`, WR `71.4%`, Realized **`+$3.96`**) + `4` открытых (Open uPnL **`+$1.31`**) = **`+$5.27`** (строго за `Dec 9–13`: `5W / 1L`, WR `83.3%`, **`+$8.96`**). Живой CLV (`n=11`): `5m -0.91¢ → 30m -0.41¢ → 60m +0.82¢`.
      - После фикса атомарной записи (`.tmp → os.replace`) в `parquet_store.py` (10 дек) в архивах `0` битых файлов и `0` `.tmp`. Накоплено **5 полных суток `direct_nwp`** (`Dec 9–13`: `1 713` снимков `nws_gridpoints_hourly / nws_wfo_minmax / nbm_direct_hourly / hrrr_subh_direct_15m`, `1 675` `hrrr_direct_hourly`, `2 129` `ecmwf_aifs_direct_hourly`, `791` `national_local_hourly`; `dwd_icon_d2_cycle = 0` из-за переезда URL DWD).
    - **Ключевые открытия глубокого аудита `Dec 2–8` (`n=221..236` с живым стаканом, `n=368` settled):**
      - **Единственный статистически доказанный ортогональный край:** `LOWEST` в Log-Opinion Pool с рынком (**`LOP w=0.15 = +0.0402`, `t = +2.03`, `p < 0.05`**). `INTL (°C)` `+0.0074` (пока незначим). **`US HIGHEST`** — главный якорь (`ΔLL = -0.305`, `t = -3.02`, даже `LOP15 < 0`), т.к. `72.5%` веса в `v4.6.2` отдано глобальным/AI-моделям (`MAE 1.52–1.71°C`).
      - **Бенчмарк точности отдельных источников (`Dec 2–8`):** `nws_gridpoints_hourly` **`MAE 0.629°C`** (US №1, сейчас вес `0%`), `S3 NBM LOWEST` `0.946°C` (`Bias +0.001°C`), `icon_d2` `0.694°C`, `knmi_harmonie` `0.730°C`, `national_local_hourly` `0.860°C` (бьёт `Old3`/`AIFS` на `0.3–0.6°C`).
      - **`_apply_premarket_d1_boundary` (`probability/engine.py:1842-1875`) НЕ отключать:** на `h=5m` (`n=368`) отключение значимо ухудшает модель (`-0.0492`, `t = -3.29`, `p < 0.001`). Но нужно починить 3 бага: заменить тонкохвостый `norm.cdf` (`sig_00 >= 0.35`) на `Student-t(df=4..5)` (`sig_00 >= 0.65`), добавить METAR spike-guard (`|ΔT| >= 5°C`, кейс `SAEZ 28°C`) и убрать перезапись `SHASH` в `L1858`.
      - **Зимние хвосты:** на `Dec 2–8` (`n=368`) `tau = 1.10` (`+0.0152`, `t = +2.62` на `h=1h`, катастрофы `<5%` снизились `33 → 25`) и `mos_sigma_shrink = 0.0` (`+0.0023`, `t = +1.99`) стабильно улучшают калибровку (калибровать `tau` на зимнем `DJF` срезе `raw_365d <= 2026-11-24`, а не на осеннем `SON`).
    - **Результаты изолированного 5m A/B теста патча P1 (`2026-12-13`, не внедрялся в LIVE):**
      - *Окно `Dec 9–13` (`1.64M` книг, полный `direct_nwp`):*
        - `v4.6.2 + v6.3.4` *(LIVE)*: `-$1.08`, `MaxDD $6.74`, `Orders 471`, `Fills 6 (4M)`, `MkCLV30 +2.28¢`, `Pre ΔLL -0.2637`, `Dec ΔLL -0.2205`.
        - `v4.6.2 + v6.3.6` *(Резерв)*: **`-$0.37`**, **`MaxDD $6.43`**, `Orders 489`, `Fills 6 (4M)`, `MkCLV30 +1.50¢`, **`Dec ΔLL -0.1756`**.
        - `v4.6.2 + v6.3.6-p0-reprice` (`spread_inside_reprice_ticks=0` + `SELL` 3-tick hysteresis): `-$0.37`, `MaxDD $6.43`, **`Orders 399 (-18.4%)`**, `FillRate 1.5%`.
        - `v4.6.2 + v6.3.6-p1-seg` (`LOWEST lam=0.60`, `US HIGHEST lam=0.75 + 3¢`): `-$1.40`, `Fills 4 (3M)`, `Dec ΔLL -0.1971`.
        - `v4.6.2-p1-dnwp + v6.3.4` (бленд `NWS+NBM+WFO` в слот `ncep_nbm_conus` + ручной вес `US_HIGHEST MOS=40%`): `-$5.80`, `MaxDD $7.32`, `Pre ΔLL -0.2646 (BSS -13.1%)`, `Dec ΔLL -0.2475`.
      - *Контрольное окно `Dec 2–6` (`5.98M` книг):*
        - `v4.6.2 + v6.3.6-p0-reprice`: `+$5.61`, `MaxDD $7.47`, `Sharpe +0.43`, `Fills 19 (11M)`, `Dec ΔLL +0.0047` (хуже базы `v6.3.6` `+$9.45` и `v6.3.4` `+$12.69`).
        - `v4.6.2 + v6.3.6-p1-seg`: `+$4.18`, `MaxDD $7.49`, `Sharpe +0.41`, `Fills 17 (10M)`, **`Dec ΔLL +0.0491 (BSS +10.2%)`** (рекорд калибровки, но задушен объём).
      - **Чего точно НЕ повторять из теста P1:** (1) не подмешивать `nws_gridpoints_hourly / nws_wfo_minmax` в слот `ncep_nbm_conus` с чужим EWMA-bias и не менять `US_HIGHEST` веса вручную без переобучения `het_var`; (2) не отключать репрайс полностью (`spread_inside_reprice_ticks=0` теряет заливки на ликвидных днях) — нужно чинить его точечно.
    - **Приоритетные точки роста для следующего чата:**
      1. **Расширить вселенную станций (`+21` независимый Non-US рынок/сутки, из них `+6 LOWEST`):** все `15/15` карантинных ICAO (`ZSPD`, `ZBAA`, `ZUUU`, `ZGSZ`, `OEJN`, `OPKC`, `RCSS`, `ZUCK`, `ZHHH`, `WMKK`, `FACT`, `ZGGG`, `ZSQD`, `RPLL`, `MPMG`) отдают чистый `Routine METAR` — проверить координаты ВПП и `IEM`-архив для warmstart и добавить в `discovery/stations.py`.
      2. **Починить URL `DWD ICON-D2`** в `feeds/direct_nwp.py` на `https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p/T_2M/r/` (плюс готовые суточные `TMAX_2M/` и `TMIN_2M/`).
      3. **Точечный ремонт исполнения и хвостов (P0):** (а) репрайс входов в `strategy/engine.py:2870-2885` оставить только на двустороннем стакане с пробросом `allow_spread_inside / min_edge / max_price` + добавить `SELL`-гистерезис (`>= 3–4` тика) в `_manage_exit:3944-3948`; (б) починить `_apply_premarket_d1_boundary` (`Student-t` + METAR spike-guard + `SHASH` pass-through).
      4. **Чистая интеграция `nws_gridpoints_hourly` и `national_local_hourly`:** отдельный слот с собственным bias и переобученным `het_var` + проверка зимней `DJF`-калибровки `tau > 1.0` и `mos_sigma_shrink=0.0`.
      5. **Улучшение системы оценки и капитала:** мультигоризонтный `Brain-Only` + `LOP` кривая + `Settled-Only PnL` + `Opportunity Fill Rate` + `Block-Bootstrap 95% CI`; обсудить ослабление `40% Intraday Cash Reserve` (в `premarket-only` `$40` из `$100` простаивают) либо утилизацию через `POST_PEAK_LOCK` после `16:30+`.
12. **[Обновлено 2026-12-14] Внедрение пакета точек роста (`70861f3`..`71554fe`), 12-дневный `Brain-Only` аудит и честный 5m прогон `Dec 9–13`:**
    - **Что внедрено в `main` (`265` backend pytest + architecture guardrails + `tsc` + `22` Vitest green):**
      - **`70861f3` — Вселенная + Direct NWP:** добавлены все `15/15` верифицированных карантинных Non-US ICAO станций (`+21` рынок/сутки, включая `+6 LOWEST`: `OEJN`, `OPKC`, `ZBAA`, `ZGSZ`, `ZSPD`, `ZUUU` + `FACT`, `MPMG`, `RCSS`, `RPLL`, `WMKK`, `ZGGG`, `ZHHH`, `ZSQD`, `ZUCK`) с проверенными координатами/высотами ВПП (`AWC`), живыми `Routine METAR` (`17–35/24ч`), `IEM` warmstart (`48–54/2д`) и `DWD MOSMIX_L` (`15/15 HTTP 200`). Починен URL `DWD ICON-D2 v1` (`T_2M`, `TMAX_2M`, `TMIN_2M`), `NATIONAL_LOCAL_MODEL_BY_STATION` расширен `9 → 19` станций.
      - **`d93bfab` — Фикс `STALE_FEED` (`401 733` скипов за `Dec 8–13`):** в [`orderbook_ws.py`](../../backend/src/weather_quant/clob/orderbook_ws.py) разделены живость WS-сессии (`last_ws_message_at_utc` + `PING/PONG`) и возраст тика конкретного токена (`max_quiet_book_age_seconds=600s` с мгновенным stale при обрыве WS).
      - **`6095e3c` — Инструментарий оценки:** в [`metrics.py`](../../backend/src/weather_quant/replay/metrics.py) добавлены `Settled-Only` vs `Open uPnL` и `Daily Block-Bootstrap 95% CI`; создан быстрый мультигоризонтный [`eval_brain_only.py`](../../scripts/research/eval_brain_only.py).
      - **`0cbab60` — Флаговые апгрейды Контура 1** (выключены по умолчанию, `v4.6.2` побитово не меняется): `use_d1_boundary_v2` (3 бага `_apply_premarket_d1_boundary`: `Student-t(4.5)`, `sig_00 >= 0.65`, METAR spike-guard `|ΔT| >= 5°C`, `SHASH` pass-through), чистые независимые слоты `use_clean_direct_nwp_slots` и сезонный `bucket_temperature_scale_by_season`.
      - **`294a5f1` + `71554fe` — Гигиена исполнения и манифесты `v6.3.4a` / `v6.3.6a`:** добавлены и зарегистрированы в БД `kelly-multi-strict-v6.3.4a` и `kelly-multi-strict-v6.3.6a` (`is_active=False`, с сохранением `40% Intraday Cash Reserve`, `require_two_sided_buy_no=True`, `max_buy_no_spread=0.15`, `fix_reprice_pass_params=True`, `exit_reprice_hysteresis_ticks=3`, `max_premarket_lead_hours=24.0`, `early_exit_min_fair_floor=True`, `early_exit_min_local_hour_highest=9.0`, плюс синоптические кластеры 15 новых станций).
    - **12-дневный `Brain-Only` аудит (`Dec 2–13`, `n=672` settled, `438` рынков) и проверка живых комиссий:**
      - **Живой CLOB `/fee-rate`:** проверен напрямую (`GET https://clob.polymarket.com/fee-rate?token_id=...`) — подтверждено **`base_fee: 1000` (`10%`)**, т.е. запись `taker_base_fee_bps=1000` в БД точна, `Pure Post-Only Maker (0%)` остаётся оптимальным.
      - **Сезонный pre-OOS `tau` (`raw_365d <= 2026-11-24`, `n=25,021`):** `DJF (n=4,825): tau_opt = 1.0712` (`Cats<5%: 377→344`), `MAM: 0.9869`, `JJA: 0.8726`, `SON: 0.9077`.
      - **`Brain-Only` (`h=1h` перед полуночью, `Dec 2–13`):** база `v4.6.2` `ΔLL = -0.2843` (`LOWEST LOP15 = +0.0373, t = +2.91`, `US_HI = -0.5026`, `Cats<5% = 51`); только `d1v2` поднял `ΔLL` до **`-0.2517` (`+0.034` nats, плюс во всех 3 сегментах)**; комбо `v4.6.5 (d1v2+djf+dnwp_slots)` дало **`-0.2332` (`+0.051` nats, `US_HI +0.097`, `Cats<5%: 51→43`)**; недебиасированный `dnwp_anchor` ухудшил (`-0.015` nats) — отклонён.
      - **Точность источников `Direct NWP` (`Dec 2–13`, `h=6h`):** `US_HIGHEST` — `nws_wfo_minmax` **`1.055°C`** (`Bias +0.028°C`) и `nws_gridpoints_hourly` **`1.070°C`** бьют `ncep_nbm_conus` (`1.223°C`), `Old3` (`1.365°C`), `AIFS` (`1.525°C`), `HRRR` (`1.594°C`). `US_LOWEST` — `nws_gridpoints_hourly` **`1.005°C`** №1.
    - **Честный 5-минутный суб-барный реплей `Dec 9–13` (`1.72M` книг, `step_minutes=0`, [`run_overnight_growth_benchmarks.py`](../../scripts/research/run_overnight_growth_benchmarks.py)):**
      - `v4.6.2 + v6.3.4` *(LIVE)*: `-$1.08`, `DD $6.74`, `Sharpe -0.07`, `Ord 497`, `Trd 6 (4N)`, `MkCLV30 +2.28¢`, `Dec ΔLL -0.2201`, `3/4` ст.
      - `v4.6.2 + v6.3.6` *(Резерв)*: **`-$0.37`**, **`DD $6.43`**, `Sharpe +0.00`, `Ord 516`, `Trd 6 (4N)`, `MkCLV30 +1.50¢`, **`Dec ΔLL -0.1752`**, `3/4` ст.
      - **`v4.6.2 + v6.3.6-reprice-hyst`**: **`-$0.37`**, **`DD $6.43`**, `Sharpe +0.00`, **`Ord 433 (-16%)`**, `Trd 6 (4N)`, `MkCLV30 +1.50¢` — **принято** (убирает цикл репрайса и спам SELL без потери филов).
      - **`v4.6.2 + v6.3.6-A2-lead24h`** *(двусторонний стакан + `<=15¢` спред + `40%` резерв + `max_premarket_lead_hours=24h`)*: **`-$0.85`** (лучше LIVE `-$1.08`), **`Sharpe +0.04` (лучший на неделе)**, **`Ord 87 (-83%)`**, `Trd 10 (7N)`, `Fill 11.5%`, `MkCLV30 +1.50¢`, `5/7` ст., `Boot P(>0)=45%` — **принято в `v6.3.4a`/`v6.3.6a`** (запрет `D+2` спас `+$1.80` против `A1-twosided` `-$2.65`).
      - `v4.6.4 + postpeak-lock` (`-$0.57`, `0` BUY YES филов) и `cheap-flb-no` (`-$2.65`, `0` дешёвых NO филов при `forbid_intraday_buy_no=True`) — не сработали в текущих порогах.
      - **Критическое отклонение — `v4.6.5-cand` (`d1v2 + DJF tau=1.0712 + mos_sigma_shrink=0.0 + dnwp_slots`):** `-$7.64` (`v6.3.4`), `-$9.99` (`reprice-hyst`), `-$13.62` (`A2-lead24h`), `MkCLV30 -1.35¢..-2.87¢`. **Причина:** уплощение `tau > 1` снижает `p_YES` на моде и искусственно раздувает `fair_NO = 1 - p_YES`, порождая токсичные лишние `BUY NO` (`4N → 7..11N`). **Не применять `tau > 1` в `BUY NO`-only стратегии!**
    - **Следующий шаг:** контрольный 5m прогон на `Dec 2–6` для `v6.3.4a` / `v6.3.6a` и изолированный 5m тест `v4.6.2 + use_d1_boundary_v2=True` (строго без `tau > 1`) перед переключением LIVE.
13. **[Обновлено 2026-12-15] Декомпозиция ΔLL, 365-дневный pre-OOS аудит, Patch B (`v4.6.2b` + `v6.3.4b`) и прорыв на 10-дневном 5m sub-bar реплее (`feat/quant-upgrade-b`):**
    - **Декомпозиция ΔLL (`Dec 2–13`, `h=1h`, `n=294`, Murphy / Bröcker):**
      - **91% отставания от Polymarket — это `Resolution` (`μ`), а не калибровка (`σ`):** `ΔBS = +8.92` (`×1000`), из них `ΔRES = -7.23`, `ΔREL = +0.68`; `MAE(μ_mod) = 0.889°C` vs `MAE(μ_mkt) = 0.694°C`, при почти равной ширине `σ_mod = 0.97°C` vs `σ_mkt = 1.02°C`.
      - **`LOWEST` — доказанная альфа:** медианный `ΔLL = +0.0546`, `ExTop5% = +0.0509`, `LOP(w*=0.33) = +0.0522 (t = +1.78)`, на `US_LOWEST` `RES_mod = 38.83 > RES_mkt = 35.81`.
      - **`US_HIGHEST` (`ΔLL = -0.491`, `MAE 1.052 vs 0.729`) и `EU_HIGHEST` (`ΔLL = -0.316`, `MAE 0.771 vs 0.558`)** — главные источники просадки; в `BUY NO` входы прямо в рыночную моду (`dist=0`) и `dist=1` на `US/EU` давали `-9.4%..-13.2% ROI`, тогда как внешние фланги (`dist >= 2`) и `LOWEST/OTHER_INTL` давали `+6.8%..+9.3% ROI`.
      - **365-дневный pre-OOS аудит (`mos_history_365d.json`, `N = 27,141`, `<= 2026-11-24`):** подтверждена `tsEMOS AR(1)` автокорреляция остатков (`ALL r = +0.196, t = 30.3`; `LOWEST r = +0.192`; `EU_HIGHEST r = +0.170`; `DJF r = +0.224`) и сила атмосферных ковариат (`LightGBM` на хронологическом val `Sep–Nov 2026, N=6,373`: `US_HIGHEST MAE 0.918 → 0.847°C`, `LOWEST 0.932 → 0.884°C`).
    - **Что реализовано в `feat/quant-upgrade-b` (все флаги `default = False`, `v4.6.2`/`v6.3.4a` не затронуты):**
      - **Фаза 0 (инфраструктура, `+0` запросов Open-Meteo):** сдвиг порога свежести в [`direct_nwp.py`](../../backend/src/weather_quant/feeds/direct_nwp.py) `far_premarket_hours_to_close: 24.0 → 30.0` (убирает `3ч` устаревание в `h6..h1`); бесплатный парсинг `FF/DD/Td/PPPP/N/Rad1h` из уже скачиваемого `DWD MOSMIX_L` ([`mosmix.py`](../../backend/src/weather_quant/feeds/mosmix.py)) и `WDR/WSP/DPT/SKY` из уже скачиваемого `NOAA NBM NBS` ([`noaa_text.py`](../../backend/src/weather_quant/feeds/noaa_text.py), [`hub.py`](../../backend/src/weather_quant/feeds/hub.py)); бесплатный 20-членный shadow-коллектор `DWD ICON-D2-EPS` 2.2 km (`TMAX_2M/TMIN_2M` по 6ч блокам, декодирование икосаэдрической сетки `CLAT/CLON` с защитой `dist_km <= 10.0` и отсечением `EPWA`/`9999 K` в [`direct_nwp.py`](../../backend/src/weather_quant/feeds/direct_nwp.py)).
      - **Мозг `v4.6.2b` ([`student_t_emos.py`](../../backend/src/weather_quant/probability/student_t_emos.py), [`atmo_corrector.py`](../../backend/src/weather_quant/probability/atmo_corrector.py), [`probability/engine.py`](../../backend/src/weather_quant/probability/engine.py)):** строго-каузальный `use_tsemos_ar1` (`LOWEST phi=0.18`, `EU_HIGHEST phi=0.12`, клип `±2.5°C`); дормантные флаги `use_nbp_rel_spread=False` и `use_atmo_residual_lgb=False` (pre-OOS `<= 2026-11-24` LightGBM).
      - **Стратегия `v6.3.4b` ([`strategy/engine.py`](../../backend/src/weather_quant/strategy/engine.py)):** флаги `min_buy_no_dist_from_market_mode_by_segment`, `max_buy_no_center_disagreement_c_by_segment`, `buy_no_market_center_anchor_by_segment`; канонический манифест **`kelly-multi-strict-v6.3.4b`** (= победитель `F4`: `US/EU dist >= 2` & `|Δμ| <= 0.8°C`, `LOWEST/OTHER_INTL dist >= 1`, `premarket_flb_max_buy_no_price = 0.88`, `40%` резерв).
    - **Финальный контрольный 10-дневный 5m sub-bar турнир (`Dec 2–6` + `Dec 9–13`, `7.92M` книг, `40%` резерв если не указано иное):**
      - `v4.6.2 + v6.3.4` *(старый LIVE)*: `Dec 2–6: -$12.53 (Set -$7.03)` | `Dec 9–13: -$2.81 (Set -$5.15)` | **10d: `Net -$15.34`, `Set -$12.18` (`-$0.36/сд.`)**.
      - `v4.6.2a + v6.3.4a` *(база `a`)*: `Dec 2–6: -$10.25 (Set -$1.73)` | `Dec 9–13: -$9.16 (Set -$11.58)` | **10d: `Net -$19.41`, `Set -$13.31` (`-$0.22/сд.`)**.
      - `v4.6.2a + v6.3.4b-f1` *(блок моды, ≤70¢)*: `Dec 2–6: -$10.91 (Set +$2.47)` | `Dec 9–13: -$9.16 (Set -$11.58)` | **10d: `Net -$20.07`, `Set -$9.11`**.
      - `v4.6.2b-ar1 + v6.3.4b-no70` *(F4 с крышкой ≤70¢)*: `Dec 2–6: -$6.87 (Set +$0.76, P>0=23%)` | `Dec 9–13: -$1.94 (Set -$4.29, P>0=44%)` | **10d: `Net -$8.82`, `Set -$3.53` (`-$0.11/сд.`)**.
      - `v4.6.2a + v6.3.4b-m4` *(якорь μ, ≤88¢)*: `Dec 2–6: -$5.03 (Set +$9.25, Sh +0.11)` | `Dec 9–13: -$3.10 (Set -$6.34, Sh +0.04)` | **10d: `Net -$8.13`, `Set +$2.91`**.
      - `v4.6.2b-lgb + v6.3.4b` *(только LightGBM, без AR1)*: `Dec 2–6: +$4.29 (Set +$11.17, DD $27.55)` | `Dec 9–13: +$6.61 (Set +$3.66, DD $12.84)` | **10d: `Net +$10.90`, `Set +$14.83` (`+$0.24/сд.`)**.
      - `v4.6.2b-ar1-lgb + v6.3.4b` *(AR1 + LightGBM w=0.50)*: `Dec 2–6: +$6.41 (Set +$13.28, DD $28.12)` | `Dec 9–13: +$6.75 (Set +$3.80, DD $12.84)` | **10d: `Net +$13.16`, `Set +$17.09` (`+$0.28/сд.`)**.
      - `v4.6.2a + v6.3.4b`: `Dec 2–6: +$6.46 (Set +$12.36, Sh +0.37, P>0=73%)` | `Dec 9–13: +$7.82 (Set +$4.88, Sh +0.42, P>0=68%, DD $13.91)` | **10d: `Net +$14.28`, `Set +$17.24` (`+$0.27/сд.`)**.
      - `v4.6.2b-ar1 + v6.3.6b` *(v6.3.6a + F4)*: `Dec 2–6: +$6.94 (Set +$12.83, DD $24.15)` | `Dec 9–13: +$8.02 (Set +$5.07, DD $13.71)` | **10d: `Net +$14.96`, `Set +$17.90` (`+$0.29/сд.`)**.
      - `v4.6.2b-ar1 + v6.3.4b-r25` *(резерв 25%)*: `Dec 2–6: +$8.79 (Set +$14.69, DD $27.94)` | `Dec 9–13: +$7.34 (Set +$4.39, DD $14.20)` | **10d: `Net +$16.13`, `Set +$19.08` (`+$0.29/сд.`)**.
      - **`v4.6.2b (ar1) + v6.3.4b` 🏆 (БЕЗОГОВОРОЧНЫЙ ПОБЕДИТЕЛЬ):** `Dec 2–6: +$12.76 (Set +$18.67, Sh +0.49, P>0=90%, DD $22.58, 13/17 ст.)` | `Dec 9–13: +$7.99 (Set +$5.04, Sh +0.42, P>0=68%, DD $13.74, 8/12 ст.)` | **10d: `Net +$20.75` (`+$36.09` vs LIVE, `+$40.16` vs `a`-база), `Set +$23.71`, `+$0.38/NO-сделку (N=62)`, `21/29 (72%)` прибыльных станций, минимальный MaxDD!**
    - **Анатомия сделок победителя (`v4.6.2b + v6.3.4b`, 58 закрытых позиций за 10 дней):**
      - По цене входа NO: `45–65¢`: `+$7.82` (`6W/3L`), `65–75¢`: `+$9.29` (`17W/6L`), **`75–82¢`: `+$14.96` (`17W/2L, 89.5% WR!`)**, `82–88¢`: `+$0.85` (`6W/1L`). Именно крышка `88¢` поверх блока моды открыла зону `75–82¢`, без которой `no70` уходит в `-$8.82`.
      - По сегментам: `OTHER_INTL_HIGHEST +$27.58` (`31W/6L`), `LOWEST +$6.72` (`12W/5L`), `EU_HIGHEST +$2.04` (`2W/0L`), `US_HIGHEST -$3.42` (`1W/1L`, фильтр флангов отсёк почти все ловушки US/EU).
      - По типу выхода: `SETTLED_WIN +$40.03 (24)`, `TAKE_PROFIT +$28.03 (23, 22W/1L)`, `EARLY_EXIT -$7.40 (5)`, `SETTLED_LOSS -$27.72 (6, всего 10.3% полных стопов)`.
    - **Честные отклонения (KILL / DORMANT):**
      - `EU_HIGHEST ICON-D2` перевзвешивание (Фаза 1.3): `-0.0004°C` на `Sep–Nov` val (`n=727`) — `v4.6.2` уже отдаёт `ICON` 59.4% и `icon_d2` вес `0.7406` -> **KILL**.
      - `use_nbp_rel_spread`: ухудшил `Dec 2–6` (`+$11.09 / DD $28.38`) -> **DORMANT (`False`)**.
      - `use_atmo_residual_lgb`: обучен на остатках `old3`, а в архивах `Dec 2–13` атмосферные ковариаты (`wind/RH/pressure`) были `NaN`, поэтому добавил шум поверх `v4.6.2b-ar1` (`+$13.16 / DD $28.12` vs `+$20.75 / DD $22.58`, хотя улучшил `MkCLV30` на `+0.5–0.8¢`) -> **DORMANT (`False`)** до накопления живых ковариат Фаз 0.2–0.4 и переобучения на остатках `v4.6.2b`.
      - `v6.3.4b-no70` (`-$8.82`), `v6.3.6b` (`+$14.96`), `v6.3.4b-r25` (`+$16.13, DD $27.94`) -> **KILL** (проиграли каноническому `v6.3.4b` с `40%` резервом и `<=88¢`).
14. **[Обновлено 2026-12-15] Patch C / V5 R&D (проверено и отклонено — код не влит в `main`):**
    - **Что проверили в изолированном worktree `feat/quant-v5-c` (0 байт GRIB2 на диске):**
      - Потоковый RAM-аудит `ECMWF AIFS-ENS` (51 член), `NOAA AIGEFS` (31 член), `source.coop/dynamical/dwd-icon-grib` (`ICON-EU`) и `NOAA RRFS 3 км` на `Dec 2–13`: в чистом `Brain-Only` модуляция `σ` через AI-ансамбли дала `ΔdLL = +0.015..+0.025 nats` (`EU corr(std, |err|) = +0.504`), а `00Z` 3ч `ICON-EU`/`RRFS` уступили свежему `h1 v4.6.2`.
      - `Full-v4.6.2b Residual LightGBM` (365d pre-OOS `<= 2026-11-24`): на `Sep–Nov` val (`N=6,373`) улучшил `MAE 0.8109 → 0.7974°C`, но обучался без живых якорей `NWS/NBM/LAMP`.
      - Стратегия `v6.3.4c`: сайзинг `0.6×` на `US/EU` и хвост `>=82¢`.
    - **Честный 10-дневный 5m sub-bar турнир (`Dec 2–6` + `Dec 9–13`, `40%` резерв):**
      - **`v4.6.2b + v6.3.4b` (текущий LIVE) 🏆:** **`10d Net +$20.75`, `Set +$23.71` (`+$0.38/NO`), `MaxDD $22.58`, `21/29` ст. `+`** — остался непобеждённым.
      - `v4.6.2b + v6.3.4c`: `10d Net +$16.06`, `Set +$20.03`, `MaxDD $25.79` — хуже (урезание `>=82¢` `85.7% WR` срезало стабильные победы).
      - `v4.6.2c-aisig + v6.3.4b`: `10d Net +$10.69`, `Set +$17.10` (`Dec 2–6 Set +$21.87`, но `Dec 9–13 -$1.82` — расширение `σ > 1` снова раздуло `fair_NO` на волатильных днях).
      - `v4.6.2c-lgb + v6.3.4b`: `10d Net +$7.56`, `Set +$13.26`, `MaxDD $28.73` — двойная поправка поверх `NWS/NBM/LAMP`.
      - `v4.6.2c-full + v6.3.4c`: `10d Net -$4.02`, `Set +$9.55`.
    - **Решение:** **KILL / не вливать код в `main`**, временный worktree и ветка удалены, чтобы не плодить шумный код. Тезисы зафиксированы здесь: (1) любое расширение `σ > 1` опасно для `BUY NO`-стратегии; (2) дообучать ML-корректор имеет смысл только на живых остатках реального `v4.6.2b` (включая `NWS/NBM/LAMP`), а не на суррогате `365d` без якорей; (3) возвращаться к сайзингу `US/EU` только на свежем OOS `Dec 15+`.
15. **[Обновлено 2026-12-15] Аудит «скрытых гемов» (Спринты A, B, C по итогам `.scratch/hidden-gems-research/RESEARCH.md`):**
    - **Спринт A — Микроструктура и физические ловушки (`v6.3.4d` в изолированном `feat/gems-sprint-a`, точный 5m sub-bar `Dec 2–6` + `Dec 9–13` vs LIVE `v4.6.2b + v6.3.4b` `+$20.75` / `Set +$23.71` / `DD $22.58`):**
      - `stickout_rank` (ранжирование по кросс-бакетному оверраунду + отступ `1¢` при андерраунде `sum(mid) < 0.995`): улучшил `MkCLV30` на `+0.15¢` на обоих окнах (`-1.91→-1.76¢`, `-2.88→-2.73¢`) и чуть выиграл `Dec 9–13` (`+$8.15` vs `+$7.99`), но на `Dec 2–6` недобрал 3 плюсовых `NO`-фила (`44→41`) и проиграл **`+$8.20` vs `+$12.76`** (`10d Net +$16.35`, `Set +$19.21`, `MaxDD $24.44`) -> **❌ KILL**.
      - `obi_block` и `obi_step2` (защита по `OBI_YES > +0.75` и схлопыванию `ask_YES > 60%`): `obi_block` `Dec 9–13` `+$4.61` (`MkCLV30 -3.74¢`); `obi_step2` `10d Net +$11.69` (`Set +$14.59`, `DD $24.76`, `MkCLV30 -2.71¢ / -4.68¢`) — на `-$9.06` хуже LIVE (пассивные бид-стены ритейла на `YES` во флангах `75–82¢` NO — это наш выгодный контрагент, а не токсик) -> **❌ KILL**.
      - `lead_lag_2c` (`NegRisk` lead-lag cancel на 5m шаге) и `cold_pool_3c` (наземный METAR `FG/OVC001..008`): на `Dec 9–13` дали ровно `+$7.99 / +$5.04 / DD $13.74 / -2.88¢` (чистый no-op: существующие `edge < req_edge`, `dist_from_mode` и `F4` US/EU-фланги уже закрывают эти кейсы) -> **❌ KILL**.
    - **Спринт B — Новые источники и пропущенные рынки (живые проверки API + исторический аудит):**
      - `IEM GFS MOS (MAV)` (`N=197` US-событий `Dec 2–13`, строго до полуночи): `MAE 1.456°C` (`bias +0.766°C`) против нашего `v4.6.2` **`0.921°C`** (`bias +0.075°C`); оптимальный вес бленда = **`0.00`** на обоих полюсах (наш `NBS/LAV/NWS Gridpoints` стек полностью перебивает) -> **❌ KILL**.
      - `NWS AFD` (`afd_bust_risk`, `N=71` US-событий `Dec 9–13`): инвертированный знак (`hits >= 3`: `mean |err| = 0.556°C` vs `hits < 3`: `0.991°C`, т.к. синоптики WFO уже заложили предупреждения в `NWS Gridpoints`) -> **❌ KILL**.
      - **Гонконг (`$58,829/сут` объём, `$231/сут` `clobRewards`, `HIGHEST` + `LOWEST`):** критическая находка — рынок резолвится **НЕ по аэропорту `VHHH`** (разница с `VHHH` в момент живой проверки составляла `1.0°C`!), а по городской обсерватории **Hong Kong Observatory (`HKO`, WMO `45005`, `0.1°C`)**, из-за чего он корректно попадает в карантин `ADR-0001` (`NON_METAR_AUTHORITY`). При этом официальный бесплатный API `HKO Open Data` (`data.weather.gov.hk`, `HTTP 200`, `2.9–4.9 КБ`) даёт точные 10-мин наблюдения, 9-дневный прогноз и `CLMTEMP` до `0.1°C` — **реальная точка роста V2 через отдельное решение `ADR-0006` (поддержка HKO-авторитета, без фальшивого маппинга на `VHHH`)**.
      - **`0.1°C` интрадей-датчики `JMA AMeDAS 44166` (`RJTT`) и `Singapore NEA S24` (`WSSS`):** подтверждено живой сверкой `HTTP 200` точное совпадение округления с `Routine METAR` (`7.5°C → 8°C` на `RJTT`, `27.7°C → 28°C` на `WSSS`) с форой `10–25 мин` до `:00/:30` METAR (`< 0.05 МБ/сут`, `+0` Open-Meteo).
    - **Спринт C — `clobRewards` (`$5,883/сут` на `480` бакетах) и симулятор Bounded Avellaneda-Stoikov MM (`4` полных архивных дня, `N=351..439`):**
      - Наивный `±2¢` AS-MM (`$10/д` пул): `Trading -$754.00 + Rewards +$278.11 = NET -$475.89` (`-$1.36/бакет-день`, WR `41.3%`) — adverse selection сносит награды.
      - Глубокий `3.0–3.5¢` за очередью (`$15/д` пул, blackout auto-cancel): `Trading -$258.08 + Rewards +$157.11 = NET -$100.97` (`-$0.23/бакет-день`, WR `68.6–76.8%`, редкие удары до `-$9.65`).
      - **Найден точный порог окупаемости:** двусторонний MM убыточен на средних пулах `$10–$15/сут` и выходит в плюс (`~+$0.50..+$1.50/бакет-день`) **только на ультра-жирных пулах `>= $45–$50/сут`** (`houston $79/д`, `warsaw $73/д`, `austin $70/д`, `miami $65/д`) при субсекундной WS-отмене и выделенном капитале `$160–$250+` (отложено до роста банкролла).
    - **Итог:** временная ветка и worktree `feat/gems-sprint-a` удалены; LIVE чемпион **`v4.6.2b + v6.3.4b`** остался непобеждённым (`10d Net +$20.75`, `Set +$23.71`, `MaxDD $22.58`). Реально перспективными для следующего шага остаются: (1) ожидание **Google DeepMind WeatherNext 3**; (2) подключение **Hong Kong Observatory (`HKO`, `$58.8k/сут`)** через `ADR-0006` + `0.1°C` интрадей-датчики `RJTT`/`WSSS`; (3) живое накопление свежего OOS `Dec 15+` на текущей системе.
16. **[Обновлено 2026-12-17] 20-дневный аудит всех 10 мозгов (`BUY NO`-метрики), 14-дневная 5m-дуэль, инцидент `RCSS` и фикс памяти RAM:**
    - **Почему улучшения `ΔLL` часто роняли `BUY NO PnL`:** расширение `σ > 1` улучшает `Log-Loss` на 1% хвостах, но переливает массу из центра во фланги, занижая `fair_NO` в золотой зоне `75–82¢` и срезая лучшие сделки. Для первичного скрининга мозгов введены 4 `BUY NO`-метрики: `Flank Binary LL (45–88¢)`, `Edge Calibration (Mean fair_NO vs Realized WR)`, `Knockout Rate @ 75–88¢`, `Segment MAE(μ) (OTHER_INTL/LOWEST) + Proxy Settled EV`.
    - **20-дневный аудит 10 мозгов (`Nov 26 – Dec 15`, `n=556`) + 14-дневная точная 5m-дуэль (`Dec 2–8` + `Dec 9–15`, `10.56M` стаканов, включая новые дни `Dec 7–8` и `Dec 14–15`):**
      - Старый `emos-student-t-v2` на боевых днях с shadow-фидами (`Dec 2–8`) в 3× слабее современных (`ProxyEV +$26.19` vs `+$64–$75`).
      - В реальном 5m реплее `Dec 9–15` провалились `v4` (`Set -$1.82`) и `v4.7.1` (`Set -$0.76`).
      - Финальная 14-дневная 5m-дуэль на `v6.3.4b`: **`emos-phys-ai-v4.6.2b` 🏆** взял **`14d Settled +$20.89`** (`Dec 2–8 +$16.25 / DD $22.58`, `Dec 9–15 +$4.64 / DD $19.13`, `N=92`) против **`emos-phys-ai-v4.4`** **`+$0.27`** (`Dec 2–8 -$6.57 / DD $31.71`, `Dec 9–15 +$6.84 / DD $14.85`, `N=87`; на `Dec 2–8` `v4.4` залез в опасные `45–65¢`: `21` вход против `12` у `v4.6.2b`). LIVE **`v4.6.2b + v6.3.4b`** подтверждён как безоговорочный лидер.
    - **Диагностика `Model Calibration Audit` (`probability/calibration.py`):** обнаружен баг часовых поясов (`dedupe_by="station_day"` оставляет `23:55Z`, занижая тиры Азии/Океании на 18–24ч); сама торговля этим не затронута. Статичные тиры `S/A/B/C/D` по абсолютному `MAE` нельзя использовать для блокировки ставок (деньги делаются на разнице с рынком, а не на абсолютном `MAE`).
    - **Наблюдение по живому `RCSS Dec 16 25°C` и чек-лист недельного OOS-разбора (`.scratch/oos-weekly-audit/CHECKLIST.md`):** зафиксировано два пункта на аудит через 7 дней (`Dec 16–22+`): (1) проверить таймлайн всех `ORDER_PLACED / CANCEL / EARLY_EXIT` относительно кривой `P10–P50–P90` и выхода `METAR`, особенно утреннюю панику `early_exit_min_local_hour_highest = 9.0` (`09:00–11:00` до пика); (2) приоритетный пересчёт событий с открытыми позами/ордерами при холодном старте `runtime.py`.
    - **Оптимизация RAM бэкэнда (`fbbc7e2` + напоминание на 28 дек):** устранён двойной пик `6.8 ГБ` при перечитке `45d` `_hist_ensembles_cache` (TTL `120 мин` + сброс старого списка до загрузки нового + `pa.default_memory_pool().release_unused()`, `284` backend + `22` frontend тестов). Долгосрочный **Вариант Б** (лёгкий инкрементальный кэш `DailyBiasObservation` `< 5 МБ` вместо сырых `EnsembleSnapshot` → `~0.4–0.5 ГБ` RAM навсегда) оформлен в `.scratch/ram-optimization-variant-b/SPEC.md` с напоминанием в автоматизации `WeatherQuant RAM Optimization Reminder` на 28 декабря.
17. **[Обновлено 2026-12-20] Релиз и промо в бумажный LIVE стратегии `kelly-multi-strict-v6.5.0` (`no_tp` + `symF4` + коридор `70–84¢`, коммиты `011ec21`, `1803a37`, `5aaf5c9`):**
    - **Почему имя `v6.5.0`:** имя `kelly-multi-strict-v6.3.5` уже было занято в БД и тестах (`test_34`, от 7 дек, база для `v6.3.6`/`v6.4.1`), поэтому новый релиз-кандидат из Предложения №4 оформлен как `kelly-multi-strict-v6.5.0` с сохранением 100% иммутабельности старых версий, `40%` резерва и `stale_feed_seconds=30` для LIVE.
    - **Честный 15-дневный 5m baked A/B (`Dec 2–17`, `--stale-feed-seconds 900`, побитовая верификация чистого манифеста `v6.5.0` без overrides):**
      - `v4.6.2b` + `V0_base` (`v6.3.4b`): `Raw -$42.12`, `Settled -$35.70`, `MaxDD $37.02`, `Ret/DD -1.14`, `122/72` buys/sells, `MkCLV30 -2.15¢`.
      - **`v4.6.2b` + `kelly-multi-strict-v6.5.0` (`V6`, `EARLY_EXIT` ON) 🏆:** **`Raw +$12.04212`**, **`Settled +$14.106`**, **`MaxDD $17.32642`**, `Ret/DD +0.695`, `Sharpe +0.281`, `73/18` buys/sells, `MkCLV30 -1.81¢` — **3 из 3** пятидневок лучше `V0`, суммарный прирост **`+$54.16` Raw / `+$49.81` Settled** при двукратном падении `MaxDD` (100% побитовое совпадение чистого манифеста с `V6_no_tp_70_84_symF4` из `baked_ab_dec2_17_v462b_stale900_v635_matrix.json`).
      - `v4.6.2b` + `V7` (`disable_early_exit=True`): `Raw +$15.56`, `Settled +$17.52`, но `MaxDD $21.92 > $20` (не прошёл Gate A; `EARLY_EXIT` спас `+$6.43` Settled и `$4.59` DD на `Dec 12–17`). `V8` (`modefix`) дал нулевой эффект — удалён.
      - **Кросс-проверка на втором мозге `emos-phys-ai-v4.6.2c` (`Dec 2–17`, `stale=900s`):** `V0` (`-$30.03` Set, `DD $31.35`) → **`V6` (`+$4.31` Set, `DD $16.88`, `+$34.34` прирост)** — и здесь `V6` побил `V7` (`+$3.22` Set, `DD $21.77`) сразу по обеим метрикам.
    - **Пойманные и закрытые баги в процессе запуска LIVE:**
      - `OTHER_INTL_LOWEST` vs `ASIA_OTHER_LOWEST` в `engine.py` (`region_of_station` возвращал `ASIA_OTHER`, оставляя не-US/EU `LOWEST` без mode-guard при отсутствии ключа `"LOWEST": 1`) — исправлено + покрыто `test_46`.
      - `runtime.py` (`011ec21`): `strategy_engine.run_cycle()` теперь получает только `active_events` + просроченные события с открытыми позициями/ордерами (перестал гонять `1 411` завершённых рынков с ноября и раздувать `strategy_audit_log`).
      - Атрибуция кросс-стратегийных выходов (`5aaf5c9`): `_manage_exit` тегирует `SELL`-сигналы, ордера, `DUST_TAKER_EXIT` и `CANCEL_EXIT` значением `pos.strategy_version`, чтобы закрытие наследуемых позиций `v6.3.4b` не портило чистую OOS-статистику `v6.5.0` и не оставляло ордеров-сирот (покрыто `test_46`).
    - **Статус:** `kelly-multi-strict-v6.5.0` прошла **Gate A** и активирована в бумажном LIVE (`emos-phys-ai-v4.6.2b + kelly-multi-strict-v6.5.0`) для накопления чистого forward OOS `Dec 20+` на минутном архиве (Gate B для реала остаётся открытым до нового OOS + подтягивания `MkCLV30` новым мозгом).
18. **[Обновлено 2026-12-21] Google DeepMind WeatherNext 3 (`weathernext_3_0_0_0p05deg` 5 км `station-head`) — строгий Phase 0 каузальный аудит (`754f97c`):**
    - **Инфраструктура доступа (`$0`, `Community Tier`, `0 Б` на диске):** получено одобрение Google WeatherNext; подтверждён полный доступ ко всем 4 Earth Engine коллекциям (`weathernext_3_0_0_0p05deg` 5 км 12 бэндов, `weathernext_3_0_0_0p1deg` 11 км 114 бэндов, `weathernext_2_0_0` 64 члена, `weathernext_2_0_0_mean`). Один батч `sampleRegions()` на все **56/56 станций × 48 часов × 6 квантилей** (`mean, p10, p25, p50, p75, p90`) выполняется за **`10.77с`**. Создан изолированный opt-in shadow-клиент `backend/src/weather_quant/feeds/weathernext.py` (боевую вероятность не трогает) + скрипт `scripts/research/benchmark_weathernext3.py` + 4 офлайн-теста (`test_48`).
    - **Реальный `pub_latency` (`ingestion_time_utc - start_time`):** эмпирически измерен по метаданным Earth Engine: **`min 6.35 ч` | `median 6.47 ч` | `max 6.81 ч`** — обязателен к строгому учёту (`ingestion_time_utc < local 00:00`), иначе `start_time <= cutoff` даёт ~6.5-часовую утечку.
    - **Прямой прогон 1 (сырой `ECMWF+GFS+ICON` vs сырой `WN3 0p05deg`, `Dec 7–20`, `N = 552` станция-дней, 48 станций):** `Tmax MAE` упал с `1.176°C` до **`0.795°C`** (`-32.4%`), на `US` с `1.269°C` до **`0.605°C`** (`-52%`), на `HIGH_MAE_8` с `1.255°C` до **`0.578°C`** (`-54%`, `KDEN 1.838 → 0.377°C`), на `Tmin` победил `50/50` бленд (`1.202 → 0.987°C`).
    - **Строгий Phase 0 прогон 2 (`WN3 0p05deg` с `ingestion_time_utc < local 00:00` vs калиброванный LIVE `emos-phys-ai-v4.6.2b`, `Dec 7–20`, `N = 864` событий):**
      - **Точечный MAE и вероятностные скоры (`v4.6.2b` → `WN3` → `50/50` бленд):**
        - `ALL (864)`: `MAE 0.899 → 0.903 → `**`0.808°C`** (`-10.1%`), `Brier 0.723 → 0.716 → `**`0.689`**, `LogLoss 1.495 → 1.484 → `**`1.392`** (`-0.103 nat`!).
        - `HIGHEST (531)`: `MAE 0.874 → 0.818 → `**`0.753°C`** (`-13.8%`), `LogLoss 1.444 → 1.407 → `**`1.334`**.
        - `LOWEST (333)`: `MAE 0.940 → 1.038 → `**`0.896°C`**, `LogLoss 1.578 → 1.607 → `**`1.484`**.
        - `US_HIGHEST (154)`: `MAE 0.878 → `**`0.608°C`** (`-30.8%`), `LogLoss 1.421 → `**`1.157`** (`-0.264 nat`!).
        - `EU_HIGHEST (143)`: `MAE 0.771 → 0.721 → `**`0.666°C`**, `LogLoss 1.272 → 1.246 → `**`1.170`**.
        - `HIGH_MAE_8 (96)`: `MAE 0.761 → `**`0.575°C`** (`-24.4%`), `LogLoss 1.315 → `**`1.153`**.
      - **Нативные квантили `WN3 p10–p90` и калибровка хвостов (`<10¢` и коридор `v6.5.0` `NO 70–84¢`):**
        - Покрытие `p10–p90` на `ALL`: **`81.8%`** (при норме `80%`, `HIGHEST 84.0%`, `LOWEST 78.4%`, `US_HIGHEST 93.5%` — переуверенности нет).
        - `Tail < 10¢` (`n ≈ 6 642`): `v4.6.2b` `1.44% → 1.85%` (`+0.41%` недооценка риска хвоста) vs **`WN3` `1.73% → 1.78%` (`+0.05%`)**; `Tail 10–16¢`: `v4.6.2b` `+1.71%` vs **`WN3` `-0.31%`**.
        - `v6.5.0` коридор (`YES 16–30¢` / `NO 70–84¢`): **`WN3` `22.60% → 22.62%` (`+0.02%`)**; `Center >= 30¢`: `v4.6.2b` `-3.43%` (переуверен) vs **`WN3` `-0.15%`**.
    - **Архитектурный план и ограничения на следующий этап:**
      - **Целевая связка `$0`:** `WN3 0p05deg` (`μ + p10/p50/p90` как главный AI-якорь на ВПП в бленде с физическим `v4.6.2b`) + `WN3 0p1deg` (`low_cloud_cover`, `surface_solar_radiation`, `wind_speed_10m` **строго как фильтр режимов/инверсий, без раздувания `σ > 1`**) + **BigQuery Analytics Hub** для честного 60–90-дневного OOS-бэкфилла со строгим `ingestion_time_utc < local 00:00`.
19. **[Обновлено 2026-12-23] Эволюция стратегий `v6.5.1 → v6.5.3 → v6.5.4` под WN3-мозги (`v4.6.2b+wn3` и `v4.6.3a+wn3`) и сводка закрытых веток (5m baked replay, `stale=900s`, `$100`, `40%` резерв):**
    - **Что сработало и заморожено (`v6.5.3` и `v6.5.4`):**
      1. **`kelly-multi-strict-v6.5.3` (1 параметр поверх `v6.5.1`: `max_buy_no_center_disagreement_c_by_segment=0.8` на все сегменты `US/EU/OTHER_INTL/LOWEST`):**
         - Структурный эффект подтверждён на 3 мозгах: на 25-дневном окне `Nov 26 – Dec 21` (`v4.6.2b`) Settled вырос с `+$26.70` до **`+$38.77` (+45%)**, MaxDD снизился `$25.29 → $23.24` (лучше в 4/5 недель, DD лучше/равен в 5/5 недель); на `v4.6.3a+wn3` (`Dec 7–21`) — `+$11.32 → +$15.78` (`Ret/StDD 0.44x → 0.57x`).
      2. **`kelly-multi-strict-v6.5.4` (1 параметр поверх `v6.5.3`: `high_mae_highest_stations=[]`):**
         - WeatherNext 3 радикально вылечил MAE 5 legacy US-станций (`US_HIGHEST +0.227 nats`), поэтому до-WN3 штрафной список `high_mae_highest_stations` стал устаревшим.
         - На `Dec 7–21` (`$100`, `40%` резерв, без `cluster_cap`) `v6.5.4` — безусловный лидер на **обоих** WN3-мозгах (все 3 недели в плюсе):
           - `v4.6.2b+wn3`: `v6.5.3` (`Set +$11.67`, `Raw +$0.44`, `StDD $30.38`, `Ret/DD +0.38x`) → **`v6.5.4` (`Set +$15.18`, `Raw +$8.15`, `StDD $24.54`, `Ret/DD +0.62x`, KO `18.2%`, CLV `-1.98¢`)**.
           - `v4.6.3a+wn3`: `v6.5.3` (`Set +$15.78`, `Raw +$6.92`, `StDD $27.91`, `Ret/DD +0.57x`) → **`v6.5.4` (`Set +$17.41`, `Raw +$12.48`, `StDD $24.31`, `Ret/DD +0.72x`, KO `17.9%`, CLV `-2.05¢`)**.
    - **Ключевые структурные инсайты (что поняли за серию прогонов):**
      1. **Скрытый защитный потолок `83¢` через `min_entry_shares = 6.0`:** при `max_bucket_usd = $5.00` ограничение `min_entry_shares = 6.0` математически отсекает входы дороже `$5/6 = 83.3¢` (`ORDER_SHARES_BELOW_MIN`). Снижение до `5.0` (формальный минимум CLOB) на обоих WN3-мозгах открыло `+3..+4` нокаута на пограничных `84¢` входах (`v4.6.2b+wn3`: `+$15.18 → +$10.55`; `v4.6.3a+wn3`: `+$17.41 → +$5.50`). **`min_entry_shares = 6.0` — полезный защитный фильтр, не снижать.**
      2. **Почему доля `US/EU` мала (`~2–5%`) — дело НЕ в дефиците кэша от Азии:** даже на `$1000` безлимите (`0%` резерв) `US/EU` дали всего `5/105` позиций. На эффективных `US/EU` рынках бакеты с `dist >= 2` уже торгуются по `85–94¢` NO (выше коридора `70–83¢`).
      3. **Зона `0.84–0.90` на безлимите vs на рабочем `$100` портфеле:** на безлимите (`$1000`, `0%` резерв) сделки `0.84–0.90` в `dist >= 2` (`LOWEST + US_HI + EU_HI`) имеют `100%` WR (`7W/0L`, ROI `+12.5%` на `462b+wn3`; `6W/0L`, ROI `+14.8%` на `463a+wn3`). Однако на реальном `$100` портфеле (`$60` рабочий пул) каждая такая сделка морозит `$5` ради `+$0.60..+$0.75` и **вытесняет** более доходные `70–83¢` входы (`+$1.00..+$2.10`), роняя итоговый Settled ещё ниже (`+$9.68 / +$2.89` на `462b`, `+$4.68 / +$2.70` на `463a`). Поднятие потолка выше `83¢` имеет смысл только при существенно большем свободном капитале (без конкуренции за пул).
    - **Закрытые ветки (повторно НЕ тестировать без смены парадигмы):**
      - `enable_synoptic_cluster_cap` (`$10 / $12 / $15 / $18`): на `v4.6.3a+wn3` уронил Settled `+$17.41 → +$11.73` (`cc15`) и `+$15.99` (`cc10`), долю US/EU заметно не поднял.
      - Укорочение `max_premarket_lead_hours` (`18h / 12h / 6h`): провалилось на OOS `Dec 17–21`.
      - Блокировка `EARLY_EXIT` до локальной полуночи (`V1_date_only`): потеряла `-$5.55` и `+4.59` MaxDD на `Dec 12–17` (запретила спасательный вечерний стоп `KLGA 12-14`).
      - Ослабление `dist >= 2` до `1` на `US/EU` (`v653_low_dist1` / `eu_low_dist1`): `+3..+7` нокаутов (`+$7.15` / `-$3.81`).
      - Ослабление `market_shrinkage` (`0.20 / 0.15`): просадка на `Dec 7–12` (`-$3.99` / `-$9.21`).
      - Снижение `min_edge` (`0.05 → 0.04`): паритет без прироста (`+$14.78` vs `+$15.18`).
      - Снижение `40% Intraday Cash Reserve`: главный ограничитель DD, не трогать.
20. **[Обновлено 2026-12-24] Промоут `emos-phys-ai-v4.6.2b+wn3 + kelly-multi-strict-v6.5.4` в Paper LIVE, 90d абляция Q1–Q4, открытие часовых публикаций GEE WN3 и регистрация opt-in кандидата №1 `emos-phys-ai-v4.6.2b+aicon+wn3` (`f3177b8`, `b9cd057`, `566b880`):**
    - **LIVE-статус и инфраструктура (`f3177b8`, `b9cd057`):**
      - Починена интрадей-перезапись `weathernext3_gee` при остатке `< 18ч` до конца локальных суток (`daily_extremes_c` в окне `D-1..D+2` + cold-start lookback); живой чек `dt=2026-12-24` подтвердил **`48/48` станций** на `HIGHEST` и `LOWEST` в интрадее и на `D+1` (`100%` коллекция `weathernext_3_0_0_0p05deg`).
      - Выровнен `wn3_cutoff_utc = 02:00 local` в `build_daily_bias_observations_from_history` (паритет с `day_cutoffs[d]`), сдвинута ночная компакция Parquet на `01:02Z`, добавлен 60-минутный троттлинг `direct_nwp`-only архивации в `runtime.py` (`Open-Meteo`/`WN3`/`MOSMIX_S` пишутся мгновенно) и очистка `cloud_cover` из 45d `_hist_ensembles_cache` (RAM упал с `6.70 ГБ` до `~0.49 ГБ`).
      - **Ключевое открытие по GEE WN3:** в реальном LIVE `weathernext_3_0_0_0p05deg` публикуется **каждый час** (лаг `~6.4–6.6ч`, 25 уникальных циклов за `dt=2026-12-23/24`), а не раз в 6 часов. Просадка `CLV30 ≈ -2.0¢` на оффлайн-бэктесте `Dec 7–21` была артефактом 6-часовой выгрузки (`ing_age >= 2ч` → `-2.7¢`, тогда как при `ing_age < 2ч` было `-0.44¢`, `KO 5.9%`, `+$19.27`). Костыль `B7_fresh`/age-decay отменён.
    - **90-дневная абляция Q1–Q4 (`Oct 5 – Nov 30`, `n=5,472` + `Dec 1–19`, `n=1,824`) и закрытие ветки `v4.6.3a` (`Drop-1`):**
      - **`Drop-1` (`enable_phase0_drop1_cleanup=True`) поверх WN3 ВРЕДИТ:** `-0.0126` BktLL на Pre-Dec (минус и в H1 `-0.0108`, и в H2 `-0.0142`), и особенно бьёт по `OTHER_INTL_HIGHEST` (`-0.0258` BktLL, `MAE +0.0072°C`). **Ветка `v4.6.3a` с `Drop-1` закрыта.**
      - **98% реального прироста даёт один слот `dwd_aicon_global_native` (`AICON`):** `+0.0095` BktLL на Pre-Dec (`H1 +0.0050`, `H2 +0.0139`, `Asia +0.0134`), `+0.0147` на Dec. Остальные D0-слоты (`WN2`/`D2_EPS`/`AIFS_ens`) поверх WN3 дают ~0 эффекта.
      - **Q3 (Азия `OTHER_INTL_HIGHEST`):** `W1` (`w=0.35`), `B5_dtr`, `B6_ada`, `B4_taf` и доп-дропы LOO отклонены; умеренный резерв по весу — `w_asia=0.60, hl=14d` (`+0.0029..+0.0039` BktLL).
      - **Q4 (`BUY YES` Stage 3):** `US/Asia/LOWEST` не готовы (`ROI -22%..-49%`); `EU_HIGHEST` (`+6.49%`, `35–55¢` `+17.1%`) держится на 6 сделках `LIMC/LTFM` — отложено до 14+ дней Блока C.
    - **Кандидат №1 — opt-in манифест `emos-phys-ai-v4.6.2b+aicon+wn3` (`is_active=False`, LIVE не трогаем до 5 января):**
      - Состав: `v4.6.2b+wn3` + `enable_asia_aicon_only=True` + `enable_layer0_warmstart=True` (строго без `Drop-1` и без `WN2`/`D2_EPS`/`AIFS_ens`; побитовый 0-diff на US/EU и на всех legacy-слотах `v4.6.2b`, `0` нарушений каузальности).
      - Результаты на `Dec 17–21` (`v6.5.4`, где `AICON` реально есть в архиве): **`Settled +$8.30` vs LIVE `+$7.39`**, **`Raw +$2.00` vs `-$1.00`**, **`MaxDD $19.28` vs `$22.92`**, `KO 5/29`, `h1 OTHER_INTL_HI +0.0131 dLL`, `probe-neutral OTHER_INTL_HI +6.39%` vs `+5.29%`; на свежих `Dec 20–23` (`48/48` реального `AICON`, `n=384`): `ALL MAE -0.0056°C`, `BktLL +0.0101` (`LOWEST +0.0196`).
      - **План на 5 января (автоматизация `Phase 2 Block C — 14d Full Audit & Forward OOS`):** к 5 января у NEW-15 накопится `19` живых дней `AICON` (полный прогрев EWMA) и 2 полных 60с недельных бандла (`Dec 21–Jan 4`) — сравниваем `v4.6.2b+wn3` vs `v4.6.2b+aicon+wn3` на `v6.5.4` и добавляем победителей Блока C (`MOSMIX_S`, `ECMWF mx2t3`, `ICON-CH1`, `MET Norway`, `AMeDAS/NEA`) **поверх `v4.6.2b+aicon+wn3`**.
21. **[Обновлено 2026-12-26] Стабильность RAM/asyncio, мозг `emos-phys-ai-v5-beta1`, стратегия `v6.6` (`P4_in_edge7` / `L4a_depth_top3`), свежий 60s бандл `Dec 21–26` и форензик интрадея/хвостов (ветка `feat/ram-asyncio-stability`, артефакты в `.scratch/brain-v5-wn3spread/`, `.scratch/brain-v5-c2/`, `.scratch/v66-lowest-ab/`):**
    - **Инфраструктура, RAM и UI (`a6ee853`, `9e9120c`, `af040b9`, `f3667cb`, `5138dc2`):**
      - Потоковая загрузка + `array('d')`-компакция строго внутри `_hist_ensembles_cache` + `HIST_BIAS_DIRECT_NWP_KEYS` + вынос расчётов в `asyncio.to_thread` + активная подписка CLOB WS: RAM упал с `7.36 ГБ` до `~1.0–2.4 ГБ`, `stale books` `72% → 0.4%`, `METAR` лаг `34 мс`, `0` обрывов `keepalive ping timeout`. Также добавлена 0-diff компакция при чтении ансамблей в реплей-пекаре (`test_44` 100% pass).
      - В X-Ray добавлены переключатель `YES Edge | NO Edge` (дефолт `YES`), янтарная полоска Market Mode и на графике `EnsembleFanChart` — чипы `WN3` + `MKT` и пунктир/усик `WN3 P10–P90`.
    - **Мозг `emos-phys-ai-v5-beta1` (90-дневка `Oct 5–Dec 19`, `N=7,296` + свежий 60s OOS `Dec 21–25`, `N=310`):**
      - Состав: `v4.6.2b+aicon+wn3` + `C2_LOWEST` (`wn3_w=0.62`, `post-WN3 AR(1)=0.18`, `DTR+spread` корректор) + односторонний `WN3 Tail-Guard` на `HIGHEST` (`σ = max(σ_M0, 0.75·wn3_std)`) + `US Midnight Cold-Front Anchor Guard`.
      - **90d строго каузально (`N=7,296`, NLL ниже = лучше):** `v4.6.2b+wn3` `1.3693` → LIVE `v4.6.2b+aicon+wn3` `1.3588` → **`v5-beta1` `1.3411` (`-0.0176` vs LIVE, победа `9/9` срезов!)**: `H1 -0.0188`, `H2 -0.0127`, `Dec -0.0231`, `HIGHEST -0.0063` (`US/EU/Asia` все в плюс), **`LOWEST -0.0289` (`MAE 0.777→0.740°C`)**, `Cat<5% 2.73% → 2.32%` (`-15%`).
      - **Свежий 60s OOS (`Dec 21–25`, `N=310`):** LIVE `1.4469` → **`v5-beta1` `1.4378` (`-0.0091`)**, на **`LOWEST` `1.5698 → 1.5401` (`-0.0297`)**, `Brier 0.6968 → 0.6934`, `Cat<5% 7.74% → 6.77%`. На чистом окне с живым `WN3 p10/p90` **`Dec 23–25` (`N=216`, 144 `HI` + 72 `LO`)**: **`BOTH 1.4802 → 1.4615 (-0.0187)`**, **`HIGHEST 1.4433 → 1.4373 (-0.0060)`**, **`LOWEST 1.5539 → 1.5098 (-0.0440, Tail<10¢ -18.6%!)`** — попадание 1-в-1 с 90-дневным прогнозом (0 оверфита).
      - **Отклонено в мозге (`KILL`):** сжатие `σ` (`M0r/M1/M2/M3`), `|wn3 - base|` в `σ`, `wn3_w=0.62` и `post-WN3 AR(1)` на `HIGHEST`, `Two-Scale` shrinkage, `50/50 split-CDF`, грубый `two_piece_t` / `wn3_skew` (`mvp_split_sigma*.py` подтвердил реальный перекос `KO` крыльев `+2.34 п.п.` в `M0`, но `G1_080_SKEW_103` дал лишь `+0.0017` BktLL — в мозг не тащим).
    - **Кандидаты стратегии `v6.6` на `Dec 7–21` (`v4.6.2b+wn3`, `stale=900s`, `.scratch/v66-lowest-ab/ab_pure_alpha_and_synergy_dec7_21.json` и `.scratch/brain-v5-wn3spread/`):**
      - **`P4_in_edge7` (`+2¢` к `min_edge` внутри усика `[WN3 p10, WN3 p90]`):** 100% подтверждённая структурная альфа на **обоих** треках — безлимитном `$1000×0.02` (`CLV_ALL -1.86→-1.44¢`, `CLV_LO -1.42→-0.51¢`, `StDD $29.08→$26.92`) и боевом `$100` (`Set +$15.18→+$19.19`, `Raw +$8.15→+$12.59`, `StDD $24.54→$19.61`, `Ret/DD 0.62→0.98`, `CLV_LO -0.22¢`). Все жёсткие блоки усика (`P1/P2/P3`) → **KILL**.
      - **`L4a_depth_top3` (глубина топ-3 уровней `>= $5` на `LOWEST` при сохранении `spread <= 15¢`):** чистая альфа на `$1000×0.02` `+$3.08` (`0` KO, `HIGHEST` 0-diff), но на `Dec 7–21` был жёлтый флаг `CLV_LO = -3.43¢`; в паре с `P4` на `$100`: `Set +$21.65`, `Raw +$14.79`, `StDD $19.61`, `Ret/DD 1.10`. Расширение спреда `LOWEST` (`L1/L7/L8` `25–30¢`, плодят зомби-ордера и кэш-голод `HIGHEST`) и шаг в спред (`L2a`) → **жёсткий KILL**.
      - **Открытие про масштабирование слотов (`$100` vs `$1000×0.02`):** на `$100` (`12` слотов) `V0` дал `+$15.18` (`85` сделок), а на безлимите — `+$4.96` (`108` сделок): `23` «лишние» сделки принесли `-$10.22`. При росте банка до `$200+` держать кап одновременных слотов (`~12–14`) и масштабировать размер билета, а не раздувать слоты вслепую.
      - **`W1_brk_edge6` / `W3_brk_dist2_all` (асимметрия крыльев):** `W1` (`+1¢` на breakout) мягкий защитник (`Raw +$14.99`, `CLV -1.90¢`; в комбо `P4+L4a+W1` `Set +$22.89`, `KO 15.9%`), `W2_brk_cap80` (`DD $31.77`) → **KILL**.
    - **Запечён свежий 60s бандл `replays/bundles/2026-12/2026-12-21_to_2026-12-26` (`13.04M` сырых стаканов, `1,221` тик, `720` событий, 3 мозга `159,311` ключей) и проведён девственный 60s Forward OOS-экзамен (`stale=900s`, `$100`, `40%` резерв, `.scratch/brain-v5-wn3spread/oos_dec21_26_exam_results.json`):**
      - `LIVE_v654` (`aicon+wn3` + `v6.5.4`): `Set +$6.57`, `Raw +$5.79`, `DD $18.32` (`Set/DD +0.36`), `KO 17.9%` (`7`), `CLV -2.25¢` (`HI -2.51 / LO -1.03`).
      - `LIVE_P4`: `Set +$7.09`, `Raw +$6.31`, `DD $18.23`, `CLV -1.94¢` (`LO +0.65¢`).
      - `LIVE_L4a`: `Set +$13.06`, `Raw +$12.28`, `DD $18.84`, `KO 15.8%`, `CLV -1.91¢` (`LO -0.81¢` — красный флаг `CLV_LO` на 60s OOS НЕ повторился, но основной скачок `+$6.48` снова пришёлся на кэш-ротацию `HIGHEST`).
      - **`LIVE_P4_L4a` 🏆 (на текущем мозге):** `Set +$13.49` (`2.1×`), `Raw +$13.31` (`2.3×`), `DD $18.44` (`Set/DD +0.73`), **лучший `CLV` в таблице (`-1.59¢` ALL / `-1.92¢` HI / `+0.54¢` LO!)**, `LO 5 (+$4.81, 0 KO)`.
      - **`V5_v654` (`v5-beta1` + `v6.5.4`) 🏆 (лучший risk-adjusted в таблице):** **`Set +$13.35` (`2.0×`)**, **`Raw +$14.89` (`2.6×` — максимум!)**, **`DD $16.18` (`Set/DD +0.82` — максимум!)**, **`KO 15.4%` (`30W/6KO` — минимум!)**, `CLV -2.02¢`.
      - **`V5_L4a` (`v5-beta1 + L4a_depth_top3` без `P4`):** `Set +$14.02`, `Raw +$14.20`, `DD $16.58` (`Set/DD +0.85`), `KO 16.2%`, `CLV -2.17¢` (`LO 5 / +$3.79` — по `LOWEST` те же 5 сделок, разница `+$0.67` vs `V5_v654` — кэш-сдвиг `HI`, чуть хуже `Raw/DD/CLV`).
      - **`V5_P4_L4a` (`oos_dec21_26_exam_results.json`):** `Set +$5.65`, `Raw +$5.83`, `KO 20.0%` *(⚠️ **ВАЖНАЯ ОГОВОРКА:** в `oos_dec21_26_exam.py` индекс `P4` читал только `daily_extremes_c`, где на `Dec 23–25` было лишь `0/14/23` станций вместо полных `48/48` из `hourly_temp_c`, а диагностическая колонка `lo_pnl` засчитывала незакрытые `Dec 26` сделки — чистая перепроверка `P4 (+1¢/+2¢)` × `v5-beta1/LIVE` + `v6.5.5` + безлимит `U` запущена в `.scratch/v66-lowest-ab/ab_oos_dec21_26_clean.py`; на строки `V5_v654`, `LIVE_v654`, `V5_L4a` и `LIVE_L4a` баг `P4` не влиял)*.
      - **Контрольный прогон на строгом `stale=180s` (`oos_dec21_26_final_check.json`):** `V5_v654`, `V5_L4a`, `LIVE_v654`, `LIVE_P4_L4a` совпали с `stale=900s` **побитово `0-diff` до цента** — 60-секундный архив `Dec 21–26` полностью чистый. **Безусловный фаворит на текущий момент без усложнения стратегии:** **`emos-phys-ai-v5-beta1 + kelly-multi-strict-v6.5.4`** (`L4a` отложить на проверку с большей выборкой `LOWEST` 6 января).
    - **Два закрытых форензика исполнения (`Dec 22–26`, 60s архив → оба `KILL`):**
      1. **Интрадей экстренный Taker-стоп при скачке `p_YES`:** `0/5` спасённых нокаутов (`$0.00`). Наш бэкенд считает `fair_NO` за `2с`, но сам `aviationweather.gov` ретранслирует международные METAR (`WMKK`, `FACT`, `LLBG`, `RJTT`) с лагом `2.5–9.5 мин`, когда стакан Polymarket уже лежит на `1–6¢`. Живой замер `NOAA TGFTP` дал выигрыш лишь `0–20с` при худшей стабильности (`ReadTimeout`). Единственный реальный путь ускорения интрадея — локальные `0.1°C` датчики (`AMeDAS` Токио, `NEA S24` Сингапур, `HKO` Гонконг).
      2. **Премаркетный Taker-скальп `84–95¢` из `40%` кэш-щита (`Dec 22–25`, `288` событий):** `18/18` фильтров (даже `|Δμ|<=0.8°C`, `dist>=2..3`, `fair>=95–98%`) в жёстком минусе (`-$6..-$25`, `WR 64–80%`, `ROI -14..-46%`) из-за обратного adverse selection против информированных бидов на хвостах. **Щит `40%` не трогать.**

---

## Шаблон новой записи

```markdown
### EXP-XXX: <Короткое название гипотезы>

- **Дата:** YYYY-MM-DD
- **Контекст / проблема:** <Что наблюдаем в ошибках прогноза или исполнения>
- **Гипотеза:** <Если изменим X, ожидаем улучшение Y за счёт Z>
- **Что изменено:** `<Model Version>` / `<Strategy Version>`, ссылка на коммит
- **Окно Replay:** `YYYY-MM-DD` — `YYYY-MM-DD` (кол-во `Weather Event`)
- **Результаты (Было → Стало):**
  - Brier Score: `0.xxx → 0.xxx`
  - Mean CLV: `+x.x¢ → +x.x¢`
  - Fill Rate / Trades: `xx% (N) → xx% (N)`
  - Max Drawdown: `-$x.xx → -$x.xx`
  - Net PnL: `+$x.xx → +$x.xx`
- **Решение:** `Принято в main` / `Отклонено` (+ 1–2 предложения почему)
```
