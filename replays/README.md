# Батч-реплеи стратегий (`replays/`)

Папка для параллельной проверки 3–4+ вариаций стратегий **вне UI** с тем же самым движком симуляции (`execute_replay_isolated`) и метриками **1-в-1 как в Experiment Lab**, с сохранением полных отчётов в `replays/results/*.txt`.

## Как пользоваться

1. Отредактируй `replays/strategies.json`:
   - `model_version`: модель (по умолчанию `emos-student-t-v2`)
   - `lookback_hours`: `null` = весь архив (`All Archive`), либо число часов (`24`, `48`, `168`)
   - `variants`: список вариаций на базе любой стратегии (`kelly-multi-strict-v6.1`, `kelly-multi-strict-v5` и др.) с нужными `overrides`

2. Запусти в PowerShell из корня репозитория (живой бэкенд перезапускать не нужно):

```powershell
.\.venv\Scripts\python.exe replays\run_batch.py
```

### Полезные флаги
- `--lookback-hours 48` — быстрый прогон за последние 48 часов (или `all` для всего архива)
- `--workers 3` — сколько параллельных процессов запускать после расчёта Контура 1 (по умолчанию `3`, можно `1` для минимальной RAM)
- `--name my_test` — добавить суффикс к имени файла в `replays/results/`

## Что внутри `.txt` отчёта
- Сводная таблица сравнения всех вариантов рядом (`Gate`, `Brier`, `LogLoss`, `ΔLogLoss`, `BSS%`, `RPS`, `CLV 30m`, `Maker CLV 30m`, `Taker Drift 30m`, `Fill%`, `Trades`, `MaxDD`, `Sharpe`, `Net PnL`).
- Подробный разбор по каждому варианту: `Contour 1` (`Premarket`, `Decision/Entry`, `Tail ECE/Bins`, `PIT`), `Contour 2` (`Markout Curve 5m/30m/1h/Pre-Close`, `Sortino/Calmar/LogGrowth`, `Top-3 PnL Share`, `Best/Worst Station`), и полный лог сделок.
