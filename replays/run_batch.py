"""Parallel batch Experiment Replay runner with shared Contour-1 prob_cache and full .txt reports.

Usage:
    .\\.venv\\Scripts\\python.exe replays\\run_batch.py
    .\\.venv\\Scripts\\python.exe replays\\run_batch.py --config replays\\strategies.json --lookback-hours 48 --workers 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pickle
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.domain.models import EventProbabilitySnapshot, StrategyVersionRecord
from weather_quant.ml.quantile_mos import load_mos_provider_for_version
from weather_quant.replay.runner import (
    ExperimentReplayResult,
    execute_replay_isolated,
    load_replay_archive_inputs,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    StrategyParams,
    default_strategy_manifest,
    v2_multi_kelly_strict_manifest,
    v3_1_multi_kelly_strict_manifest,
    v3_multi_kelly_strict_manifest,
    v4_multi_kelly_strict_manifest,
    v5_multi_kelly_strict_manifest,
    v6_1_1_multi_kelly_strict_manifest,
    v6_1_multi_kelly_strict_manifest,
    v6_multi_kelly_strict_manifest,
)

MSK_TZ = ZoneInfo("Europe/Moscow")


def _builtin_strategy_map() -> dict[str, StrategyVersionRecord]:
    manifests = (
        default_strategy_manifest(),
        v2_multi_kelly_strict_manifest(),
        v3_multi_kelly_strict_manifest(),
        v3_1_multi_kelly_strict_manifest(),
        v4_multi_kelly_strict_manifest(),
        v5_multi_kelly_strict_manifest(),
        v6_multi_kelly_strict_manifest(),
        v6_1_multi_kelly_strict_manifest(),
        v6_1_1_multi_kelly_strict_manifest(),
    )
    return {m.strategy_version: m for m in manifests}


def _build_variant_manifest(
    name: str,
    base: StrategyVersionRecord,
    overrides: dict[str, Any],
) -> StrategyVersionRecord:
    top_fields = set(StrategyVersionRecord.model_fields.keys()) - {
        "strategy_version",
        "config_json",
        "created_at_utc",
        "is_active",
    }
    param_fields = set(StrategyParams.model_fields.keys()) | {"post_only", "phases"}

    top_updates: dict[str, Any] = {"strategy_version": name}
    new_cfg = dict(base.config_json or {})
    for key, val in overrides.items():
        if key in top_fields:
            top_updates[key] = val
        elif key in param_fields:
            new_cfg[key] = val
        else:
            raise ValueError(
                f"Unknown strategy override {key!r} for variant {name!r}. "
                f"Check StrategyParams / StrategyVersionRecord fields."
            )
    top_updates["config_json"] = new_cfg
    variant = base.model_copy(update=top_updates)
    StrategyParams.from_manifest(variant)
    return variant


def _run_variant_from_ctx_file(
    ctx_path_str: str,
    variant_json: str,
    archive_dir_str: str,
    dataset_start_iso: str | None,
    dataset_end_iso: str | None,
    max_ticks_per_chunk: int,
) -> tuple[str, float, str]:
    """Worker entrypoint for ProcessPoolExecutor (low priority on Windows)."""
    if os.name == "nt":
        try:
            import ctypes

            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass

    t0 = time.perf_counter()
    with open(ctx_path_str, "rb") as fh:
        ctx = pickle.load(fh)

    strat_rec = StrategyVersionRecord.model_validate_json(variant_json)
    archive_store = ParquetArchiveStore(Path(archive_dir_str))
    book_scan = ctx["book_scan"]
    event_ids = ctx["event_ids"]
    ds_start = datetime.fromisoformat(dataset_start_iso) if dataset_start_iso else None
    ds_end = datetime.fromisoformat(dataset_end_iso) if dataset_end_iso else None

    res = asyncio.run(
        execute_replay_isolated(
            events=ctx["events"],
            model_rec=ctx["model_rec"],
            strategy_rec=strat_rec,
            ensembles=ctx["ensembles"],
            metars=ctx["metars"],
            dataset_start_utc=ctx["start_utc"],
            dataset_end_utc=ctx["end_utc"],
            decision_times=None,
            strict_temporal=True,
            mos_model=ctx["mos_model"],
            recent_bias_by_station=None,
            prior_ensembles=ctx["prior_ensembles"],
            prior_metars=ctx["prior_metars"],
            prob_cache=ctx["prob_cache"],
            book_scan=book_scan,
            book_chunk_iter_fn=lambda t: archive_store.iter_orderbook_tick_chunks(
                ticks=t,
                file_ranges=book_scan.file_ranges,
                start_utc=ds_start,
                end_utc=ds_end,
                event_ids=event_ids or None,
                max_ticks_per_chunk=max_ticks_per_chunk,
            ),
        )
    )
    elapsed = time.perf_counter() - t0
    return strat_rec.strategy_version, elapsed, res.model_dump_json()


def _fmt_num(val: float | None, digits: int = 3, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}{suffix}"


def _fmt_signed(val: float | None, digits: int = 3, suffix: str = "") -> str:
    if val is None:
        return "—"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.{digits}f}{suffix}"


def _fmt_cents(val: float | None) -> str:
    if val is None:
        return "—"
    cents = val * 100.0
    sign = "+" if cents >= 0 else ""
    return f"{sign}{cents:.1f}c"


def _fmt_usd_signed(val: float | None) -> str:
    if val is None:
        return "—"
    sign = "+" if val >= 0 else "-"
    return f"{sign}${abs(val):.2f}"


def _format_brain_slice(title: str, s: dict[str, Any]) -> list[str]:
    lines = [
        f"  {title} (market={s.get('market_sample_count', 0)}/{s.get('sample_count', 0)}, oos={s.get('oos_sample_count', 0)}):",
        f"    Log-Loss (M / Mkt): {_fmt_num(s.get('model_log_loss'), 4)} / {_fmt_num(s.get('market_log_loss'), 4)} | ΔLogLoss: {_fmt_signed(s.get('delta_log_loss'), 4)}",
        f"    RPS (M / Mkt):      {_fmt_num(s.get('model_rps'), 4)} / {_fmt_num(s.get('market_rps'), 4)} | ΔRPS: {_fmt_signed(s.get('delta_rps'), 4)}",
        f"    Brier (M / Mkt):    {_fmt_num(s.get('model_brier'), 4)} / {_fmt_num(s.get('market_brier'), 4)} | BSS: {_fmt_signed((s['brier_skill_score'] * 100.0) if s.get('brier_skill_score') is not None else None, 1, '%')}",
        f"    Tail Brier / ECE:   {_fmt_num(s.get('model_tail_brier'), 4)} / {_fmt_num((s['model_tail_ece'] * 100.0) if s.get('model_tail_ece') is not None else None, 2, '%')} (active_buckets={s.get('tail_bucket_count', 0)})",
        f"    PIT (mu / sigma):   {_fmt_num(s.get('pit_mean'), 3)} / {_fmt_num(s.get('pit_std'), 3)} | hist={s.get('pit_histogram')}",
    ]
    tail_bins = s.get("tail_bins") or []
    if tail_bins:
        bin_str = " | ".join(
            f"{b['label']}: p={b['mean_prob']*100:.1f}% vs y={b['empirical_rate']*100:.1f}% (n={b['count']})"
            for b in tail_bins
        )
        lines.append(f"    Tail Bins:          {bin_str}")
    return lines


def format_batch_report(
    *,
    generated_at_utc: datetime,
    model_version: str,
    dataset_start_utc: datetime,
    dataset_end_utc: datetime,
    total_elapsed_s: float,
    runs: list[tuple[str, float, ExperimentReplayResult, dict[str, Any]]],
) -> str:
    gen_msk = generated_at_utc.astimezone(MSK_TZ).strftime("%Y-%m-%d %H:%M:%S MSK")
    ds0_msk = dataset_start_utc.astimezone(MSK_TZ).strftime("%Y-%m-%d %H:%M MSK")
    ds1_msk = dataset_end_utc.astimezone(MSK_TZ).strftime("%Y-%m-%d %H:%M MSK")

    out: list[str] = [
        "=" * 118,
        f"WEATHER QUANT BATCH EXPERIMENT REPLAY REPORT  |  Generated: {gen_msk}",
        f"Model Version: {model_version}  |  Total Wall Time: {total_elapsed_s:.1f}s  |  Variants: {len(runs)}",
        f"Dataset (UTC): {dataset_start_utc.isoformat()} .. {dataset_end_utc.isoformat()}",
        f"Dataset (MSK): {ds0_msk} .. {ds1_msk}",
        "=" * 118,
        "",
        "SUMMARY COMPARISON (Experiment Lab Headline + Contour 1/2):",
        f"{'Strategy':<28} {'Gate':<5} {'Brier':>6} {'LogL':>6} {'dLL':>7} {'BSS%':>6} {'RPS':>6} {'CLV30':>7} {'MkCLV':>7} {'TkDrf':>7} {'Fill%':>6} {'Trd':>4} {'MaxDD':>12} {'Sharpe':>7} {'NetPnL':>15}",
        "-" * 118,
    ]

    for name, _elapsed, res, _ov in runs:
        s = res.summary
        d = s.diagnostics or {}
        st = d.get("strategy", {})
        gates = d.get("gates", {})
        primary_name = d.get("primary_brain_slice", "premarket")
        primary_slice = d.get(primary_name) or d.get("premarket") or {}
        dll = primary_slice.get("delta_log_loss")
        bss = primary_slice.get("brier_skill_score")
        rps = primary_slice.get("model_rps")
        clv30 = st.get("primary_clv_30m")
        if clv30 is None:
            clv30 = s.avg_clv
        mk_clv = st.get("maker_clv_30m")
        tk_drf = st.get("taker_midpoint_drift_30m")
        gate_str = "PASS" if gates.get("overall_pass") else "FAIL"
        dd_str = f"-${s.max_drawdown_usd:.2f}/{st.get('max_drawdown_pct', 0.0):.1f}%"
        pnl_str = f"{_fmt_usd_signed(s.net_pnl_usd)} ({_fmt_signed(s.net_return_pct, 1, '%')})"

        out.append(
            f"{name:<28} {gate_str:<5} "
            f"{_fmt_num(s.brier_score, 3):>6} "
            f"{_fmt_num(s.log_loss, 3):>6} "
            f"{_fmt_signed(dll, 3):>7} "
            f"{_fmt_signed(bss * 100.0 if bss is not None else None, 1):>6} "
            f"{_fmt_num(rps, 4):>6} "
            f"{_fmt_cents(clv30):>7} "
            f"{_fmt_cents(mk_clv):>7} "
            f"{_fmt_cents(tk_drf):>7} "
            f"{s.fill_rate*100:5.1f}% "
            f"{s.trade_count:>4d} "
            f"{dd_str:>12} "
            f"{_fmt_signed(s.sharpe_ratio, 2):>7} "
            f"{pnl_str:>15}"
        )

    out.append("-" * 118)
    out.append("")

    for name, elapsed, res, overrides in runs:
        s = res.summary
        d = s.diagnostics or {}
        st = d.get("strategy", {})
        gates = d.get("gates", {})
        out.extend(
            [
                "=" * 118,
                f"VARIANT: {name}  |  run_id={s.run_id}  |  elapsed={elapsed:.1f}s",
                f"Overrides: {json.dumps(overrides, ensure_ascii=False, sort_keys=True)}",
                (
                    f"GATES: overall={'PASS' if gates.get('overall_pass') else 'FAIL'} "
                    f"| brain_beats_market={gates.get('brain_beats_market')} "
                    f"| max_dd_ok={gates.get('max_dd_ok')} "
                    f"| markout_ok={gates.get('markout_ok')} "
                    f"(maker={gates.get('maker_markout_ok')}, taker_drift={gates.get('taker_drift_ok')}) "
                    f"| fill_rate_ok={gates.get('fill_rate_ok')} "
                    f"| reasons={gates.get('reasons')}"
                ),
                "",
                "CONTOUR 1 · MODEL ('BRAIN') vs POLYMARKET:",
            ]
        )

        for key, label in (
            ("premarket", "Premarket (до METAR)"),
            ("decision_entry", "Decision / Entry"),
            ("ml_covered_premarket", "ML-Covered Premarket"),
            ("ml_covered_decision_entry", "ML-Covered Entry"),
        ):
            sl = d.get(key)
            if sl:
                out.extend(_format_brain_slice(label, sl))

        pre_excl = (d.get("premarket") or {}).get("in_sample_excluded_count", 0)
        if pre_excl:
            out.append(f"  OOS Guard: excluded {pre_excl} in-sample event(s) <= train_end_utc")

        markouts = st.get("markouts") or []
        mk_parts = [
            f"{m['label']}(n={m['sample_count']}): wtd={_fmt_cents(m.get('volume_weighted_clv'))} mean={_fmt_cents(m.get('mean_clv'))}"
            for m in markouts
        ]
        best_st = st.get("best_station")
        worst_st = st.get("worst_station")
        best_str = f"{best_st['station_icao']} ({_fmt_usd_signed(best_st['net_pnl_usd'])}, {best_st['trade_count']}t)" if best_st else "—"
        worst_str = f"{worst_st['station_icao']} ({_fmt_usd_signed(worst_st['net_pnl_usd'])}, {worst_st['trade_count']}t)" if worst_st else "—"

        out.extend(
            [
                "",
                "CONTOUR 2 · STRATEGY & EXECUTION:",
                f"  Net PnL: {_fmt_usd_signed(s.net_pnl_usd)} ({_fmt_signed(s.net_return_pct, 2, '%')}) | MaxDD: -${s.max_drawdown_usd:.2f} ({st.get('max_drawdown_pct', 0.0):.2f}%)",
                f"  Orders: {res.filled_order_count}/{res.order_count} filled ({s.fill_rate*100:.1f}%) | Trades: {s.trade_count} | AvgExpEdge: {_fmt_cents(res.avg_expected_edge)} | AvgActEdge: {_fmt_cents(res.avg_actual_edge)}",
                f"  Risk: Sharpe={_fmt_signed(s.sharpe_ratio, 3)} | Sortino={_fmt_signed(st.get('sortino_ratio'), 3)} | Calmar={_fmt_signed(st.get('calmar_ratio'), 3)} | LogGrowth={_fmt_signed(st.get('realized_log_growth'), 4)}",
                f"  Markouts: {' | '.join(mk_parts) if mk_parts else '—'}",
                f"  CLV Summary: Primary30={_fmt_cents(st.get('primary_clv_30m'))} | $-Wtd={_fmt_cents(st.get('volume_weighted_clv'))} | AvgCLV={_fmt_cents(s.avg_clv)} | MakerCLV30={_fmt_cents(st.get('maker_clv_30m'))} | TakerDrift30={_fmt_cents(st.get('taker_midpoint_drift_30m'))} | TakerCLV30={_fmt_cents(st.get('taker_clv_30m'))} | MidDrift30={_fmt_cents(st.get('midpoint_drift_30m'))}",
                f"  Stability: Days={st.get('calendar_days', 0)} (low_sample={st.get('low_sample_warning')}) | Top3 PnL Share={_fmt_num(st.get('top3_pnl_share_pct'), 1, '%')} | Stations in profit={st.get('profitable_stations', 0)}/{st.get('total_traded_stations', 0)} | Best={best_str} | Worst={worst_str}",
                "",
                f"  TRADE LOG ({len(res.trade_log)} trades):",
            ]
        )
        if res.trade_log:
            out.append(f"    {'Time (UTC)':<20} {'ICAO':<5} {'Side':<8} {'Price':>6} {'Shares':>8} {'USD':>8} {'Fee':>6} {'Mkr':<4} {'ExpE':>7} {'ActE':>7} {'Event/Bucket'}")
            for tr in res.trade_log:
                out.append(
                    f"    {tr.filled_at_utc.strftime('%Y-%m-%d %H:%M:%S'):<20} "
                    f"{tr.station_icao:<5} "
                    f"{(tr.side + ' ' + tr.outcome_side):<8} "
                    f"{tr.fill_price:6.3f} "
                    f"{tr.fill_shares:8.2f} "
                    f"{tr.fill_usd:8.2f} "
                    f"{tr.fee_usd:6.3f} "
                    f"{('YES' if tr.is_maker else 'NO'):<4} "
                    f"{_fmt_cents(tr.expected_edge):>7} "
                    f"{_fmt_cents(tr.actual_edge):>7} "
                    f"{tr.event_id}:{tr.bucket_id}"
                )
        else:
            out.append("    (no trades)")
        out.append("")

    return "\n".join(out)


async def run_batch_async(args: argparse.Namespace) -> Path:
    t_batch = time.perf_counter()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    model_version = str(args.model or cfg.get("model_version") or "emos-student-t-v2")
    raw_lookback = args.lookback_hours if args.lookback_hours is not None else cfg.get("lookback_hours")
    lookback_hours: float | None = None
    if raw_lookback is not None and str(raw_lookback).lower() != "all":
        lookback_hours = float(raw_lookback)

    max_ticks_per_chunk = int(args.chunk_ticks or cfg.get("chunk_ticks") or 360)
    db_path = ROOT / "data" / "weather_quant.db"
    archive_dir = ROOT / "data" / "archive"

    db = Database(str(db_path))
    await db.connect_readonly()
    try:
        models = {m.model_version: m for m in await db.list_model_versions()}
        if model_version not in models:
            raise ValueError(f"Unknown model_version: {model_version!r}")
        model_rec = models[model_version]
        mos_provider = await load_mos_provider_for_version(db, model_version)
        mos_model = mos_provider.mos_model if mos_provider is not None else None
        event_list = await db.list_weather_events(active_only=False)
        db_strategies = {s.strategy_version: s for s in await db.list_strategy_versions()}
    finally:
        await db.close()

    all_base_strategies = {**_builtin_strategy_map(), **db_strategies}
    raw_variants = cfg.get("variants") or []
    if not raw_variants:
        raise ValueError(f"No variants defined in {cfg_path}")

    variants: list[tuple[str, StrategyVersionRecord, dict[str, Any]]] = []
    for item in raw_variants:
        name = str(item["name"])
        base_name = str(item.get("base_strategy") or "kelly-multi-strict-v6.1")
        if base_name not in all_base_strategies:
            raise ValueError(f"Unknown base_strategy {base_name!r} in variant {name!r}")
        overrides = dict(item.get("overrides") or {})
        strat_rec = _build_variant_manifest(name, all_base_strategies[base_name], overrides)
        variants.append((name, strat_rec, overrides))

    ds_end: datetime | None = (
        datetime.fromisoformat(args.end_utc) if getattr(args, "end_utc", None) else None
    )
    ds_start: datetime | None = (
        datetime.fromisoformat(args.start_utc) if getattr(args, "start_utc", None) else None
    )
    if lookback_hours is not None and ds_start is None:
        ds_end = ds_end or datetime.now(timezone.utc)
        ds_start = ds_end - timedelta(hours=lookback_hours)

    archive_store = ParquetArchiveStore(archive_dir)
    print(f"[batch] Scanning Parquet metadata & loading ensembles/METARs (model={model_version})...", flush=True)
    book_scan, ensembles, metars, prior_ens, prior_met, start_utc, end_utc = load_replay_archive_inputs(
        archive_store=archive_store,
        events=event_list,
        model_rec=model_rec,
        dataset_start_utc=ds_start,
        dataset_end_utc=ds_end,
        load_prior_history=True,
    )
    event_ids = {e.event_id for e in event_list}
    print(
        f"[batch] Archive ready in {time.perf_counter() - t_batch:.1f}s: "
        f"books={book_scan.row_count:,}, ensembles={len(ensembles):,}, metars={len(metars):,} | "
        f"window={start_utc.isoformat()} .. {end_utc.isoformat()}",
        flush=True,
    )

    results_by_name: dict[str, tuple[float, ExperimentReplayResult]] = {}
    workers = max(1, int(args.workers))
    if len(variants) > 1 and workers > 1:
        n_workers = min(workers, len(variants))
        print(
            f"[batch] Launching all {len(variants)} variant(s) immediately across {n_workers} parallel worker(s)...",
            flush=True,
        )
        out_root = Path(args.out_dir)
        if not out_root.is_absolute():
            out_root = ROOT / out_root
        out_root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            prefix=".batch_ctx_",
            suffix=".pkl",
            dir=str(out_root),
            delete=False,
        ) as tf:
            ctx_path = Path(tf.name)
        try:
            with open(ctx_path, "wb") as fh:
                pickle.dump(
                    {
                        "events": event_list,
                        "event_ids": event_ids,
                        "model_rec": model_rec,
                        "mos_model": mos_model,
                        "ensembles": ensembles,
                        "metars": metars,
                        "prior_ensembles": prior_ens,
                        "prior_metars": prior_met,
                        "start_utc": start_utc,
                        "end_utc": end_utc,
                        "book_scan": book_scan,
                        "prob_cache": {},
                    },
                    fh,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

            ds_start_iso = ds_start.isoformat() if ds_start else None
            ds_end_iso = ds_end.isoformat() if ds_end else None
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                fut_map = {
                    pool.submit(
                        _run_variant_from_ctx_file,
                        str(ctx_path),
                        strat_rec.model_dump_json(),
                        str(archive_dir),
                        ds_start_iso,
                        ds_end_iso,
                        max_ticks_per_chunk,
                    ): name
                    for name, strat_rec, _ov in variants
                }
                for fut in as_completed(fut_map):
                    vname, elapsed, res_json = fut.result()
                    res_obj = ExperimentReplayResult.model_validate_json(res_json)
                    results_by_name[vname] = (elapsed, res_obj)
                    print(
                        f"[batch] Finished {vname} in {elapsed:.1f}s | "
                        f"PnL={_fmt_usd_signed(res_obj.summary.net_pnl_usd)} | trades={res_obj.summary.trade_count}",
                        flush=True,
                    )
        finally:
            ctx_path.unlink(missing_ok=True)
    else:
        shared_prob_cache: dict[tuple[Any, ...], EventProbabilitySnapshot] = {}
        for idx, (vname, strat_rec, _ov) in enumerate(variants, start=1):
            print(f"[batch] Running [{idx}/{len(variants)}] {vname}...", flush=True)
            tv = time.perf_counter()
            res_obj = await execute_replay_isolated(
                events=event_list,
                model_rec=model_rec,
                strategy_rec=strat_rec,
                ensembles=ensembles,
                metars=metars,
                dataset_start_utc=start_utc,
                dataset_end_utc=end_utc,
                decision_times=None,
                strict_temporal=True,
                mos_model=mos_model,
                recent_bias_by_station=None,
                prior_ensembles=prior_ens,
                prior_metars=prior_met,
                prob_cache=shared_prob_cache,
                book_scan=book_scan,
                book_chunk_iter_fn=lambda t: archive_store.iter_orderbook_tick_chunks(
                    ticks=t,
                    file_ranges=book_scan.file_ranges,
                    start_utc=ds_start,
                    end_utc=ds_end,
                    event_ids=event_ids or None,
                    max_ticks_per_chunk=max_ticks_per_chunk,
                ),
            )
            elapsed = time.perf_counter() - tv
            results_by_name[vname] = (elapsed, res_obj)
            print(
                f"[batch] Finished {vname} in {elapsed:.1f}s | "
                f"PnL={_fmt_usd_signed(res_obj.summary.net_pnl_usd)} | trades={res_obj.summary.trade_count}",
                flush=True,
            )

    ordered_runs = [
        (name, results_by_name[name][0], results_by_name[name][1], overrides)
        for name, _rec, overrides in variants
    ]
    now_utc = datetime.now(timezone.utc)
    report_text = format_batch_report(
        generated_at_utc=now_utc,
        model_version=model_version,
        dataset_start_utc=start_utc,
        dataset_end_utc=end_utc,
        total_elapsed_s=time.perf_counter() - t_batch,
        runs=ordered_runs,
    )

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = now_utc.astimezone(MSK_TZ).strftime("%Y%m%d_%H%M%S")
    suffix = f"_{args.name}" if args.name else ""
    out_path = out_dir / f"replay_{stamp}{suffix}.txt"
    out_path.write_text(report_text, encoding="utf-8")
    print(f"\n[batch] Saved report -> {out_path}", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel batch Experiment Replay runner.")
    parser.add_argument("--config", default="replays/strategies.json", help="Path to JSON variants config.")
    parser.add_argument("--model", default=None, help="Override model_version from config.")
    parser.add_argument("--lookback-hours", default=None, help="Hours back from now, or 'all' for full archive.")
    parser.add_argument("--start-utc", default=None, help="Explicit dataset start ISO timestamp (UTC).")
    parser.add_argument("--end-utc", default=None, help="Explicit dataset end ISO timestamp (UTC).")
    parser.add_argument("--workers", type=int, default=3, help="Parallel worker processes (default: 3).")
    parser.add_argument("--chunk-ticks", type=int, default=None, help="Ticks per streamed orderbook chunk (default: 360).")
    parser.add_argument("--out-dir", default="replays/results", help="Directory to write .txt reports.")
    parser.add_argument("--name", default=None, help="Optional filename suffix for the report.")
    args = parser.parse_args()
    asyncio.run(run_batch_async(args))


if __name__ == "__main__":
    main()
