"""Offline A/B evaluation comparing emos-phys-ai-v4.1 against Bugs #1, #2, and #5b fixes.

Runs fast Contour-1 ablation (baseline v4.1, +fix1, +fix2, +fix5b, combined v4.2) over the
Parquet archive without mutating SQLite, and optionally runs full Contour-1 + Contour-2
isolated replay (`--full-replay`).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from register_emos_phys_ai_v4_1 import (  # noqa: E402
    DEFAULT_START_UTC,
    DEFAULT_STRATEGY,
    _builtin_strategy_map,
    _fmt,
    _run_fast_contour1_ab,
    build_v4_1_config,
)

from weather_quant.archive.parquet_store import ParquetArchiveStore  # noqa: E402
from weather_quant.domain.models import ModelVersionRecord  # noqa: E402
from weather_quant.ml.quantile_mos import register_model_version  # noqa: E402
from weather_quant.replay.runner import (  # noqa: E402
    execute_replay_isolated,
    load_replay_archive_inputs,
)
from weather_quant.storage.database import Database  # noqa: E402


def _make_model(version: str, cfg: dict[str, Any], base_rec: ModelVersionRecord | None = None) -> ModelVersionRecord:
    return ModelVersionRecord(
        model_version=version,
        model_type="emos_student_t",
        description=version,
        feature_schema_hash=version,
        train_start_utc=base_rec.train_start_utc if base_rec else datetime(2025, 11, 26, 0, 0, tzinfo=timezone.utc),
        train_end_utc=base_rec.train_end_utc if base_rec else datetime(2026, 11, 24, 23, 59, 59, tzinfo=timezone.utc),
        brier_score=None,
        pinball_loss=None,
        config_json=cfg,
        is_active=False,
        created_at_utc=datetime.now(timezone.utc),
    )


async def run_ab(
    *,
    start_utc_raw: str,
    strategy_version: str,
    full_replay: bool,
    skip_contour1: bool,
    register: bool,
    activate: bool,
    skip_replay: bool,
) -> None:
    resolved_start = datetime.fromisoformat(start_utc_raw.replace("Z", "+00:00"))
    if resolved_start.tzinfo is None:
        resolved_start = resolved_start.replace(tzinfo=timezone.utc)
    else:
        resolved_start = resolved_start.astimezone(timezone.utc)

    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    try:
        existing_models = {m.model_version: m for m in await db.list_model_versions()}
        strategies = {
            **_builtin_strategy_map(),
            **{s.strategy_version: s for s in await db.list_strategy_versions()},
        }
        strat_rec = strategies[strategy_version]
        event_list = await db.list_weather_events(active_only=False)
        event_ids = {e.event_id for e in event_list}
    finally:
        await db.close()

    base_v41 = existing_models.get("emos-phys-ai-v4.1")
    v41_cfg = dict(base_v41.config_json) if base_v41 and base_v41.config_json else build_v4_1_config()

    v41_rec = _make_model("emos-phys-ai-v4.1", dict(v41_cfg), base_v41)
    fix1_rec = _make_model("v4.1+fix1-prior", {**v41_cfg, "use_unbiased_intraday_prior": True}, base_v41)
    fix2_rec = _make_model("v4.1+fix2-bias", {**v41_cfg, "use_freshest_premarket_bias": True}, base_v41)
    fix5b_rec = _make_model("v4.1+fix5b-cloud", {**v41_cfg, "align_cloud_cover_to_day": True}, base_v41)
    v42_cfg = {
        **v41_cfg,
        "use_unbiased_intraday_prior": True,
        "use_freshest_premarket_bias": True,
        "align_cloud_cover_to_day": True,
    }
    v42_rec = _make_model("emos-phys-ai-v4.2", v42_cfg, base_v41)

    if register or activate:
        import json

        reg_db = Database(str(ROOT / "data" / "weather_quant.db"))
        await reg_db.initialize()
        try:
            v42_desc = (
                "emos-phys-ai-v4.2: v4.1 + unbiased intraday family prior (#1), "
                "freshest <=D+2h premarket bias (#2), and day-aligned cloud cover (#5b)"
            )
            v42_reg = v42_rec.model_copy(update={"description": v42_desc})
            if "emos-phys-ai-v4.2" in existing_models:
                await reg_db.conn.execute(
                    "UPDATE model_versions SET config_json = ?, description = ? WHERE model_version = ?",
                    (json.dumps(v42_cfg), v42_desc, "emos-phys-ai-v4.2"),
                )
                if activate:
                    await reg_db.conn.execute("UPDATE model_versions SET is_active = 0")
                    await reg_db.conn.execute(
                        "UPDATE model_versions SET is_active = 1 WHERE model_version = ?",
                        ("emos-phys-ai-v4.2",),
                    )
                await reg_db.conn.commit()
            else:
                await register_model_version(reg_db, v42_reg, activate=activate)
            print(f"Saved 'emos-phys-ai-v4.2' in SQLite (activate={activate}).", flush=True)
        finally:
            await reg_db.close()

    if skip_replay:
        return

    from datetime import timedelta

    store = ParquetArchiveStore(ROOT / "data" / "archive")
    t0 = time.perf_counter()
    print(f"Loading archive (>= {resolved_start.isoformat()})...", flush=True)
    book_scan, all_ensembles, all_metars, prior_earliest, prior_metars, start_utc, resolved_end = (
        load_replay_archive_inputs(
            archive_store=store,
            events=event_list,
            model_rec=v41_rec,
            dataset_start_utc=resolved_start,
            dataset_end_utc=None,
            load_prior_history=True,
        )
    )
    bias_days = int(v41_cfg.get("bias_window_days", 60))
    prior_start = start_utc - timedelta(days=max(1, bias_days) + 2)
    prior_end = start_utc - timedelta(microseconds=1)
    prior_latest = store.read_latest_ensemble_snapshots(
        start_utc=prior_start,
        end_utc=prior_end,
        dedupe_by="station_day",
        keep="latest",
    )
    icaos = {e.station.icao.upper() for e in event_list}
    if icaos:
        prior_latest = [e for e in prior_latest if e.station_icao.upper() in icaos]
    print(
        f"Loaded in {time.perf_counter() - t0:.1f}s: books={book_scan.row_count:,}, "
        f"ensembles={len(all_ensembles):,}, metars={len(all_metars):,}, "
        f"prior_earliest={len(prior_earliest)}, prior_latest={len(prior_latest)}",
        flush=True,
    )

    if not skip_contour1:
        # Run Contour-1 ablation groups matching each model's prior_ensembles mode
        print("\n--- CONTOUR-1 PART A: v4.1 baseline vs Fix#1 & Fix#5b (prior keep='earliest') ---", flush=True)
        _run_fast_contour1_ab(
            models_to_eval=[
                ("emos-phys-ai-v4.1", v41_rec),
                ("v4.1+fix1-prior", fix1_rec),
                ("v4.1+fix5b-cloud", fix5b_rec),
            ],
            event_list=event_list,
            all_ensembles=all_ensembles,
            all_metars=all_metars,
            prior_ensembles=prior_earliest,
            prior_metars=prior_metars,
            book_scan=book_scan,
            store=store,
            start_utc=start_utc,
            resolved_start=resolved_start,
            resolved_end=resolved_end,
        )

        print("\n--- CONTOUR-1 PART B: Fix#2 & Combined v4.2 (prior keep='latest') ---", flush=True)
        _run_fast_contour1_ab(
            models_to_eval=[
                ("v4.1+fix2-bias", fix2_rec),
                ("emos-phys-ai-v4.2", v42_rec),
            ],
            event_list=event_list,
            all_ensembles=all_ensembles,
            all_metars=all_metars,
            prior_ensembles=prior_latest,
            prior_metars=prior_metars,
            book_scan=book_scan,
            store=store,
            start_utc=start_utc,
            resolved_start=resolved_start,
            resolved_end=resolved_end,
        )

    if not full_replay:
        return

    print(f"\n=== FULL CONTOUR-1+2 REPLAY A/B ({resolved_start.date()}..{resolved_end.date()}) ===", flush=True)
    for label, m_rec, prior_e in (
        ("emos-phys-ai-v4.1", v41_rec, prior_earliest),
        ("emos-phys-ai-v4.2", v42_rec, prior_latest),
    ):
        tr = time.perf_counter()
        last_pct = [0]

        def _prog(p: dict[str, Any], _lbl: str = label, _tr: float = tr, _lp: list[int] = last_pct) -> None:
            pct = int(p.get("pct", 0))
            if pct >= _lp[0] + 10 or pct >= 99:
                _lp[0] = pct
                print(f"  [{_lbl}] {pct}% ({p.get('label', '')}) elapsed={time.perf_counter() - _tr:.1f}s", flush=True)

        res = await execute_replay_isolated(
            events=event_list,
            model_rec=m_rec,
            strategy_rec=strat_rec,
            ensembles=all_ensembles,
            metars=all_metars,
            dataset_start_utc=start_utc,
            dataset_end_utc=resolved_end,
            decision_times=None,
            strict_temporal=True,
            mos_model=None,
            recent_bias_by_station=None,
            prior_ensembles=prior_e,
            prior_metars=prior_metars,
            progress_cb=_prog,
            prob_cache=None,
            book_scan=book_scan,
            book_chunk_iter_fn=lambda t: store.iter_orderbook_tick_chunks(
                ticks=t,
                file_ranges=book_scan.file_ranges,
                start_utc=resolved_start,
                end_utc=None,
                event_ids=event_ids or None,
            ),
        )
        s = res.summary
        d = s.diagnostics or {}
        pm = d.get("premarket", {})
        ent = d.get("decision_entry", {})
        st = d.get("strategy", {})
        gates = d.get("gates", {})
        print(
            f"\n[{label}] ({time.perf_counter() - tr:.1f}s) gates={gates.get('reasons')}\n"
            f"  Premarket ({pm.get('market_sample_count')}/{pm.get('sample_count')}): "
            f"dLL={_fmt(pm.get('delta_log_loss'), signed=True)} LL={_fmt(pm.get('model_log_loss'))} "
            f"Brier={_fmt(pm.get('model_brier'))} RPS={_fmt(pm.get('model_rps'))} TailB={_fmt(pm.get('model_tail_brier'))}\n"
            f"  Entry     ({ent.get('market_sample_count')}/{ent.get('sample_count')}): "
            f"dLL={_fmt(ent.get('delta_log_loss'), signed=True)} LL={_fmt(ent.get('model_log_loss'))} "
            f"Brier={_fmt(ent.get('model_brier'))} RPS={_fmt(ent.get('model_rps'))} TailB={_fmt(ent.get('model_tail_brier'))}\n"
            f"  Overall   : Brier={_fmt(s.brier_score)} LogLoss={_fmt(s.log_loss)} "
            f"Trades={s.trade_count} Fill={s.fill_rate * 100:.1f}% "
            f"PnL=${s.net_pnl_usd:+.2f} DD={_fmt(st.get('max_drawdown_pct'), digits=2)}% "
            f"MakerCLV30={_fmt(st.get('maker_clv_30m'), signed=True)}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline A/B test for v4.2 fixes vs v4.1.")
    parser.add_argument("--start-utc", default=DEFAULT_START_UTC)
    parser.add_argument("--strategy", default=DEFAULT_STRATEGY)
    parser.add_argument("--full-replay", action="store_true")
    parser.add_argument("--skip-contour1", action="store_true")
    parser.add_argument("--register", action="store_true", help="Persist emos-phys-ai-v4.2 in weather_quant.db")
    parser.add_argument("--activate", action="store_true", help="Promote emos-phys-ai-v4.2 to active in DB")
    parser.add_argument("--skip-replay", action="store_true")
    args = parser.parse_args()
    asyncio.run(
        run_ab(
            start_utc_raw=args.start_utc,
            strategy_version=args.strategy,
            full_replay=args.full_replay,
            skip_contour1=args.skip_contour1,
            register=args.register,
            activate=args.activate,
            skip_replay=args.skip_replay,
        )
    )


if __name__ == "__main__":
    main()
