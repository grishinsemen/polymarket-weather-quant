"""Offline A/B evaluation for kelly-multi-strict-v6.1.2 strategy variants on top of emos-phys-ai-v4.2.

Compares baseline v6.1.1 against isolated Bug #3 fee fix, Variant A (modal NO guard),
Variant B (min_buy_no_price floor), and combined v6.1.2 (A + B + max_buy_no_price=0.70)
using a shared ``prob_cache`` so probabilities are evaluated once per event/tick.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ab_test_v4_2_fixes import _make_model  # noqa: E402
from register_emos_phys_ai_v4_1 import _fmt, build_v4_1_config  # noqa: E402

from weather_quant.archive.parquet_store import ParquetArchiveStore  # noqa: E402
from weather_quant.domain.models import EventProbabilitySnapshot, StrategyVersionRecord  # noqa: E402
from weather_quant.replay.runner import execute_replay_isolated, load_replay_archive_inputs  # noqa: E402
from weather_quant.storage.database import Database  # noqa: E402
from weather_quant.strategy.engine import (  # noqa: E402
    StrategyStore,
    v6_1_1_multi_kelly_strict_manifest,
    v6_1_2_multi_kelly_strict_manifest,
)

DEFAULT_START_UTC = "2026-12-03T00:00:00+00:00"


def build_v6_1_2_variants() -> list[tuple[str, StrategyVersionRecord]]:
    """Return ordered list of (label, StrategyVersionRecord) candidates for A/B replay."""
    now = datetime.now(timezone.utc)
    v611 = v6_1_1_multi_kelly_strict_manifest(now)
    v611_cfg = dict(v611.config_json)

    fee_only = v611.model_copy(
        update={
            "strategy_version": "kelly-multi-strict-v6.1.2-fee",
            "description": "v6.1.1 + Bug #3 taker entry fee profit-take floor (+4c)",
            "config_json": {
                **v611_cfg,
                "profit_take_min_profit": 0.04,
                "account_entry_fee_in_profit_take": True,
            },
        }
    )
    var_a = v611.model_copy(
        update={
            "strategy_version": "kelly-multi-strict-v6.1.2-a",
            "description": "v6.1.1 + fee fix + Variant A (modal NO min_edge=0.11, 0.5x Kelly)",
            "config_json": {
                **v611_cfg,
                "profit_take_min_profit": 0.04,
                "account_entry_fee_in_profit_take": True,
                "modal_no_min_edge": 0.11,
                "modal_no_kelly_multiplier": 0.5,
            },
        }
    )
    var_b = v611.model_copy(
        update={
            "strategy_version": "kelly-multi-strict-v6.1.2-b",
            "description": "v6.1.1 + fee fix + Variant B (min_buy_no_price=0.50)",
            "config_json": {
                **v611_cfg,
                "profit_take_min_profit": 0.04,
                "account_entry_fee_in_profit_take": True,
                "min_buy_no_price": 0.50,
            },
        }
    )
    v612 = v6_1_2_multi_kelly_strict_manifest(now)
    return [
        ("v6.1.1 (base)", v611),
        ("v6.1.2-fee", fee_only),
        ("v6.1.2-A (modal)", var_a),
        ("v6.1.2-B (floor)", var_b),
        ("v6.1.2 (A+B+cap)", v612),
    ]


async def run_strategy_ab(
    *,
    start_utc_raw: str,
    model_version: str,
    register_winner: str | None,
    activate: bool,
    skip_replay: bool,
) -> None:
    variants = build_v6_1_2_variants()
    if register_winner is not None:
        selected = next((rec for _, rec in variants if rec.strategy_version == register_winner), None)
        if selected is None:
            valid = [rec.strategy_version for _, rec in variants]
            raise ValueError(f"Unknown strategy {register_winner!r}; choose from {valid}")
        db_reg = Database(str(ROOT / "data" / "weather_quant.db"))
        await db_reg.initialize()
        try:
            store = StrategyStore(db_reg)
            existing = {s.strategy_version: s for s in await db_reg.list_strategy_versions()}
            if selected.strategy_version in existing:
                await db_reg.conn.execute(
                    "UPDATE strategy_versions SET config_json = ?, description = ? WHERE strategy_version = ?",
                    (json.dumps(selected.config_json), selected.description, selected.strategy_version),
                )
            else:
                await store.register_strategy_version(selected)
            if activate:
                await db_reg.conn.execute("UPDATE strategy_versions SET is_active = 0")
                await db_reg.conn.execute(
                    "UPDATE strategy_versions SET is_active = 1 WHERE strategy_version = ?",
                    (selected.strategy_version,),
                )
            await db_reg.conn.commit()
            print(f"Saved '{selected.strategy_version}' in SQLite (activate={activate}).", flush=True)
        finally:
            await db_reg.close()

    if skip_replay:
        return

    resolved_start = datetime.fromisoformat(start_utc_raw.replace("Z", "+00:00"))
    if resolved_start.tzinfo is None:
        resolved_start = resolved_start.replace(tzinfo=timezone.utc)
    else:
        resolved_start = resolved_start.astimezone(timezone.utc)

    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    try:
        existing_models = {m.model_version: m for m in await db.list_model_versions()}
        event_list = await db.list_weather_events(active_only=False)
        event_ids = {e.event_id for e in event_list}
    finally:
        await db.close()

    if model_version in existing_models:
        model_rec = existing_models[model_version]
    else:
        base_v41 = existing_models.get("emos-phys-ai-v4.1")
        v41_cfg = dict(base_v41.config_json) if base_v41 and base_v41.config_json else build_v4_1_config()
        model_rec = _make_model(
            "emos-phys-ai-v4.2",
            {
                **v41_cfg,
                "use_unbiased_intraday_prior": True,
                "use_freshest_premarket_bias": True,
                "align_cloud_cover_to_day": True,
            },
            base_v41,
        )

    store = ParquetArchiveStore(ROOT / "data" / "archive")
    t0 = time.perf_counter()
    print(f"Loading archive (>= {resolved_start.isoformat()}) for model={model_rec.model_version}...", flush=True)
    book_scan, all_ensembles, all_metars, prior_ensembles, prior_metars, start_utc, resolved_end = (
        load_replay_archive_inputs(
            archive_store=store,
            events=event_list,
            model_rec=model_rec,
            dataset_start_utc=resolved_start,
            dataset_end_utc=None,
            load_prior_history=True,
        )
    )
    print(
        f"Loaded in {time.perf_counter() - t0:.1f}s: books={book_scan.row_count:,}, "
        f"ensembles={len(all_ensembles):,}, metars={len(all_metars):,}",
        flush=True,
    )

    # Share probability snapshots across all strategy variants so only the first replay pays NWP cost
    shared_prob_cache: dict[tuple[Any, ...], EventProbabilitySnapshot] = {}
    print(f"\n=== STRATEGY A/B ({resolved_start.date()}..{resolved_end.date()}, model={model_rec.model_version}) ===", flush=True)
    for label, strat_rec in variants:
        tr = time.perf_counter()
        last_pct = [0]

        def _prog(p: dict[str, Any], _lbl: str = label, _tr: float = tr, _lp: list[int] = last_pct) -> None:
            pct = int(p.get("pct", 0))
            if pct >= _lp[0] + 20 or pct >= 99:
                _lp[0] = pct
                print(f"  [{_lbl}] {pct}% elapsed={time.perf_counter() - _tr:.1f}s", flush=True)

        res = await execute_replay_isolated(
            events=event_list,
            model_rec=model_rec,
            strategy_rec=strat_rec,
            ensembles=all_ensembles,
            metars=all_metars,
            dataset_start_utc=start_utc,
            dataset_end_utc=resolved_end,
            decision_times=None,
            strict_temporal=True,
            mos_model=None,
            recent_bias_by_station=None,
            prior_ensembles=prior_ensembles,
            prior_metars=prior_metars,
            progress_cb=_prog,
            prob_cache=shared_prob_cache,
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
        ent = d.get("decision_entry", {})
        st = d.get("strategy", {})
        gates = d.get("gates", {})
        print(
            f"\n[{label} | {strat_rec.strategy_version}] ({time.perf_counter() - tr:.1f}s) gates={gates.get('reasons')}\n"
            f"  Entry  ({ent.get('market_sample_count')}/{ent.get('sample_count')}): "
            f"dLL={_fmt(ent.get('delta_log_loss'), signed=True)} LL={_fmt(ent.get('model_log_loss'))} "
            f"Brier={_fmt(ent.get('model_brier'))} RPS={_fmt(ent.get('model_rps'))}\n"
            f"  Trade  : Trades={s.trade_count} Fill={s.fill_rate * 100:.1f}% "
            f"PnL=${s.net_pnl_usd:+.2f} DD={_fmt(st.get('max_drawdown_pct'), digits=2)}% "
            f"MakerCLV30={_fmt(st.get('maker_clv_30m'), signed=True)}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Strategy A/B replay for v6.1.2 variants.")
    parser.add_argument("--start-utc", default=DEFAULT_START_UTC)
    parser.add_argument("--model", default="emos-phys-ai-v4.2")
    parser.add_argument("--register", default=None, help="Strategy version string to save to DB.")
    parser.add_argument("--activate", action="store_true", help="Activate --register strategy version in DB.")
    parser.add_argument("--skip-replay", action="store_true")
    args = parser.parse_args()
    if args.activate and not args.register:
        args.register = "kelly-multi-strict-v6.1.2"
    asyncio.run(
        run_strategy_ab(
            start_utc_raw=args.start_utc,
            model_version=args.model,
            register_winner=args.register,
            activate=args.activate,
            skip_replay=args.skip_replay,
        )
    )


if __name__ == "__main__":
    main()
