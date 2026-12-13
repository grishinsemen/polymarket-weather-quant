"""Isolated A/B Experiment Replay for P0 #1 (emos-phys-ai-v4.5) and P1 #3 (kelly-multi-strict-v6.3.2).

1. Fast Brain-Only comparison on Shadow Era (2026-12-02 -> latest) comparing v4.4 vs v4.5.
2. Full 48h isolated Strategy Replay comparing:
   - v4.4 + v6.1.2 (current live baseline)
   - v4.4 + v6.3.1
   - v4.5 + v6.3.1
   - v4.5 + v6.3.2
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.domain.models import EventProbabilitySnapshot
from weather_quant.replay.runner import execute_replay_isolated, load_replay_archive_inputs
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    v6_1_2_multi_kelly_strict_manifest,
    v6_3_1_multi_kelly_strict_manifest,
    v6_3_2_multi_kelly_strict_manifest,
)


def _fmt(v: float | None, d: int = 4, signed: bool = False) -> str:
    if v is None:
        return "   n/a"
    return f"{v:{'+' if signed else ''}.{d}f}"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("1", "2", "all"), default="all")
    parser.add_argument("--models", default="emos-phys-ai-v4.4,emos-phys-ai-v4.5,emos-phys-ai-v4.6")
    args = parser.parse_args()
    t0 = time.perf_counter()
    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    models = {m.model_version: m for m in await db.list_model_versions()}
    events = await db.list_weather_events(active_only=False)
    await db.close()

    event_ids = {e.event_id for e in events}
    now = datetime.now(timezone.utc)
    strats = {
        "kelly-multi-strict-v6.1.2": v6_1_2_multi_kelly_strict_manifest(now),
        "kelly-multi-strict-v6.3.1": v6_3_1_multi_kelly_strict_manifest(now),
        "kelly-multi-strict-v6.3.2": v6_3_2_multi_kelly_strict_manifest(now),
    }

    archive = ParquetArchiveStore(ROOT / "data" / "archive")
    metars = archive.read_metar_observations()
    end_utc = max(m.ingested_at_utc for m in metars)
    end_utc = end_utc.replace(tzinfo=timezone.utc) if end_utc.tzinfo is None else end_utc.astimezone(timezone.utc)

    # ---- PART 1: Brain-Only Shadow Era (2026-12-02 -> end_utc) ----
    if args.part in ("1", "all"):
        shadow_start = datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc)
        b_scan, b_ens, b_met, b_p_ens, b_p_met, b_rs, b_re = load_replay_archive_inputs(
            archive_store=archive,
            events=events,
            model_rec=models["emos-phys-ai-v4.5"],
            dataset_start_utc=shadow_start,
            dataset_end_utc=end_utc,
            load_prior_history=True,
        )
        print(f"=== PART 1: BRAIN-ONLY SHADOW ERA ({shadow_start.isoformat()} -> {end_utc.isoformat()}) ===", flush=True)
        target_mvs = [m.strip() for m in args.models.split(",") if m.strip()]
        for mv in target_mvs:
            if mv not in models:
                continue
            ts = time.perf_counter()
            res = await execute_replay_isolated(
                events=events,
                model_rec=models[mv],
                strategy_rec=strats["kelly-multi-strict-v6.3.1"],
                ensembles=b_ens,
                metars=b_met,
                dataset_start_utc=b_rs,
                dataset_end_utc=b_re,
                decision_times=None,
                strict_temporal=True,
                mos_model=None,
                recent_bias_by_station=None,
                prior_ensembles=b_p_ens,
                prior_metars=b_p_met,
                progress_cb=None,
                replay_mode="brain_only",
                book_scan=b_scan,
            )
            diag = res.summary.diagnostics or {}
            pre = diag.get("premarket") or {}
            dec = diag.get("decision_entry") or {}
            print(
                f"  {mv:18s} ({time.perf_counter()-ts:4.1f}s) | "
                f"Pre dLL={_fmt(pre.get('delta_log_loss'), 4, True)} BSS={_fmt(pre.get('brier_skill_score'), 3, True)} "
                f"LL={_fmt(pre.get('model_log_loss'), 4)} (n={pre.get('market_sample_count')}) | "
                f"Intraday dLL={_fmt(dec.get('delta_log_loss'), 4, True)} BSS={_fmt(dec.get('brier_skill_score'), 3, True)} "
                f"LL={_fmt(dec.get('model_log_loss'), 4)} Brier={_fmt(dec.get('model_brier'), 4)} (n={dec.get('market_sample_count')})",
                flush=True,
            )

    if args.part == "1":
        return

    # ---- PART 2: Full 48h Strategy A/B Replay ----
    start_48h = end_utc - timedelta(hours=48)
    s_scan, s_ens, s_met, s_p_ens, s_p_met, s_rs, s_re = load_replay_archive_inputs(
        archive_store=archive,
        events=events,
        model_rec=models["emos-phys-ai-v4.5"],
        dataset_start_utc=start_48h,
        dataset_end_utc=end_utc,
        load_prior_history=True,
    )
    print(f"\n=== PART 2: FULL 48H A/B REPLAY ({start_48h.isoformat()} -> {end_utc.isoformat()}) ===", flush=True)
    print(
        f"Loaded 48h inputs in {time.perf_counter() - t0:.1f}s "
        f"(books={s_scan.row_count:,}, ens={len(s_ens):,}, metars={len(s_met):,})",
        flush=True,
    )

    prob_caches: dict[str, dict[tuple[Any, ...], EventProbabilitySnapshot]] = {}
    matrix = [
        ("v4.4 + v6.1.2 (LIVE)", "emos-phys-ai-v4.4", "kelly-multi-strict-v6.1.2"),
        ("v4.4 + v6.3.1", "emos-phys-ai-v4.4", "kelly-multi-strict-v6.3.1"),
        ("v4.4 + v6.3.2", "emos-phys-ai-v4.4", "kelly-multi-strict-v6.3.2"),
        ("v4.5 + v6.3.2", "emos-phys-ai-v4.5", "kelly-multi-strict-v6.3.2"),
    ]

    for label, mv, sv in matrix:
        ts = time.perf_counter()
        cache = prob_caches.setdefault(mv, {})
        res = await execute_replay_isolated(
            events=events,
            model_rec=models[mv],
            strategy_rec=strats[sv],
            ensembles=s_ens,
            metars=s_met,
            dataset_start_utc=s_rs,
            dataset_end_utc=s_re,
            decision_times=None,
            strict_temporal=True,
            mos_model=None,
            recent_bias_by_station=None,
            prior_ensembles=s_p_ens,
            prior_metars=s_p_met,
            progress_cb=None,
            replay_mode="fast",
            prob_cache=cache,
            book_scan=s_scan,
            book_chunk_iter_fn=lambda t, _sr=s_rs, _er=s_re, _fr=s_scan.file_ranges: archive.iter_orderbook_tick_chunks(
                ticks=t,
                file_ranges=_fr,
                start_utc=_sr,
                end_utc=_er,
                event_ids=event_ids,
            ),
        )
        s = res.summary
        diag = s.diagnostics or {}
        st = diag.get("strategy") or {}
        dec = diag.get("decision_entry") or {}
        print(
            f"  {label:20s} ({time.perf_counter()-ts:4.1f}s) | "
            f"PnL={s.net_pnl_usd:+7.2f} ({s.net_return_pct:+5.1f}%) | "
            f"DD={s.max_drawdown_usd:5.2f} | "
            f"Trades={s.trade_count:3d} (fill={s.fill_rate*100:4.1f}%) | "
            f"CLV={_fmt(s.avg_clv, 4, True)} (30m={_fmt(st.get('primary_clv_30m'), 4, True)}) | "
            f"Dec dLL={_fmt(dec.get('delta_log_loss'), 4, True)} | "
            f"Stations={st.get('profitable_stations')}/{st.get('total_traded_stations')}",
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
