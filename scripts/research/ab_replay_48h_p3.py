"""Full 48h A/B Experiment Replay on fixed P3.0 ReplayRunner: v4.2 / v4.3 / v4.4 x v6.1.2 / v6.2 / v6.3."""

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
    v6_2_multi_kelly_strict_manifest,
    v6_3_1_multi_kelly_strict_manifest,
    v6_3_multi_kelly_strict_manifest,
)


def _fmt(v: float | None, d: int = 4, signed: bool = False) -> str:
    if v is None:
        return "   n/a"
    return f"{v:{'+' if signed else ''}.{d}f}"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--v44-strategies-only",
        action="store_true",
        help="Run fast 48h comparison on emos-phys-ai-v4.4 across v6.1.2 vs v6.3 vs v6.3.1",
    )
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
        "kelly-multi-strict-v6.2": v6_2_multi_kelly_strict_manifest(now),
        "kelly-multi-strict-v6.3": v6_3_multi_kelly_strict_manifest(now),
        "kelly-multi-strict-v6.3.1": v6_3_1_multi_kelly_strict_manifest(now),
    }

    archive = ParquetArchiveStore(ROOT / "data" / "archive")
    metars = archive.read_metar_observations()
    end_utc = max(m.ingested_at_utc for m in metars)
    end_utc = end_utc.replace(tzinfo=timezone.utc) if end_utc.tzinfo is None else end_utc.astimezone(timezone.utc)
    start_utc = end_utc - timedelta(hours=48)

    m44 = models["emos-phys-ai-v4.4"]
    book_scan, all_ensembles, all_metars, prior_ensembles, prior_metars, resolved_start, resolved_end = (
        load_replay_archive_inputs(
            archive_store=archive,
            events=events,
            model_rec=m44,
            dataset_start_utc=start_utc,
            dataset_end_utc=end_utc,
            load_prior_history=True,
        )
    )
    print(f"=== 48h P3 HONEST A/B REPLAY ({start_utc.isoformat()} -> {end_utc.isoformat()}) ===", flush=True)
    print(
        f"Loaded inputs in {time.perf_counter() - t0:.1f}s "
        f"(books={book_scan.row_count:,}, ens={len(all_ensembles):,}, metars={len(all_metars):,}, prior_ens={len(prior_ensembles):,}, prior_met={len(prior_metars):,})",
        flush=True,
    )

    prob_caches: dict[str, dict[tuple[Any, ...], EventProbabilitySnapshot]] = {}
    if args.v44_strategies_only:
        matrix = [
            ("v4.4 + v6.1.2", "emos-phys-ai-v4.4", "kelly-multi-strict-v6.1.2"),
            ("v4.4 + v6.3", "emos-phys-ai-v4.4", "kelly-multi-strict-v6.3"),
            ("v4.4 + v6.3.1", "emos-phys-ai-v4.4", "kelly-multi-strict-v6.3.1"),
        ]
    else:
        matrix = [
            ("v4.2 + v6.1.2", "emos-phys-ai-v4.2", "kelly-multi-strict-v6.1.2"),
            ("v4.3 + v6.1.2", "emos-phys-ai-v4.3", "kelly-multi-strict-v6.1.2"),
            ("v4.3 + v6.2", "emos-phys-ai-v4.3", "kelly-multi-strict-v6.2"),
            ("v4.4 + v6.1.2", "emos-phys-ai-v4.4", "kelly-multi-strict-v6.1.2"),
            ("v4.4 + v6.3", "emos-phys-ai-v4.4", "kelly-multi-strict-v6.3"),
            ("v4.4 + v6.3.1", "emos-phys-ai-v4.4", "kelly-multi-strict-v6.3.1"),
        ]

    summary_rows: list[str] = []
    for label, mv, sv in matrix:
        ts = time.perf_counter()
        cache = prob_caches.setdefault(mv, {})
        last_pct = [0]

        def _prog(p: dict, _lbl: str = label, _ts: float = ts, _lp: list[int] = last_pct) -> None:
            pct = int(p.get("pct", 0))
            if pct >= _lp[0] + 25 or pct >= 99:
                _lp[0] = pct
                print(f"  [{_lbl}] {pct}% ({time.perf_counter() - _ts:.1f}s)", flush=True)

        res = await execute_replay_isolated(
            events=events,
            model_rec=models[mv],
            strategy_rec=strats[sv],
            ensembles=all_ensembles,
            metars=all_metars,
            dataset_start_utc=resolved_start,
            dataset_end_utc=resolved_end,
            decision_times=None,
            strict_temporal=True,
            mos_model=None,
            recent_bias_by_station=None,
            prior_ensembles=prior_ensembles,
            prior_metars=prior_metars,
            progress_cb=_prog,
            prob_cache=cache,
            book_scan=book_scan,
            book_chunk_iter_fn=lambda t: archive.iter_orderbook_tick_chunks(
                ticks=t,
                file_ranges=book_scan.file_ranges,
                start_utc=resolved_start,
                end_utc=resolved_end,
                event_ids=event_ids or None,
            ),
        )
        dt = time.perf_counter() - ts
        s = res.summary
        d = s.diagnostics or {}
        pm = d.get("premarket") or {}
        en = d.get("decision_entry") or {}
        st = d.get("strategy") or {}
        g = d.get("gates") or {}
        makers = sum(1 for t in res.trade_log if t.side == "BUY" and t.is_maker)
        takers = sum(1 for t in res.trade_log if t.side == "BUY" and not t.is_maker)
        line = (
            f"{label:15s} | PM({pm.get('market_sample_count',0):2d}/{pm.get('sample_count',0):2d}) "
            f"LL={_fmt(pm.get('model_log_loss'))} vs {_fmt(pm.get('market_log_loss'))} "
            f"(dLL={_fmt(pm.get('delta_log_loss'), signed=True)}) | "
            f"EN({en.get('market_sample_count',0):2d}) LL={_fmt(en.get('model_log_loss'))} "
            f"(dLL={_fmt(en.get('delta_log_loss'), signed=True)}) | "
            f"Trades={s.trade_count:2d} (M={makers}/T={takers}) FillR={_fmt(s.fill_rate, 3)} | "
            f"PnL={_fmt(s.net_pnl_usd, 2, signed=True)} DD={_fmt(st.get('max_drawdown_pct'), 2)}% | "
            f"CLV30={_fmt(st.get('primary_clv_30m'), 4, signed=True)} "
            f"Maker={_fmt(st.get('maker_clv_30m'), 4, signed=True)} "
            f"Taker={_fmt(st.get('taker_clv_30m'), 4, signed=True)} "
            f"Drift30={_fmt(st.get('midpoint_drift_30m'), 4, signed=True)} | "
            f"Best={st.get('best_station')} Worst={st.get('worst_station')} | "
            f"Pass={g.get('overall_pass')} ({dt:.1f}s)"
        )
        print("  -> " + line, flush=True)
        summary_rows.append(line)

    print("\n=== SUMMARY TABLE ===", flush=True)
    for row in summary_rows:
        print(row, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
