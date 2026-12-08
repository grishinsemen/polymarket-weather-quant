"""Full 48h A/B Experiment Replay: kelly-multi-strict-v6.2 vs kelly-multi-strict-v6.1.2 on emos-phys-ai-v4.3.

Uses a shared ``prob_cache`` across both strategy runs so NWP probability computation
is executed only once per tick.
"""

from __future__ import annotations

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
)


def _fmt(v: float | None, d: int = 4, signed: bool = False) -> str:
    if v is None:
        return "   n/a"
    return f"{v:{'+' if signed else ''}.{d}f}"


async def main() -> None:
    t0 = time.perf_counter()
    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    models = {m.model_version: m for m in await db.list_model_versions()}
    events = await db.list_weather_events(active_only=False)
    await db.close()

    event_ids = {e.event_id for e in events}
    m43 = models["emos-phys-ai-v4.3"]
    now = datetime.now(timezone.utc)
    s612 = v6_1_2_multi_kelly_strict_manifest(now)
    s62 = v6_2_multi_kelly_strict_manifest(now)

    archive = ParquetArchiveStore(ROOT / "data" / "archive")
    metars = archive.read_metar_observations()
    end_utc = max(m.ingested_at_utc for m in metars)
    if end_utc.tzinfo is None:
        end_utc = end_utc.replace(tzinfo=timezone.utc)
    else:
        end_utc = end_utc.astimezone(timezone.utc)
    start_utc = end_utc - timedelta(hours=48)

    print(f"=== 48h STRATEGY A/B REPLAY: v6.1.2 vs v6.2 on {m43.model_version} ===", flush=True)
    print(f"Window: {start_utc.isoformat()} -> {end_utc.isoformat()}", flush=True)

    book_scan, all_ensembles, all_metars, prior_ensembles, prior_metars, resolved_start, resolved_end = (
        load_replay_archive_inputs(
            archive_store=archive,
            events=events,
            model_rec=m43,
            dataset_start_utc=start_utc,
            dataset_end_utc=end_utc,
            load_prior_history=True,
        )
    )
    print(
        f"Loaded archive inputs in {time.perf_counter() - t0:.1f}s "
        f"(books={book_scan.row_count:,}, ensembles={len(all_ensembles):,}, metars={len(all_metars):,})",
        flush=True,
    )

    shared_prob_cache: dict[tuple[Any, ...], EventProbabilitySnapshot] = {}
    rows = []
    for label, s_rec in (("v4.3 + v6.1.2", s612), ("v4.3 + v6.2", s62)):
        ts = time.perf_counter()
        last_pct = [0]

        def _prog(p: dict, _lbl: str = label, _ts: float = ts, _lp: list[int] = last_pct) -> None:
            pct = int(p.get("pct", 0))
            if pct >= _lp[0] + 25 or pct >= 99:
                _lp[0] = pct
                print(f"  [{_lbl}] {pct}% ({time.perf_counter() - _ts:.1f}s)", flush=True)

        res = await execute_replay_isolated(
            events=events,
            model_rec=m43,
            strategy_rec=s_rec,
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
            prob_cache=shared_prob_cache,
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
        print(f"\n--- {label} ({dt:.1f}s) ---", flush=True)
        print(
            f"  PM ({pm.get('market_sample_count')}/{pm.get('sample_count')}): "
            f"LL={_fmt(pm.get('model_log_loss'))} vs Mkt={_fmt(pm.get('market_log_loss'))} "
            f"(dLL={_fmt(pm.get('delta_log_loss'), signed=True)}) | Brier={_fmt(pm.get('model_brier'))}",
            flush=True,
        )
        print(
            f"  EN ({en.get('market_sample_count')}/{en.get('sample_count')}): "
            f"LL={_fmt(en.get('model_log_loss'))} vs Mkt={_fmt(en.get('market_log_loss'))} "
            f"(dLL={_fmt(en.get('delta_log_loss'), signed=True)}) | PIT={_fmt(en.get('pit_mean'), 3)}",
            flush=True,
        )
        print(
            f"  Strategy: Trades={s.trade_count} | FillRate={_fmt(s.fill_rate, 3)} | "
            f"PnL={_fmt(s.net_pnl_usd, 2, signed=True)} USD | MaxDD={_fmt(st.get('max_drawdown_pct'), 2)}% | "
            f"CLV30={_fmt(st.get('primary_clv_30m'), 4, signed=True)} (Maker={_fmt(st.get('maker_clv_30m'), 4, signed=True)}, "
            f"Taker={_fmt(st.get('taker_clv_30m'), 4, signed=True)}) | MidDrift30={_fmt(st.get('midpoint_drift_30m'), 4, signed=True)} | "
            f"TakerDrift30={_fmt(st.get('taker_midpoint_drift_30m'), 4, signed=True)}",
            flush=True,
        )
        print(
            f"  Stations: {st.get('profitable_stations')}/{st.get('total_traded_stations')} | "
            f"Best={st.get('best_station')} | Worst={st.get('worst_station')}",
            flush=True,
        )
        print(f"  Gates: overall={g.get('overall_pass')}, reasons={g.get('reasons')}", flush=True)
        rows.append((label, s, d))

    print("\n=== SIDE-BY-SIDE DELTA (v6.2 - v6.1.2 on v4.3) ===", flush=True)
    s1, d1 = rows[0][1], rows[0][2]
    s2, d2 = rows[1][1], rows[1][2]
    st1, st2 = d1.get("strategy") or {}, d2.get("strategy") or {}
    print(f"  Trades:   {s1.trade_count} -> {s2.trade_count} ({s2.trade_count - s1.trade_count:+d})", flush=True)
    print(f"  FillRate: {_fmt(s1.fill_rate, 3)} -> {_fmt(s2.fill_rate, 3)}", flush=True)
    print(f"  PnL:      {_fmt(s1.net_pnl_usd, 2, signed=True)} -> {_fmt(s2.net_pnl_usd, 2, signed=True)} ({s2.net_pnl_usd - s1.net_pnl_usd:+.2f} USD)", flush=True)
    print(f"  MaxDD:    {_fmt(st1.get('max_drawdown_pct'), 2)}% -> {_fmt(st2.get('max_drawdown_pct'), 2)}%", flush=True)
    print(f"  CLV30:    {_fmt(st1.get('primary_clv_30m'), 4, signed=True)} -> {_fmt(st2.get('primary_clv_30m'), 4, signed=True)}", flush=True)
    print(f"  MidDrift: {_fmt(st1.get('midpoint_drift_30m'), 4, signed=True)} -> {_fmt(st2.get('midpoint_drift_30m'), 4, signed=True)}", flush=True)
    print(f"  Total elapsed: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
