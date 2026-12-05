"""Full Contour-1 + Contour-2 48h A/B Experiment Replay: emos-phys-ai-v4.3 vs emos-phys-ai-v4.2 on kelly-multi-strict-v6.1.2."""

from __future__ import annotations

import asyncio
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.replay.runner import execute_replay_isolated, load_replay_archive_inputs
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import v6_1_2_multi_kelly_strict_manifest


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
    m42 = models["emos-phys-ai-v4.2"]
    m43 = models["emos-phys-ai-v4.3"]
    strat = v6_1_2_multi_kelly_strict_manifest(datetime.now(timezone.utc))

    archive = ParquetArchiveStore(ROOT / "data" / "archive")
    metars = archive.read_metar_observations()
    end_utc = max(m.ingested_at_utc for m in metars)
    if end_utc.tzinfo is None:
        end_utc = end_utc.replace(tzinfo=timezone.utc)
    else:
        end_utc = end_utc.astimezone(timezone.utc)
    start_utc = end_utc - timedelta(hours=48)

    print(f"=== 48h A/B REPLAY: v4.2 vs v4.3 on {strat.strategy_version} ===", flush=True)
    print(f"Window: {start_utc.isoformat()} -> {end_utc.isoformat()}", flush=True)

    book_scan, all_ensembles, all_metars, prior_ensembles, prior_metars, resolved_start, resolved_end = (
        load_replay_archive_inputs(
            archive_store=archive,
            events=events,
            model_rec=m42,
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

    rows = []
    for label, m_rec in (("v4.2 + v6.1.2", m42), ("v4.3 + v6.1.2", m43)):
        ts = time.perf_counter()
        last_pct = [0]

        def _prog(p: dict, _lbl: str = label, _ts: float = ts, _lp: list[int] = last_pct) -> None:
            pct = int(p.get("pct", 0))
            if pct >= _lp[0] + 25 or pct >= 99:
                _lp[0] = pct
                print(f"  [{_lbl}] {pct}% ({time.perf_counter() - _ts:.1f}s)", flush=True)

        res = await execute_replay_isolated(
            events=events,
            model_rec=m_rec,
            strategy_rec=strat,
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
            f"(dLL={_fmt(pm.get('delta_log_loss'), signed=True)}) | Brier={_fmt(pm.get('model_brier'))} | PIT={_fmt(pm.get('pit_mean'), 3)}",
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
            f"Taker={_fmt(st.get('taker_clv_30m'), 4, signed=True)}) | MidDrift30={_fmt(st.get('midpoint_drift_30m'), 4, signed=True)}",
            flush=True,
        )
        print(f"  Gates: overall={g.get('overall_pass')}, reasons={g.get('reasons')}", flush=True)
        rows.append((label, s, d))

    print("\n=== SIDE-BY-SIDE DELTA (v4.3 - v4.2) ===", flush=True)
    s42, d42 = rows[0][1], rows[0][2]
    s43, d43 = rows[1][1], rows[1][2]
    ll42 = (d42.get("premarket") or {}).get("model_log_loss")
    ll43 = (d43.get("premarket") or {}).get("model_log_loss")
    if ll42 is not None and ll43 is not None:
        print(f"  PM LL gain (v4.2 - v4.3): {ll42 - ll43:+.4f}", flush=True)
    print(f"  PnL delta: {s43.net_pnl_usd - s42.net_pnl_usd:+.2f} USD", flush=True)
    print(f"  Total elapsed: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
