"""Backfill strictly-causal NOAA AWS S3 HRRR & NBM GRIB2 cycles (Dec 2-6) and run v4.7 vs v4.6 A/B.

Zero future leakage: each archived US EnsembleSnapshot only receives an AWS S3 HRRR/NBM cycle
whose real publication time (cycle_init_utc + 52m) is strictly < ens.ingested_at_utc.
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.discovery.stations import STATION_CATALOG
from weather_quant.domain.models import ModelVersionRecord, Polarity
from weather_quant.feeds.direct_nwp import NoaaS3Grib2PointClient
from weather_quant.replay.runner import execute_replay_isolated, load_replay_archive_inputs
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import v6_3_3_multi_kelly_strict_manifest

CACHE_PATH = ROOT / "data" / "cache" / "s3_direct_nwp_dec2_dec6.json"
START_UTC = datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc)
END_UTC = datetime(2026, 12, 6, 17, 10, 19, 233528, tzinfo=timezone.utc)
PUBLISH_LAG = timedelta(minutes=52)


async def fetch_or_load_s3_cycles() -> dict[str, dict[str, dict[str, Any]]]:
    """Fetch (or load from disk cache) 6-hourly HRRR + NBM cycles for 2026-12-01 12Z .. 2026-12-06 18Z."""
    if CACHE_PATH.exists():
        data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        if data.get("hrrr") and data.get("nbm"):
            print(f"[cache] Loaded {len(data['hrrr'])} HRRR and {len(data['nbm'])} NBM cycles from {CACHE_PATH}", flush=True)
            return data

    us_stations = [s for s in STATION_CATALOG.values() if s.country.strip().upper() == "US"]
    # 00/06/12/18Z cycles (HRRR runs 48h on synoptic cycles, NBM runs 36h+ every hour)
    cycles: list[datetime] = []
    cur = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    while cur <= datetime(2026, 12, 6, 16, 0, tzinfo=timezone.utc):
        cycles.append(cur)
        cur += timedelta(hours=6)

    client = NoaaS3Grib2PointClient(timeout_seconds=18.0, max_concurrency=8)
    out: dict[str, dict[str, dict[str, Any]]] = {"hrrr": {}, "nbm": {}}
    t0 = time.perf_counter()

    # Fetch 1..30h for each 6-hourly synoptic cycle (covers full local day for all US timezones)
    fh_list = list(range(1, 31))
    for idx, cyc in enumerate(cycles, start=1):
        c_iso = cyc.isoformat()
        hrrr_map, nbm_map = await asyncio.gather(
            client.fetch_cycle_hourly_temps("hrrr", cyc, fh_list, us_stations),
            client.fetch_cycle_hourly_temps("nbm", cyc, fh_list, us_stations),
        )
        if hrrr_map:
            out["hrrr"][c_iso] = hrrr_map
        if nbm_map:
            out["nbm"][c_iso] = nbm_map
        print(
            f"  [{idx:02d}/{len(cycles)}] {cyc.strftime('%Y-%m-%d %HZ')}: "
            f"HRRR={len(hrrr_map)} st, NBM={len(nbm_map)} st ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(out), encoding="utf-8")
    print(f"[saved] {CACHE_PATH} ({CACHE_PATH.stat().st_size/1024:.0f} KB)", flush=True)
    return out


def attach_causal_direct_nwp(ensembles: list[Any], s3_cache: dict[str, dict[str, dict[str, Any]]]) -> list[Any]:
    """Return shallow copies of US ensembles with strictly-causal direct_nwp attached (publish_utc < ingested_at_utc)."""
    hrrr_cycles = sorted((datetime.fromisoformat(k), k) for k in s3_cache.get("hrrr", {}))
    nbm_cycles = sorted((datetime.fromisoformat(k), k) for k in s3_cache.get("nbm", {}))

    def _latest_causal(cycles: list[tuple[datetime, str]], ingested: datetime) -> str | None:
        best: str | None = None
        for cyc_dt, c_iso in cycles:
            if cyc_dt + PUBLISH_LAG < ingested:
                best = c_iso
            else:
                break
        return best

    out = []
    attached_hrrr = 0
    attached_nbm = 0
    for ens in ensembles:
        icao = ens.station_icao.strip().upper()
        st = STATION_CATALOG.get(icao)
        if st is None or st.country.strip().upper() != "US":
            out.append(ens)
            continue
        ing = ens.ingested_at_utc
        if ing.tzinfo is None:
            ing = ing.replace(tzinfo=timezone.utc)
        h_iso = _latest_causal(hrrr_cycles, ing)
        n_iso = _latest_causal(nbm_cycles, ing)
        dnwp: dict[str, Any] = dict((ens.metadata or {}).get("direct_nwp") or {})
        if h_iso and icao in s3_cache["hrrr"].get(h_iso, {}):
            dnwp["hrrr_direct_hourly"] = s3_cache["hrrr"][h_iso][icao]
            attached_hrrr += 1
        if n_iso and icao in s3_cache["nbm"].get(n_iso, {}):
            dnwp["nbm_direct_hourly"] = s3_cache["nbm"][n_iso][icao]
            attached_nbm += 1
        if dnwp:
            new_meta = dict(ens.metadata or {})
            new_meta["direct_nwp"] = dnwp
            out.append(ens.model_copy(update={"metadata": new_meta}))
        else:
            out.append(ens)
    print(f"[attach] US ensembles enriched strictly causally: HRRR={attached_hrrr}, NBM={attached_nbm}", flush=True)
    return out


async def main() -> None:
    s3_cache = await fetch_or_load_s3_cycles()

    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    models = {m.model_version: m for m in await db.list_model_versions()}
    all_events = await db.list_weather_events(active_only=False)
    await db.close()

    events = [e for e in all_events if e.local_date >= START_UTC.date()]
    us_events = [e for e in events if e.station.country.strip().upper() == "US"]
    v46 = models["emos-phys-ai-v4.6"]
    v47_cfg = dict(v46.config_json or {})
    v47_cfg["use_direct_nwp_override"] = True
    v47 = ModelVersionRecord(
        model_version="emos-phys-ai-v4.7",
        model_type=v46.model_type,
        description="V4.7 Direct Low-Latency NWP: v4.6 + direct AWS S3 HRRR/NBM GRIB2 override for US stations",
        feature_schema_hash=v46.feature_schema_hash,
        train_start_utc=v46.train_start_utc,
        train_end_utc=v46.train_end_utc,
        config_json=v47_cfg,
        is_active=False,
        created_at_utc=datetime.now(timezone.utc),
    )

    archive = ParquetArchiveStore(ROOT / "data" / "archive")
    s_scan, s_ens, s_met, s_p_ens, s_p_met, s_rs, s_re = load_replay_archive_inputs(
        archive_store=archive,
        events=us_events,
        model_rec=v46,
        dataset_start_utc=START_UTC,
        dataset_end_utc=END_UTC,
        load_prior_history=True,
    )
    enriched_ens = attach_causal_direct_nwp(s_ens, s3_cache)
    enriched_prior = attach_causal_direct_nwp(s_p_ens, s3_cache)
    strat = v6_3_3_multi_kelly_strict_manifest(END_UTC)

    def _chunk_iter(ticks: list[datetime]) -> Any:
        return archive.iter_orderbook_tick_chunks(
            ticks=ticks,
            file_ranges=s_scan.file_ranges,
            start_utc=s_rs,
            end_utc=s_re,
            event_ids={e.event_id for e in us_events},
            max_ticks_per_chunk=120,
            include_subbar_extremes=True,
        )

    print("\n=== 1) US BRAIN-ONLY A/B (v4.6 vs v4.7 on Dec 2-6, strictly causal S3 HRRR/NBM) ===", flush=True)
    for label, m_rec, ens_in, p_ens_in in [
        ("v4.6 (Open-Meteo)", v46, s_ens, s_p_ens),
        ("v4.7 (+Direct S3 HRRR/NBM)", v47, enriched_ens, enriched_prior),
    ]:
        t1 = time.perf_counter()
        res = await execute_replay_isolated(
            events=us_events,
            model_rec=m_rec,
            strategy_rec=strat,
            ensembles=ens_in,
            metars=s_met,
            dataset_start_utc=s_rs,
            dataset_end_utc=s_re,
            decision_times=None,
            strict_temporal=True,
            mos_model=None,
            recent_bias_by_station=None,
            prior_ensembles=p_ens_in,
            prior_metars=s_p_met,
            progress_cb=None,
            replay_mode="brain_only",
            prob_cache={},
            book_scan=s_scan,
            book_chunk_iter_fn=_chunk_iter,
        )
        d = res.summary.diagnostics or {}
        pre = d.get("premarket") or {}
        dec = d.get("decision_entry") or {}
        print(
            f"  {label:28s} ({time.perf_counter()-t1:.1f}s) | "
            f"Pre(n={pre.get('market_sample_count')}): LL={pre.get('model_log_loss')} dLL={pre.get('delta_log_loss')} BSS={pre.get('brier_skill_score')} | "
            f"Intra(n={dec.get('market_sample_count')}): LL={dec.get('model_log_loss')} dLL={dec.get('delta_log_loss')} BSS={dec.get('brier_skill_score')}",
            flush=True,
        )

    if "--with-fast-replay" not in sys.argv:
        return

    print("\n=== 2) US MAKER-FAITHFUL REPLAY A/B (v4.6 vs v4.7 on v6.3.3) ===", flush=True)
    for label, m_rec, ens_in, p_ens_in in [
        ("v4.6 + v6.3.3 (US)", v46, s_ens, s_p_ens),
        ("v4.7 + v6.3.3 (US)", v47, enriched_ens, enriched_prior),
    ]:
        t1 = time.perf_counter()
        res = await execute_replay_isolated(
            events=us_events,
            model_rec=m_rec,
            strategy_rec=strat,
            ensembles=ens_in,
            metars=s_met,
            dataset_start_utc=s_rs,
            dataset_end_utc=s_re,
            decision_times=None,
            strict_temporal=True,
            mos_model=None,
            recent_bias_by_station=None,
            prior_ensembles=p_ens_in,
            prior_metars=s_p_met,
            progress_cb=None,
            replay_mode="fast",
            prob_cache={},
            book_scan=s_scan,
            book_chunk_iter_fn=_chunk_iter,
        )
        s = res.summary
        st = (s.diagnostics or {}).get("strategy") or {}
        dec = (s.diagnostics or {}).get("decision_entry") or {}
        mk = sum(1 for t in res.trade_log if t.side == "BUY" and t.is_maker)
        print(
            f"  {label:24s} ({time.perf_counter()-t1:.1f}s) | "
            f"PnL={s.net_pnl_usd:+6.2f}$ DD={s.max_drawdown_usd:5.2f}$ MakerBuy={mk} "
            f"AvgCLV={s.avg_clv:+.4f} Maker30m={st.get('maker_clv_30m')} DecBSS={dec.get('brier_skill_score')}",
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
