"""TDD acceptance tests for RAM (<=4GB) optimization, 0-diff parity, and asyncio event-loop responsiveness.

Covers:
1. Sync guard: HIST_BIAS_DIRECT_NWP_KEYS matches every key read by extract_clean_direct_nwp_slots_c
   and extract_direct_nwp_extremes_c (so future Block C additions cannot drift silently).
2. Bit-exact (==) golden parity between legacy read_latest_ensemble_snapshots and streaming compact
   read_historical_bias_ensemble_snapshots across synthetic edge cases:
   - collection gap, empty member_temps_json="[]", exact local midnight & 00:00+2h boundary,
   - DST transitions (23h spring-forward & 25h fall-back), unknown station outside STATION_CATALOG,
   - archive longer than bias_window_days (>60d) verifying D0/D+1/D+2 memoization 0-diff,
   - both use_freshest_premarket_bias=True/False,
   - WN3 overlay (v4.6.2b+wn3 and v4.6.2b+aicon+wn3) + without WN3 + direct_nwp + MOSMIX + d1_boundary_v2 + censored_max.
3. Bit-exact (==) golden parity on an isolated copy of real archived Parquet files (when present).
4. Reuse of already-loaded objects on reload, fail-safe cache retention + Telegram alert after 3 failures,
   and safe cold-start degradation (archiving continues, trading/reactive ticks safely skipped).
5. Non-blocking asyncio event loop: parallel 100ms pinger stays < 0.5s delay during full cycle.
6. 100% live Parquet preservation (WN3 p10/p90 + 22/22 Block C direct_nwp + shadow_models AICON + live arrays).
7. Fast /api/health (zero list_weather_events), O(1) get_latest_event_probability_snapshot, and
   _run_metar_poll_once_locked WN3 cold-start seeding (no UnboundLocalError).
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import shutil
import time
from array import array
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from weather_quant.api.app import create_app
from weather_quant.api.runtime import AutonomousRuntime
from weather_quant.archive.parquet_store import (
    HIST_BIAS_STRIPPED_TOP_METADATA_KEYS,
    ParquetArchiveStore,
    compact_historical_bias_snapshot,
)
from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    EnsembleSnapshot,
    MetarObservation,
    OrderBookSnapshot,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.feeds.weathernext import WN3_GEE_COLLECTION_0P05DEG, WeatherNextGeeShadowFeed
from weather_quant.probability.engine import (
    EnsembleProbabilityEngine,
    build_daily_bias_observations_from_history,
    get_latest_event_probability_snapshot,
    save_event_probability_snapshot,
)
from weather_quant.probability.manifests import (
    V4_6_2B_CANONICAL_CONFIG,
    v4_6_2b_aicon_wn3_model_manifest,
    v4_6_2b_wn3_model_manifest,
)
from weather_quant.probability.student_t_emos import (
    HIST_BIAS_DIRECT_NWP_KEYS,
    extract_clean_direct_nwp_slots_c,
    extract_direct_nwp_extremes_c,
)
from weather_quant.storage.database import Database


ALL_22_BLOCK_C_DIRECT_NWP_KEYS: tuple[str, ...] = (
    "nws_gridpoints_hourly",
    "national_local_hourly",
    "ecmwf_aifs_direct_cycle",
    "ecmwf_aifs_direct_hourly",
    "nbm_direct_hourly",
    "hrrr_subh_s3_cycle",
    "hrrr_subh_direct_15m",
    "ecmwf_ifs_direct_mx2t3",
    "ecmwf_ifs_direct_mn2t3",
    "hrrr_direct_hourly",
    "nws_wfo_minmax",
    "hrrr_s3_cycle",
    "nbm_s3_cycle",
    "ecmwf_ifs_extremes_cycle",
    "dwd_icon_d2_cycle",
    "rrfs_direct_tmax_hourly",
    "rrfs_direct_tmin_hourly",
    "nbm_v51_minmax",
    "rrfs_s3_cycle",
    "metno_locationforecast_hourly",
    "meteoswiss_icon_ch1_hourly",
    "intraday_lead_0p1c",
)


def _make_buckets(event_id: str, unit: str = "C", temps: tuple[int, ...] = (8, 9, 10, 11, 12, 13, 14)) -> list[Bucket]:
    buckets: list[Bucket] = []
    for idx, t in enumerate(temps):
        if idx == 0:
            label, lo, hi = f"{t}°{unit} or below", None, float(t)
        elif idx == len(temps) - 1:
            label, lo, hi = f"{t}°{unit} or higher", float(t), None
        else:
            label, lo, hi = f"{t}°{unit}", float(t), float(t)
        buckets.append(
            Bucket(
                bucket_id=f"{event_id}-b{idx}",
                market_id=f"{event_id}-m{idx}",
                token_id=f"{event_id}-tok{idx}",
                no_token_id=f"{event_id}-no{idx}",
                label=label,
                lower_bound=lo,
                upper_bound=hi,
                unit=unit,  # type: ignore[arg-type]
                outcome_index=idx,
            )
        )
    return buckets


def _make_event(station: Station, local_day: date, event_id: str, polarity: Polarity = Polarity.HIGHEST) -> WeatherEvent:
    unit = "F" if station.country == "US" else "C"
    temps = (46, 48, 50, 52, 54, 56) if unit == "F" else (8, 9, 10, 11, 12, 13, 14)
    return WeatherEvent(
        event_id=event_id,
        slug=f"{polarity.value.lower()}-{station.icao.lower()}-{local_day.isoformat()}",
        title=f"{polarity.value} temp {station.icao} {local_day.isoformat()}",
        url="https://polymarket.com",
        station=station,
        local_date=local_day,
        polarity=polarity,
        remark_tenths_enabled=(station.country == "US"),
        unit=unit,  # type: ignore[arg-type]
        buckets=_make_buckets(event_id, unit=unit, temps=temps),
        discovered_at_utc=datetime(local_day.year, local_day.month, local_day.day, 0, 0, tzinfo=timezone.utc)
        - timedelta(days=1),
    )


def _rich_ensemble(
    station: Station,
    *,
    event_id: str,
    start_utc: datetime,
    fetched_at_utc: datetime,
    ingested_at_utc: datetime,
    hours: int = 72,
    base_temp_c: float = 10.5,
    empty_members: bool = False,
) -> EnsembleSnapshot:
    ts = [start_utc + timedelta(hours=h) for h in range(hours)]
    ts_iso = [t.isoformat() for t in ts]
    members = (
        []
        if empty_members
        else [
            [round(base_temp_c + 0.15 * (m - 3) + 2.5 * (1.0 if 11 <= (t.hour % 24) <= 16 else 0.0), 3) for t in ts]
            for m in range(8)
        ]
    )
    hourly_mean = [
        round(base_temp_c + 2.5 * (1.0 if 11 <= (t.hour % 24) <= 16 else 0.0), 3)
        for t in ts
    ]
    day_strs = sorted({t.astimezone(ZoneInfo(station.timezone)).date().isoformat() for t in ts})
    wn3_hourly = {
        t.isoformat(): {
            "mean": round(hourly_mean[i] + 0.25, 3),
            "p10": round(hourly_mean[i] - 0.85, 3),
            "p90": round(hourly_mean[i] + 1.15, 3),
        }
        for i, t in enumerate(ts)
    }
    wn3_daily = {
        d_s: {
            "collection_id": WN3_GEE_COLLECTION_0P05DEG,
            "init_time_utc": fetched_at_utc.isoformat(),
            "ingestion_time_utc": ingested_at_utc.isoformat(),
            "tmax_mean_c": round(base_temp_c + 2.75, 3),
            "tmax_p10_c": round(base_temp_c + 1.65, 3),
            "tmax_p90_c": round(base_temp_c + 3.65, 3),
            "tmin_mean_c": round(base_temp_c + 0.25, 3),
            "tmin_p10_c": round(base_temp_c - 0.85, 3),
            "tmin_p90_c": round(base_temp_c + 1.15, 3),
        }
        for d_s in day_strs
    }
    direct_nwp: dict[str, Any] = {
        "nws_gridpoints_hourly": {"hourly_timestamps_utc": ts_iso, "hourly_c": [v + 0.1 for v in hourly_mean]},
        "national_local_hourly": {"hourly_timestamps_utc": ts_iso, "hourly_c": [v - 0.1 for v in hourly_mean]},
        "hrrr_direct_hourly": {"hourly_timestamps_utc": ts_iso, "hourly_c": [v + 0.2 for v in hourly_mean]},
        "nbm_direct_hourly": {"hourly_timestamps_utc": ts_iso, "hourly_c": [v + 0.05 for v in hourly_mean]},
        "ecmwf_aifs_direct_hourly": {
            "hourly_timestamps_utc": ts_iso[::6],
            "hourly_c": [v + 0.15 for v in hourly_mean[::6]],
        },
        "nws_wfo_minmax": {
            "max_c_by_date": {d_s: round(base_temp_c + 2.6, 3) for d_s in day_strs},
            "min_c_by_date": {d_s: round(base_temp_c - 0.2, 3) for d_s in day_strs},
        },
        # 16 shadow-only Block C keys (must be preserved on LIVE Parquet, stripped ONLY in _hist_ensembles_cache)
        "ecmwf_aifs_direct_cycle": {"cycle_init_utc": fetched_at_utc.isoformat()},
        "hrrr_subh_s3_cycle": {"cycle_init_utc": fetched_at_utc.isoformat()},
        "hrrr_subh_direct_15m": {"timestamps_utc": ts_iso, "temps_c": hourly_mean},
        "ecmwf_ifs_direct_mx2t3": {"hourly_timestamps_utc": ts_iso[::3], "hourly_c": hourly_mean[::3]},
        "ecmwf_ifs_direct_mn2t3": {"hourly_timestamps_utc": ts_iso[::3], "hourly_c": hourly_mean[::3]},
        "hrrr_s3_cycle": {"cycle_init_utc": fetched_at_utc.isoformat()},
        "nbm_s3_cycle": {"cycle_init_utc": fetched_at_utc.isoformat()},
        "ecmwf_ifs_extremes_cycle": {"cycle_init_utc": fetched_at_utc.isoformat()},
        "dwd_icon_d2_cycle": {"cycle_init_utc": fetched_at_utc.isoformat()},
        "rrfs_direct_tmax_hourly": {"hourly_timestamps_utc": ts_iso, "hourly_c": hourly_mean},
        "rrfs_direct_tmin_hourly": {"hourly_timestamps_utc": ts_iso, "hourly_c": hourly_mean},
        "nbm_v51_minmax": {"max_c_by_date": {d_s: round(base_temp_c + 2.5, 3) for d_s in day_strs}},
        "rrfs_s3_cycle": {"cycle_init_utc": fetched_at_utc.isoformat()},
        "metno_locationforecast_hourly": {"hourly_timestamps_utc": ts_iso, "hourly_c": hourly_mean},
        "meteoswiss_icon_ch1_hourly": {"hourly_timestamps_utc": ts_iso, "hourly_c": hourly_mean},
        "intraday_lead_0p1c": {"temp_c": round(base_temp_c + 1.0, 2), "observed_at_utc": ingested_at_utc.isoformat()},
    }
    metadata: dict[str, Any] = {
        "cloud_cover": [35.0] * hours,
        "cloud_cover_timestamps_utc": ts_iso,
        "relative_humidity_2m": [62.0] * hours,
        "wind_speed_10m": [8.5] * hours,
        "wind_direction_10m": [210.0] * hours,
        "model_hourly_means_c": {
            "ecmwf_ifs025": [v + 0.1 for v in hourly_mean],
            "gfs_seamless": [v - 0.1 for v in hourly_mean],
            "icon_seamless": list(hourly_mean),
        },
        "mos_anchors_by_date": {
            d_s: {
                "mosmix_high_c": round(base_temp_c + 2.4, 3),
                "mosmix_low_c": round(base_temp_c + 0.1, 3),
                "taf_high_c": round(base_temp_c + 2.3, 3),
                "taf_low_c": round(base_temp_c + 0.2, 3),
                "nbm_high_c": round(base_temp_c + 2.5, 3),
                "nbm_low_c": round(base_temp_c + 0.0, 3),
            }
            for d_s in day_strs
        },
        "shadow_models": {
            "fetched_at_utc": fetched_at_utc.isoformat(),
            "cloud_cover": [40.0] * hours,
            "highres_timestamps_utc": ts_iso,
            "ensemble_timestamps_utc": ts_iso,
            "highres": {
                "ecmwf_aifs025_single": {"hourly_c": [v + 0.2 for v in hourly_mean]},
                "dwd_aicon_global_native": {"hourly_c": [v + 0.3 for v in hourly_mean]},
                "gfs_hrrr": {"hourly_c": [v + 0.15 for v in hourly_mean]},
                "icon_d2": {"hourly_c": [v - 0.05 for v in hourly_mean]},
                "jma_msm": {"hourly_c": [v + 0.05 for v in hourly_mean]},
            },
            "ensembles": {
                "ecmwf_aifs025": {
                    "member_count": 51,
                    "hourly_mean_c": [v + 0.18 for v in hourly_mean],
                    "hourly_std_c": [0.75] * hours,
                    "daily_max_std_c": {d_s: 0.85 for d_s in day_strs},
                    "daily_min_std_c": {d_s: 0.75 for d_s in day_strs},
                },
            },
        },
        "direct_nwp": direct_nwp,
        "weathernext3_gee": {
            "source": "google_weathernext3_gee",
            "collection_id": WN3_GEE_COLLECTION_0P05DEG,
            "init_time_utc": fetched_at_utc.isoformat(),
            "ingestion_time_utc": ingested_at_utc.isoformat(),
            "fetched_at_utc": ingested_at_utc.isoformat(),
            "hourly_temp_c": wn3_hourly,
            "daily_extremes_c": wn3_daily,
        },
    }
    return EnsembleSnapshot(
        event_id=event_id,
        station_icao=station.icao,
        fetched_at_utc=fetched_at_utc,
        ingested_at_utc=ingested_at_utc,
        models=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        member_count=len(members),
        hourly_timestamps_utc=ts,
        member_temps_c=members,
        metadata=metadata,
    )


def _make_day_metars(station: Station, local_day: date, peak_c: float, trough_c: float) -> list[MetarObservation]:
    tz = ZoneInfo(station.timezone)
    out: list[MetarObservation] = []
    for h in range(0, 24, 2):
        loc_dt = datetime(local_day.year, local_day.month, local_day.day, h, 0, tzinfo=tz)
        obs_utc = loc_dt.astimezone(timezone.utc)
        temp_c = peak_c if 12 <= h <= 16 else (trough_c if 4 <= h <= 6 else 0.5 * (peak_c + trough_c))
        out.append(
            MetarObservation(
                station_icao=station.icao,
                raw_report=f"METAR {station.icao} {obs_utc.strftime('%d%H%M')}Z 00000KT 9999 CAVOK {int(round(temp_c)):02d}/04 Q1015",
                observed_at_utc=obs_utc,
                ingested_at_utc=obs_utc + timedelta(minutes=3),
                temp_c=temp_c,
                whole_temp_c=int(round(temp_c)),
                remark_tenths_c=round(temp_c, 1) if station.country == "US" else None,
                has_remark_tenths=(station.country == "US"),
                is_routine=True,
            )
        )
    return out


# ---------------------------------------------------------------------------
# 1. Sync test: HIST_BIAS_DIRECT_NWP_KEYS vs extractors (User Guardrail #1)
# ---------------------------------------------------------------------------


def _ast_extract_dnwp_keys(func: Any) -> set[str]:
    """Parse AST of a direct_nwp extractor to find every string key read from ``dnwp``."""
    src = inspect.getsource(func)
    tree = ast.parse(src)
    keys: set[str] = set()
    for node in ast.walk(tree):
        # Match dnwp.get("key")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "dnwp"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            keys.add(node.args[0].value)
        # Match for src_key, ... in (("hrrr_direct_hourly", ...), ...)
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Tuple):
            for elt in node.iter.elts:
                if (
                    isinstance(elt, ast.Tuple)
                    and elt.elts
                    and isinstance(elt.elts[0], ast.Constant)
                    and isinstance(elt.elts[0].value, str)
                ):
                    keys.add(elt.elts[0].value)
    return keys


def test_hist_bias_direct_nwp_keys_synced_with_extractors() -> None:
    """Ensure HIST_BIAS_DIRECT_NWP_KEYS stays strictly in sync with both direct_nwp extractors."""
    keys_clean = _ast_extract_dnwp_keys(extract_clean_direct_nwp_slots_c)
    keys_override = _ast_extract_dnwp_keys(extract_direct_nwp_extremes_c)
    discovered = keys_clean | keys_override
    assert discovered == set(HIST_BIAS_DIRECT_NWP_KEYS), (
        f"HIST_BIAS_DIRECT_NWP_KEYS drift detected! "
        f"missing_from_allowlist={discovered - set(HIST_BIAS_DIRECT_NWP_KEYS)}, "
        f"stale_in_allowlist={set(HIST_BIAS_DIRECT_NWP_KEYS) - discovered}"
    )

    klga = get_station("KLGA")
    assert klga is not None
    day = date(2026, 12, 24)
    start_u = datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc)
    full_snap = _rich_ensemble(
        klga,
        event_id="ev-sync",
        start_utc=start_u,
        fetched_at_utc=start_u,
        ingested_at_utc=start_u + timedelta(minutes=5),
    )
    assert set(full_snap.metadata["direct_nwp"].keys()) == set(ALL_22_BLOCK_C_DIRECT_NWP_KEYS)

    compact_snap = compact_historical_bias_snapshot(full_snap)
    # Input snapshot must NOT be mutated in place
    assert set(full_snap.metadata["direct_nwp"].keys()) == set(ALL_22_BLOCK_C_DIRECT_NWP_KEYS)
    assert set(compact_snap.metadata["direct_nwp"].keys()) == set(HIST_BIAS_DIRECT_NWP_KEYS)

    tz = ZoneInfo(klga.timezone)
    for pol in (Polarity.HIGHEST, Polarity.LOWEST):
        assert extract_clean_direct_nwp_slots_c(compact_snap, day, tz, pol) == extract_clean_direct_nwp_slots_c(
            full_snap, day, tz, pol
        )
        assert extract_direct_nwp_extremes_c(compact_snap, day, tz, pol) == extract_direct_nwp_extremes_c(
            full_snap, day, tz, pol
        )


# ---------------------------------------------------------------------------
# 2. Golden bit-exact (==) parity across all SPEC edge cases & >60d D0/D+1/D+2
# ---------------------------------------------------------------------------


def test_golden_parity_edge_cases_and_65d_d0_d1_d2_memoization(tmp_path: Path) -> None:
    """Old vs new path exact == parity across gap, empty members, 02:00 boundary, DST, unknown station, >60d window."""
    store = ParquetArchiveStore(tmp_path / "archive")
    klga = get_station("KLGA")
    rksi = get_station("RKSI")
    eddm = get_station("EDDM")
    assert klga is not None and rksi is not None and eddm is not None
    unknown_st = Station(
        icao="ZZZZ",
        name="Unknown Test Station",
        city="Nowhere",
        country="DE",
        lat=50.0,
        lon=10.0,
        elevation_m=100.0,
        timezone="UTC",
    )

    # Anchor on 2026-12-25T08:00Z with 63 days of history (> 60d bias_window_days!) + DST date 2026-11-01 (America/New_York)
    now_utc = datetime(2026, 12, 25, 8, 0, tzinfo=timezone.utc)
    snaps_to_write: list[EnsembleSnapshot] = []
    metars_by_icao: dict[str, list[MetarObservation]] = {"KLGA": [], "RKSI": [], "EDDM": []}

    # Build 63 past days (Oct 23 .. Dec 24) with intentional gap on day -15
    for days_ago in range(63, 0, -1):
        d = date(2026, 12, 25) - timedelta(days=days_ago)
        for st in (klga, rksi, eddm):
            metars_by_icao[st.icao].extend(_make_day_metars(st, d, peak_c=13.2 + (days_ago % 4) * 0.3, trough_c=5.4))
            if days_ago == 15:
                continue  # intentional collection gap!
            tz = ZoneInfo(st.timezone)
            # Exact local 00:00 + 2h boundary test on day -3, earlier premarket on other days
            local_mid_utc = datetime(d.year, d.month, d.day, 0, 0, tzinfo=tz).astimezone(timezone.utc)
            pre_ing = local_mid_utc + timedelta(hours=2) if days_ago == 3 else local_mid_utc - timedelta(hours=3)
            snaps_to_write.append(
                _rich_ensemble(
                    st,
                    event_id=f"ev-{st.icao}-{d.isoformat()}",
                    start_utc=local_mid_utc - timedelta(hours=6),
                    fetched_at_utc=pre_ing - timedelta(minutes=10),
                    ingested_at_utc=pre_ing,
                    hours=72,
                    base_temp_c=10.0 + (days_ago % 5) * 0.2,
                )
            )
            # On day -3 also add a snapshot at 00:00 + 2h + 1s (must NOT beat <= 02:00!)
            if days_ago == 3:
                after_ing = local_mid_utc + timedelta(hours=2, seconds=1)
                snaps_to_write.append(
                    _rich_ensemble(
                        st,
                        event_id=f"ev-{st.icao}-{d.isoformat()}-late",
                        start_utc=local_mid_utc - timedelta(hours=6),
                        fetched_at_utc=after_ing - timedelta(minutes=5),
                        ingested_at_utc=after_ing,
                        hours=72,
                        base_temp_c=22.0,  # drastically different so any selection bug fails immediately
                    )
                )
            # On day -5 add a newer premarket snapshot with empty member_temps_c=[] (must NOT steal day -5!)
            if days_ago == 5:
                empty_ing = local_mid_utc + timedelta(hours=1)
                snaps_to_write.append(
                    _rich_ensemble(
                        st,
                        event_id=f"ev-{st.icao}-{d.isoformat()}-empty",
                        start_utc=local_mid_utc - timedelta(hours=6),
                        fetched_at_utc=empty_ing - timedelta(minutes=2),
                        ingested_at_utc=empty_ing,
                        hours=72,
                        base_temp_c=30.0,
                        empty_members=True,
                    )
                )

    # Also add an unknown station snapshot (must be preserved unfiltered!)
    snaps_to_write.append(
        _rich_ensemble(
            unknown_st,
            event_id="ev-zzzz",
            start_utc=now_utc - timedelta(days=2),
            fetched_at_utc=now_utc - timedelta(days=2),
            ingested_at_utc=now_utc - timedelta(days=2),
        )
    )
    store.write_ensemble_snapshots(snaps_to_write)

    # Current intraday METARs on D0 (Dec 25) to exercise censored_max + d1_boundary_v2!
    for st in (klga, rksi, eddm):
        metars_by_icao[st.icao].extend(
            [
                MetarObservation(
                    station_icao=st.icao,
                    raw_report=f"METAR {st.icao} 250300Z 00000KT 9999 CAVOK 09/05 Q1015",
                    observed_at_utc=now_utc - timedelta(hours=2),
                    ingested_at_utc=now_utc - timedelta(hours=1, minutes=55),
                    temp_c=9.2,
                    whole_temp_c=9,
                    remark_tenths_c=9.2 if st.country == "US" else None,
                    has_remark_tenths=(st.country == "US"),
                    is_routine=True,
                )
            ]
        )

    live_ens_by_icao = {
        st.icao: _rich_ensemble(
            st,
            event_id=f"live-{st.icao}",
            start_utc=now_utc - timedelta(hours=12),
            fetched_at_utc=now_utc - timedelta(hours=1),
            ingested_at_utc=now_utc - timedelta(minutes=50),
            hours=96,
            base_temp_c=10.8,
        )
        for st in (klga, rksi, eddm)
    }

    # Test BOTH use_freshest_premarket_bias=True and False, and BOTH models (+ without WN3)
    configs = [
        ("v4.6.2b+wn3:freshest", v4_6_2b_wn3_model_manifest().config_json, True),
        ("v4.6.2b+aicon+wn3:freshest", v4_6_2b_aicon_wn3_model_manifest().config_json, True),
        ("v4.6.2b-no-wn3:earliest", {**V4_6_2B_CANONICAL_CONFIG, "use_freshest_premarket_bias": False}, False),
    ]

    for label, cfg, use_freshest in configs:
        start_u = now_utc - timedelta(days=int(cfg["bias_window_days"]))
        old_hist = store.read_latest_ensemble_snapshots(
            start_utc=start_u,
            dedupe_by="station_day",
            keep="latest" if use_freshest else "earliest",
        )
        new_hist = store.read_historical_bias_ensemble_snapshots(
            start_utc=start_u,
            use_freshest_premarket=use_freshest,
        )
        # Unknown station ZZZZ must be retained unfiltered
        assert any(s.station_icao == "ZZZZ" for s in new_hist)
        # Compact snapshots must use array('d') and strip hist-only keys
        for snap in new_hist:
            assert all(isinstance(row, array) and row.typecode == "d" for row in snap.member_temps_c)
            for stripped_k in HIST_BIAS_STRIPPED_TOP_METADATA_KEYS:
                assert stripped_k not in snap.metadata
            assert "cloud_cover" not in (snap.metadata.get("shadow_models") or {})
            assert set((snap.metadata.get("direct_nwp") or {}).keys()).issubset(HIST_BIAS_DIRECT_NWP_KEYS)

        eng_old = EnsembleProbabilityEngine.from_model_config(cfg)
        eng_new = EnsembleProbabilityEngine.from_model_config(cfg)
        rt_memo = AutonomousRuntime(FastAPI())
        rt_memo._hist_ensembles_generation = 1
        rt_memo._hist_ensembles_max_ingested_utc = max(s.ingested_at_utc for s in new_hist)

        # Evaluate D0, D+1, D+2 (>60d archive ensures D0/D+1/D+2 have DIFFERENT oldest-day boundaries!)
        test_events = [
            _make_event(st, date(2026, 12, 25) + timedelta(days=d_off), f"ev-{st.icao}-{pol.value}-d{d_off}", pol)
            for st in (klga, rksi, eddm)
            for pol in (Polarity.HIGHEST, Polarity.LOWEST)
            for d_off in (0, 1, 2)
        ]

        new_by_icao: dict[str, list[EnsembleSnapshot]] = {}
        for s in new_hist:
            new_by_icao.setdefault(s.station_icao.upper(), []).append(s)

        clock = VirtualClock(now_utc)
        for ev in test_events:
            ic = ev.station.icao
            b_old = AutonomousRuntime._build_station_bias_obs(eng_old, ev, old_hist, metars_by_icao[ic], now_utc)
            b_new = AutonomousRuntime._build_station_bias_obs(eng_new, ev, new_hist, metars_by_icao[ic], now_utc)
            b_memo_1 = rt_memo._build_station_bias_obs_memoized(eng_new, ev, new_by_icao[ic], metars_by_icao[ic], now_utc)
            b_memo_2 = rt_memo._build_station_bias_obs_memoized(eng_new, ev, new_by_icao[ic], metars_by_icao[ic], now_utc)
            assert b_new == b_old, f"Bias diff in {label} for {ev.event_id}"
            assert b_memo_1 == b_old, f"Memo bias diff (pass 1) in {label} for {ev.event_id}"
            assert b_memo_2 is b_memo_1, f"Expected memo cache hit for {ev.event_id}"

            p_old = eng_old.compute_probabilities(
                station=ev.station,
                event=ev,
                ensemble=live_ens_by_icao[ic],
                recent_bias_obs=b_old,
                intraday_metars=metars_by_icao[ic],
                clock=clock,
                model_version=label,
            )
            p_new = eng_new.compute_probabilities(
                station=ev.station,
                event=ev,
                ensemble=live_ens_by_icao[ic],
                recent_bias_obs=b_new,
                intraday_metars=metars_by_icao[ic],
                clock=clock,
                model_version=label,
            )
            assert p_new == p_old, f"Probability diff in {label} for {ev.event_id}"

    # Verify DST spring-forward (23h day: 2026-03-08 America/New_York) is covered (>=23h) and exact ==
    dst_store = ParquetArchiveStore(tmp_path / "dst_archive")
    dst_day = date(2026, 3, 8)
    dst_start = datetime(2026, 3, 7, 12, 0, tzinfo=timezone.utc)
    dst_ing = datetime(2026, 3, 8, 6, 30, tzinfo=timezone.utc)  # 01:30 EST -> 00:00 EST (05:00Z) + 2h = 07:00Z -> <= cutoff!
    dst_snap = _rich_ensemble(
        klga,
        event_id="ev-dst-spring",
        start_utc=dst_start,
        fetched_at_utc=dst_ing - timedelta(minutes=5),
        ingested_at_utc=dst_ing,
        hours=48,
        base_temp_c=11.0,
    )
    dst_store.write_ensemble_snapshots([dst_snap])
    dst_old = dst_store.read_latest_ensemble_snapshots(start_utc=dst_start - timedelta(days=1), dedupe_by="station_day", keep="latest")
    dst_new = dst_store.read_historical_bias_ensemble_snapshots(start_utc=dst_start - timedelta(days=1), use_freshest_premarket=True)
    assert len(dst_new) == 1
    dst_metars = _make_day_metars(klga, dst_day, peak_c=14.0, trough_c=6.0)
    dst_ev = _make_event(klga, date(2026, 3, 9), "ev-dst-next")
    eng_dst = EnsembleProbabilityEngine.from_model_config(v4_6_2b_wn3_model_manifest().config_json)
    assert AutonomousRuntime._build_station_bias_obs(
        eng_dst, dst_ev, dst_new, dst_metars, datetime(2026, 3, 9, 12, 0, tzinfo=timezone.utc)
    ) == AutonomousRuntime._build_station_bias_obs(
        eng_dst, dst_ev, dst_old, dst_metars, datetime(2026, 3, 9, 12, 0, tzinfo=timezone.utc)
    )


def test_golden_parity_on_copy_of_real_archive_slice(tmp_path: Path) -> None:
    """Bit-exact == parity on a copy of recent real Parquet partitions (when present on disk)."""
    real_ens_root = Path("data/archive/ensemble")
    if not real_ens_root.exists():
        pytest.skip("Local data/archive/ensemble not present")
    day_dirs = sorted(p for p in real_ens_root.glob("dt=*") if p.is_dir())
    if len(day_dirs) < 2:
        pytest.skip("Need at least 2 real ensemble partitions")

    # Copy 2 recent completed partitions into tmp_path so tests never touch live data
    selected_days = day_dirs[-3:-1] if len(day_dirs) >= 3 else day_dirs[:2]
    copy_root = tmp_path / "real_copy"
    for d in selected_days:
        dest = copy_root / "ensemble" / d.name
        dest.mkdir(parents=True, exist_ok=True)
        for fp in sorted(d.glob("*.parquet"))[:3]:
            shutil.copy2(fp, dest / fp.name)

    store = ParquetArchiveStore(copy_root)
    target_stations = {"KLGA", "EDDM", "RKSI"}
    last_day = date.fromisoformat(selected_days[-1].name.removeprefix("dt="))
    now_utc = datetime(last_day.year, last_day.month, last_day.day, 12, 0, tzinfo=timezone.utc) + timedelta(days=1)
    start_utc = now_utc - timedelta(days=60)

    old_snaps = store.read_latest_ensemble_snapshots(
        start_utc=start_utc,
        dedupe_by="station_day",
        keep="latest",
        stations_filter=target_stations,
    )
    new_snaps = store.read_historical_bias_ensemble_snapshots(
        start_utc=start_utc,
        use_freshest_premarket=True,
        stations_filter=target_stations,
    )
    if not old_snaps:
        pytest.skip("Copied slice had no snapshots for target stations")

    # WN3 cold-start seeding parity (mean extremes identical on all days; active days D0/D+1 identical including p10/p90)
    wn3_old = WeatherNextGeeShadowFeed(enabled=True)
    wn3_new = WeatherNextGeeShadowFeed(enabled=True)
    wn3_old.seed_daily_extremes_from_snapshots(old_snaps, now_utc=now_utc)
    wn3_new.seed_daily_extremes_from_snapshots(new_snaps, now_utc=now_utc)
    assert set(wn3_new._daily_extremes_by_icao.keys()) == set(wn3_old._daily_extremes_by_icao.keys())
    today_iso = now_utc.date().isoformat()
    for icao_k, old_days in wn3_old._daily_extremes_by_icao.items():
        new_days = wn3_new._daily_extremes_by_icao[icao_k]
        assert set(new_days.keys()) == set(old_days.keys())
        for d_iso, old_entry in old_days.items():
            new_entry = new_days[d_iso]
            if d_iso >= today_iso:
                assert new_entry == old_entry
            else:
                for core_k in ("collection_id", "init_time_utc", "ingestion_time_utc", "tmax_mean_c", "tmin_mean_c"):
                    assert new_entry.get(core_k) == old_entry.get(core_k)

    for m_rec in (v4_6_2b_wn3_model_manifest(), v4_6_2b_aicon_wn3_model_manifest()):
        eng_o = EnsembleProbabilityEngine.from_model_config(m_rec.config_json)
        eng_n = EnsembleProbabilityEngine.from_model_config(m_rec.config_json)
        for icao in sorted(target_stations):
            st = get_station(icao)
            assert st is not None
            ev_day = last_day + timedelta(days=1)
            ev = _make_event(st, ev_day, f"ev-real-{icao}")
            metars = _make_day_metars(st, last_day, peak_c=10.5, trough_c=3.2)
            bo = AutonomousRuntime._build_station_bias_obs(eng_o, ev, old_snaps, metars, now_utc)
            bn = AutonomousRuntime._build_station_bias_obs(eng_n, ev, new_snaps, metars, now_utc)
            assert bn == bo


# ---------------------------------------------------------------------------
# 3. Reload object reuse, fail-safe retention + alert, degraded cold-start
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reload_reuses_objects_and_retains_cache_on_error_with_alert(tmp_path: Path) -> None:
    store = ParquetArchiveStore(tmp_path / "archive")
    eddm = get_station("EDDM")
    assert eddm is not None
    t0 = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    snap1 = _rich_ensemble(
        eddm,
        event_id="ev-1",
        start_utc=t0 - timedelta(days=2),
        fetched_at_utc=t0 - timedelta(days=2),
        ingested_at_utc=t0 - timedelta(days=2),
    )
    store.write_ensemble_snapshots([snap1])

    alerts: list[dict[str, Any]] = []

    class _FakeBot:
        async def notify_runtime_alert(self, **kwargs: Any) -> bool:
            alerts.append(kwargs)
            return True

    app = FastAPI()
    app.state.telegram_bot = _FakeBot()
    rt = AutonomousRuntime(app, hist_ensembles_refresh_minutes=60, hist_reload_alert_threshold=3)
    eng = EnsembleProbabilityEngine(bias_window_days=60, use_freshest_premarket_bias=True)

    # 1. Cold load succeeds
    first = await rt._load_hist_ensembles(store, eng, t0)
    assert len(first) == 1
    assert not rt._hist_ensembles_degraded
    assert isinstance(first[0].member_temps_c[0], array)

    # 2. Add a second snapshot on a new day and reload after TTL -> snap1 MUST be reused by identity (`is`)
    snap2 = _rich_ensemble(
        eddm,
        event_id="ev-2",
        start_utc=t0 - timedelta(hours=6),
        fetched_at_utc=t0 - timedelta(hours=6),
        ingested_at_utc=t0 - timedelta(hours=6),
    )
    store.write_ensemble_snapshots([snap2])
    second = await rt._load_hist_ensembles(store, eng, t0 + timedelta(minutes=65))
    assert len(second) == 2
    assert second[0] is first[0]

    # 3. Simulate 3 consecutive reload errors with same cache_key -> retain `second`, fire alert on 3rd failure
    orig_reader = store.aread_historical_bias_ensemble_snapshots

    async def _boom(**_kwargs: Any) -> list[EnsembleSnapshot]:
        raise OSError("simulated parquet read failure")

    store.aread_historical_bias_ensemble_snapshots = _boom  # type: ignore[method-assign]
    for step in range(1, 4):
        res = await rt._load_hist_ensembles(store, eng, t0 + timedelta(minutes=130 + step))
        assert res is second  # previous valid cache preserved!
        assert not rt._hist_ensembles_degraded
        assert rt._hist_ensembles_loaded_at is None  # retries next cycle
    assert len(alerts) == 1
    assert alerts[0]["alert_code"] == "HIST_CACHE_RELOAD_FAILED"

    # 4. Recovery resets failure counter
    store.aread_historical_bias_ensemble_snapshots = orig_reader  # type: ignore[method-assign]
    recovered = await rt._load_hist_ensembles(store, eng, t0 + timedelta(minutes=140))
    assert rt._hist_ensembles_consecutive_failures == 0
    assert len(recovered) == 2


@pytest.mark.asyncio
async def test_cold_start_cache_failure_keeps_archiving_and_skips_trading(tmp_path: Path) -> None:
    """When cold start has no usable hist cache, archiving continues while prob/strategy/reactive ticks safely skip."""
    t0 = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    db = Database(":memory:")
    await db.initialize()
    try:
        eddm = get_station("EDDM")
        assert eddm is not None
        ev = _make_event(eddm, date(2026, 12, 26), "ev-cold-fail")
        await db.upsert_weather_event(ev)

        archive = ParquetArchiveStore(tmp_path / "archive")

        async def _fail_hist(**_kwargs: Any) -> list[EnsembleSnapshot]:
            raise RuntimeError("disk offline")

        archive.aread_historical_bias_ensemble_snapshots = _fail_hist  # type: ignore[method-assign]

        class _FakeRadar:
            latest_speci_alerts: dict[str, Any] = {}

            async def sync_once(self) -> Any:
                return await self.get_state()

            async def get_state(self) -> Any:
                class _E:
                    event = ev

                class _S:
                    stations = [_E()]

                return _S()

            async def broadcast_live_tick(self, _m: float) -> None:
                return None

            async def broadcast_state(self, _s: Any) -> None:
                return None

        class _FakeClob:
            last_ws_message_at_utc = None
            last_error = None

            def register_events(self, _evs: Any) -> None:
                return None

            def register_event(self, _ev: Any) -> None:
                return None

            def stale_token_ids(self, _t: Any, **_kw: Any) -> list[str]:
                return []

            def max_staleness_seconds(self, _t: Any, **_kw: Any) -> float | None:
                return 0.0

            def get_snapshot(self, _t: str, **_kw: Any) -> OrderBookSnapshot | None:
                return None

            def request_reconnect(self) -> None:
                return None

        class _FakeFetcher:
            async def fetch_ensemble(self, *, station: Station, event_id: str, local_date: Any = None) -> EnsembleSnapshot:
                return _rich_ensemble(
                    station,
                    event_id=event_id,
                    start_utc=t0 - timedelta(hours=6),
                    fetched_at_utc=t0,
                    ingested_at_utc=t0,
                    hours=72,
                )

        app = FastAPI()
        app.state.db = db
        app.state.clock = clock
        app.state.parquet_archive = archive
        app.state.radar_service = _FakeRadar()
        app.state.clob_stream = _FakeClob()
        app.state.ensemble_fetcher = _FakeFetcher()

        rt = AutonomousRuntime(app, orderbook_archive_interval_seconds=0)
        strat = await rt._get_strategy_engine()
        strategy_calls = 0

        async def _spy_strat(*_a: Any, **_kw: Any) -> list[Any]:
            nonlocal strategy_calls
            strategy_calls += 1
            return []

        strat.run_cycle = _spy_strat  # type: ignore[method-assign]

        summary = await rt.run_cycle()
        assert rt._hist_ensembles_degraded is True
        assert summary["probabilities_computed"] == 0
        assert strategy_calls == 0

        # Live ensemble MUST still have been fetched & archived to Parquet despite hist cache failure!
        archived = archive.read_ensemble_snapshots()
        assert len(archived) == 1
        assert archived[0].station_icao == "EDDM"

        # Reactive CLOB WS tick MUST also skip safely while degraded
        react_res = await rt.react_to_event(ev.event_id)
        assert react_res["evaluated"] == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Event loop responsiveness (< 0.5s max jitter under 100ms pinger)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_event_loop_not_blocked_during_full_cycle(tmp_path: Path) -> None:
    """A 100ms pinger coroutine must never stall > 0.5s during a full cycle (keeps 10s CLOB WS PING alive)."""
    t0 = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    db = Database(":memory:")
    await db.initialize()
    try:
        eddm = get_station("EDDM")
        klga = get_station("KLGA")
        assert eddm is not None and klga is not None
        evs = [
            _make_event(st, date(2026, 12, 25) + timedelta(days=d_off), f"ev-loop-{st.icao}-{d_off}")
            for st in (eddm, klga)
            for d_off in (0, 1, 2)
        ]
        for ev in evs:
            await db.upsert_weather_event(ev)

        archive = ParquetArchiveStore(tmp_path / "archive")
        hist_snaps = [
            _rich_ensemble(
                st,
                event_id=f"hist-{st.icao}-{d}",
                start_utc=t0 - timedelta(days=d + 1),
                fetched_at_utc=t0 - timedelta(days=d + 1),
                ingested_at_utc=t0 - timedelta(days=d + 1),
            )
            for st in (eddm, klga)
            for d in range(1, 20)
        ]
        archive.write_ensemble_snapshots(hist_snaps)
        for st in (eddm, klga):
            for d in range(1, 20):
                for m in _make_day_metars(st, date(2026, 12, 25) - timedelta(days=d), peak_c=12.5, trough_c=5.5):
                    await db.insert_metar_observation(m)

        class _FakeRadar:
            latest_speci_alerts: dict[str, Any] = {}

            async def sync_once(self) -> Any:
                return await self.get_state()

            async def get_state(self) -> Any:
                class _E:
                    def __init__(self, e: WeatherEvent) -> None:
                        self.event = e

                class _S:
                    stations = [_E(e) for e in evs]

                return _S()

            async def broadcast_live_tick(self, _m: float) -> None:
                return None

            async def broadcast_state(self, _s: Any) -> None:
                return None

        class _FakeClob:
            last_ws_message_at_utc = None
            last_error = None

            def register_events(self, _evs: Any) -> None:
                return None

            def stale_token_ids(self, _t: Any, **_kw: Any) -> list[str]:
                return []

            def max_staleness_seconds(self, _t: Any, **_kw: Any) -> float | None:
                return 0.0

            def get_snapshot(self, _t: str, **_kw: Any) -> OrderBookSnapshot | None:
                return None

            def request_reconnect(self) -> None:
                return None

        class _FakeFetcher:
            async def fetch_ensemble(self, *, station: Station, event_id: str, local_date: Any = None) -> EnsembleSnapshot:
                return _rich_ensemble(
                    station,
                    event_id=event_id,
                    start_utc=t0 - timedelta(hours=12),
                    fetched_at_utc=t0,
                    ingested_at_utc=t0,
                    hours=96,
                )

        app = FastAPI()
        app.state.db = db
        app.state.clock = clock
        app.state.parquet_archive = archive
        app.state.radar_service = _FakeRadar()
        app.state.clob_stream = _FakeClob()
        app.state.ensemble_fetcher = _FakeFetcher()

        rt = AutonomousRuntime(app, orderbook_archive_interval_seconds=0)

        # Inject deliberate synchronous CPU load inside BOTH bias builder (~0.65s) & prob computation (6 * 0.15s)
        # to prove they execute in worker threads rather than blocking the asyncio event loop.
        active_mv_rec = await db.get_active_model_version()
        orig_bias = rt._build_cycle_bias_pools_sync
        prob_eng = rt._get_probability_engine(active_mv_rec)
        orig_prob = prob_eng.compute_probabilities
        slow_prob_calls = 0

        def _slow_bias(*args: Any, **kwargs: Any) -> Any:
            time.sleep(0.65)
            return orig_bias(*args, **kwargs)

        def _slow_prob(*args: Any, **kwargs: Any) -> Any:
            nonlocal slow_prob_calls
            slow_prob_calls += 1
            time.sleep(0.15)
            return orig_prob(*args, **kwargs)

        rt._build_cycle_bias_pools_sync = _slow_bias  # type: ignore[method-assign]
        prob_eng.compute_probabilities = _slow_prob  # type: ignore[method-assign]

        max_delay = 0.0
        ping_ticks = 0
        stop_ping = asyncio.Event()

        async def _pinger() -> None:
            nonlocal max_delay, ping_ticks
            last = time.perf_counter()
            while not stop_ping.is_set():
                await asyncio.sleep(0.1)
                now_p = time.perf_counter()
                delay = (now_p - last) - 0.1
                if delay > max_delay:
                    max_delay = delay
                ping_ticks += 1
                last = now_p

        ping_task = asyncio.create_task(_pinger())
        try:
            res = await rt.run_cycle()
            assert res["probabilities_computed"] == len(evs)
        finally:
            stop_ping.set()
            await ping_task

        assert slow_prob_calls == len(evs)
        assert ping_ticks >= 12
        assert max_delay < 0.5, f"Event loop blocked for {max_delay:.3f}s (must stay < 0.5s)"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. Live Parquet preservation (WN3 p10/p90 + 22/22 Block C + shadow AICON)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_parquet_preserves_100_percent_feeds_isolated_from_hist_compaction(tmp_path: Path) -> None:
    """Compact/stripped snapshots live ONLY in _hist_ensembles_cache; live Parquet keeps 100% of fields."""
    t0 = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    db = Database(":memory:")
    await db.initialize()
    try:
        klga = get_station("KLGA")
        assert klga is not None
        ev = _make_event(klga, date(2026, 12, 26), "ev-parquet-keep")
        await db.upsert_weather_event(ev)

        archive = ParquetArchiveStore(tmp_path / "archive")
        # Seed a past-day snapshot so _load_hist_ensembles compacts it
        past_snap = _rich_ensemble(
            klga,
            event_id="ev-past",
            start_utc=t0 - timedelta(days=2),
            fetched_at_utc=t0 - timedelta(days=2),
            ingested_at_utc=t0 - timedelta(days=2),
        )
        archive.write_ensemble_snapshots([past_snap])

        live_snap = _rich_ensemble(
            klga,
            event_id=ev.event_id,
            start_utc=t0 - timedelta(hours=6),
            fetched_at_utc=t0,
            ingested_at_utc=t0,
            hours=72,
        )

        class _FakeRadar:
            latest_speci_alerts: dict[str, Any] = {}

            async def sync_once(self) -> Any:
                return await self.get_state()

            async def get_state(self) -> Any:
                class _E:
                    event = ev

                class _S:
                    stations = [_E()]

                return _S()

            async def broadcast_live_tick(self, _m: float) -> None:
                return None

            async def broadcast_state(self, _s: Any) -> None:
                return None

        class _FakeClob:
            last_ws_message_at_utc = None
            last_error = None

            def register_events(self, _evs: Any) -> None:
                return None

            def stale_token_ids(self, _t: Any, **_kw: Any) -> list[str]:
                return []

            def max_staleness_seconds(self, _t: Any, **_kw: Any) -> float | None:
                return 0.0

            def get_snapshot(self, _t: str, **_kw: Any) -> OrderBookSnapshot | None:
                return None

            def request_reconnect(self) -> None:
                return None

        class _FakeFetcher:
            async def fetch_ensemble(self, *, station: Station, event_id: str, local_date: Any = None) -> EnsembleSnapshot:
                return live_snap

        app = FastAPI()
        app.state.db = db
        app.state.clock = clock
        app.state.parquet_archive = archive
        app.state.radar_service = _FakeRadar()
        app.state.clob_stream = _FakeClob()
        app.state.ensemble_fetcher = _FakeFetcher()

        rt = AutonomousRuntime(app, orderbook_archive_interval_seconds=0)
        rt._ensemble_warmed_from_archive = True
        await rt.run_cycle()

        # 1. _hist_ensembles_cache MUST be compact (array('d') + stripped)
        assert len(rt._hist_ensembles_cache) == 1
        hist_item = rt._hist_ensembles_cache[0]
        assert isinstance(hist_item.member_temps_c[0], array)
        assert "relative_humidity_2m" not in hist_item.metadata
        assert set(hist_item.metadata["direct_nwp"].keys()) == set(HIST_BIAS_DIRECT_NWP_KEYS)

        # 2. _ensemble_cache MUST remain full uncompacted list[list[float]] + all 22 keys
        cached_live = rt.get_cached_ensembles()["KLGA"]
        assert isinstance(cached_live.member_temps_c[0], list)
        assert set(cached_live.metadata["direct_nwp"].keys()) == set(ALL_22_BLOCK_C_DIRECT_NWP_KEYS)
        assert "relative_humidity_2m" in cached_live.metadata
        assert "cloud_cover" in cached_live.metadata

        # 3. Parquet file written for dt=2026-12-25 MUST preserve 100% of WN3 p10/p90 + 22/22 Block C + AICON
        written = archive.read_ensemble_snapshots(start_utc=t0 - timedelta(minutes=5))
        assert len(written) == 1
        md = written[0].metadata
        assert set(md["direct_nwp"].keys()) == set(ALL_22_BLOCK_C_DIRECT_NWP_KEYS)
        assert "dwd_aicon_global_native" in md["shadow_models"]["highres"]
        assert "cloud_cover" in md["shadow_models"]
        assert "relative_humidity_2m" in md and "wind_speed_10m" in md and "wind_direction_10m" in md
        wn3_daily = md["weathernext3_gee"]["daily_extremes_c"]
        first_day_entry = next(iter(wn3_daily.values()))
        for qk in ("tmax_mean_c", "tmax_p10_c", "tmax_p90_c", "tmin_mean_c", "tmin_p10_c", "tmin_p90_c"):
            assert qk in first_day_entry
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Fast /api/health, O(1) prob snapshot lookup, METAR poll WN3 seed order
# ---------------------------------------------------------------------------


def test_fast_health_does_not_deserialize_all_weather_events() -> None:
    app = create_app(db_path=":memory:", enable_background_poll=False)
    with TestClient(app) as client:
        orig_list = app.state.db.list_weather_events

        async def _forbid_list(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("/api/health must use COUNT(*) instead of list_weather_events()")

        app.state.db.list_weather_events = _forbid_list  # type: ignore[method-assign]
        try:
            resp = client.get("/api/health")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "ok"
            assert "active_event_count" in body
            assert "quarantined_count" in body
            assert "active_model_version" in body
            assert "active_strategy_version" in body
        finally:
            app.state.db.list_weather_events = orig_list  # type: ignore[method-assign]


@pytest.mark.asyncio
async def test_get_latest_prob_snapshot_fetches_single_event_only() -> None:
    db = Database(":memory:")
    await db.initialize()
    try:
        eddm = get_station("EDDM")
        assert eddm is not None
        ev = _make_event(eddm, date(2026, 12, 26), "ev-single-lookup")
        await db.upsert_weather_event(ev)
        mv = (await db.get_active_model_version()).model_version
        eng = EnsembleProbabilityEngine()
        t0 = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
        ens = _rich_ensemble(eddm, event_id=ev.event_id, start_utc=t0, fetched_at_utc=t0, ingested_at_utc=t0)
        snap = eng.compute_probabilities(eddm, ev, ens, clock=VirtualClock(t0), model_version=mv)
        await save_event_probability_snapshot(db, snap)

        async def _forbid_full_scan(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("get_latest_event_probability_snapshot must NOT full-scan list_weather_events()")

        db.list_weather_events = _forbid_full_scan  # type: ignore[method-assign]
        loaded = await get_latest_event_probability_snapshot(db, ev.event_id, mv)
        assert loaded is not None
        assert [b.label for b in loaded.buckets] == [b.label for b in ev.buckets]
        assert [b.fair_probability for b in loaded.buckets] == [b.fair_probability for b in snap.buckets]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_metar_poll_seeds_wn3_after_loading_hist_ensembles(tmp_path: Path) -> None:
    """Regression test: _run_metar_poll_once_locked must load hist_ensembles BEFORE seeding wn3_gee_feed."""
    t0 = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    db = Database(":memory:")
    await db.initialize()
    try:
        eddm = get_station("EDDM")
        assert eddm is not None
        ev = _make_event(eddm, date(2026, 12, 26), "ev-metar-wn3")
        await db.upsert_weather_event(ev)
        for m in _make_day_metars(eddm, date(2026, 12, 24), peak_c=12.0, trough_c=4.0):
            await db.insert_metar_observation(m)

        archive = ParquetArchiveStore(tmp_path / "archive")
        past_snap = _rich_ensemble(
            eddm,
            event_id="ev-past-wn3",
            start_utc=t0 - timedelta(days=1),
            fetched_at_utc=t0 - timedelta(days=1),
            ingested_at_utc=t0 - timedelta(days=1),
        )
        archive.write_ensemble_snapshots([past_snap])

        class _FakeRadar:
            latest_speci_alerts: dict[str, Any] = {}

            async def poll_metar_only(self) -> tuple[set[str], set[str]]:
                return {"EDDM"}, set()

            async def get_state(self) -> Any:
                return None

            async def broadcast_state(self, _s: Any) -> None:
                return None

        class _FakeClob:
            def get_snapshot(self, _t: str, **_kw: Any) -> OrderBookSnapshot | None:
                return None

        app = FastAPI()
        app.state.db = db
        app.state.clock = clock
        app.state.parquet_archive = archive
        app.state.radar_service = _FakeRadar()
        app.state.clob_stream = _FakeClob()
        wn3_feed = WeatherNextGeeShadowFeed(clock=clock, enabled=True)
        app.state.weathernext_gee_feed = wn3_feed

        rt = AutonomousRuntime(app, orderbook_archive_interval_seconds=0)
        rt._ensemble_warmed_from_archive = True
        rt._ensemble_cache["EDDM"] = _rich_ensemble(
            eddm,
            event_id=ev.event_id,
            start_utc=t0 - timedelta(hours=6),
            fetched_at_utc=t0,
            ingested_at_utc=t0,
            hours=72,
        )

        res = await rt.run_metar_poll_once()
        assert res["changed_stations"] == 1
        assert wn3_feed.warmed_from_archive is True
        assert "EDDM" in wn3_feed._daily_extremes_by_icao
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7. CLOB WS active-only sync + chunked subscribe + max_size & /api/terminal/snapshot filter
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clob_ws_sync_active_events_prunes_expired_and_chunks_subscribe() -> None:
    """sync_active_events must drop expired tokens/books, chunk subscriptions at 200, and raise max_size."""
    import functools
    import json
    import websockets
    from weather_quant.clob.orderbook_ws import (
        ClobOrderBookStream,
        DEFAULT_WS_MAX_MESSAGE_BYTES,
        SUBSCRIBE_CHUNK_SIZE,
    )

    eddm = get_station("EDDM")
    assert eddm is not None
    old_ev = _make_event(eddm, date(2026, 11, 30), "ev-old")
    live_ev = _make_event(eddm, date(2026, 12, 26), "ev-live")

    stream = ClobOrderBookStream()
    assert DEFAULT_WS_MAX_MESSAGE_BYTES >= 16 * 1024 * 1024
    assert isinstance(stream._ws_factory, functools.partial)
    assert stream._ws_factory.func is websockets.connect
    assert stream._ws_factory.keywords.get("max_size") == DEFAULT_WS_MAX_MESSAGE_BYTES
    assert stream.subscribe_chunk_size == SUBSCRIBE_CHUNK_SIZE == 200

    stream.register_events([old_ev, live_ev])
    assert len(stream.active_token_ids()) == len(old_ev.buckets) + len(live_ev.buckets)

    # Prune to live_ev only
    stream.sync_active_events([live_ev])
    assert set(stream.active_token_ids()) == {b.token_id for b in live_ev.buckets}
    assert old_ev.event_id not in {e.event_id for e in stream.registered_events()}

    # Build 700 tokens (>200) and verify chunked subscribe frames (200 + 200 + 200 + 100)
    many_events = [
        _make_event(eddm, date(2026, 12, 26), f"ev-big-{i}")
        for i in range(100)  # 100 * 7 = 700 tokens
    ]
    stream.sync_active_events(many_events)

    sent_frames: list[dict[str, Any]] = []

    class _DummyWs:
        async def send(self, msg: str) -> None:
            sent_frames.append(json.loads(msg))

        async def recv(self) -> str:
            return ""

        async def close(self) -> None:
            pass

    await stream._send_subscribe(_DummyWs())
    assert len(sent_frames) == 4
    assert sent_frames[0]["type"] == "market"
    assert [len(f["assets_ids"]) for f in sent_frames] == [200, 200, 200, 100]
    assert all(f["operation"] == "subscribe" for f in sent_frames[1:])


@pytest.mark.asyncio
async def test_terminal_snapshot_filters_old_settled_and_never_registers_expired_on_ws(tmp_path: Path) -> None:
    """/api/terminal/snapshot must keep live + recent settled (<=36h) only and register ONLY live events on CLOB WS."""
    t0 = datetime(2026, 12, 25, 16, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    db_path = str(tmp_path / "term_filter.db")
    db = Database(db_path)
    await db.initialize()
    try:
        eddm = get_station("EDDM")
        assert eddm is not None
        ev_ancient = _make_event(eddm, date(2026, 12, 5), "ev-ancient")
        ev_recent_settled = _make_event(eddm, date(2026, 12, 24), "ev-recent-settled")
        ev_live = _make_event(eddm, date(2026, 12, 26), "ev-live-active")
        for ev in (ev_ancient, ev_recent_settled, ev_live):
            await db.upsert_weather_event(ev)
    finally:
        await db.close()

    app = create_app(db_path=db_path, clock=clock, enable_background_poll=False, archive_dir=str(tmp_path / "arch"))
    with TestClient(app) as client:
        resp = client.get("/api/terminal/snapshot?include_demo=false")
        assert resp.status_code == 200
        body = resp.json()
        xray_ids = set(body["xrays"].keys())
        assert "ev-live-active" in xray_ids
        assert "ev-recent-settled" in xray_ids
        assert "ev-ancient" not in xray_ids

        # CLOB WS must ONLY have live event tokens registered (never settled/ancient!)
        registered_tokens = set(app.state.clob_stream.active_token_ids())
        assert {b.token_id for b in ev_live.buckets}.issubset(registered_tokens)
        assert not ({b.token_id for b in ev_ancient.buckets} & registered_tokens)
        assert not ({b.token_id for b in ev_recent_settled.buckets} & registered_tokens)


def test_terminal_views_expose_no_edge_wn3_summary_and_market_mean_without_mutating_ensemble() -> None:
    """_build_terminal_views populates no_net_edge, NO depths, wn3_mean/p10/p90, and market_mean read-only."""
    from copy import deepcopy
    from weather_quant.api.routes_replay import _build_terminal_views
    from weather_quant.domain.models import (
        BucketFairProbability,
        EventProbabilitySnapshot,
        ModelVersionRecord,
        OrderBookSnapshot,
        OrderLevel,
        StrategyVersionRecord,
    )

    eddm = get_station("EDDM")
    assert eddm is not None
    ev = _make_event(eddm, date(2026, 12, 26), "ev-wn3-ui")
    now = datetime(2026, 12, 25, 18, 0, tzinfo=timezone.utc)

    tz_eddm = ZoneInfo(eddm.timezone)
    day_start = datetime(2026, 12, 26, 0, 0, tzinfo=tz_eddm).astimezone(timezone.utc)
    hourly_ts = [day_start + timedelta(hours=h) for h in range(24)]
    ens = EnsembleSnapshot(
        event_id=ev.event_id,
        station_icao="EDDM",
        fetched_at_utc=now,
        ingested_at_utc=now,
        models=["ecmwf_ifs025"],
        member_count=5,
        hourly_timestamps_utc=hourly_ts,
        member_temps_c=[[8.0 + 0.2 * h + 0.3 * m for h in range(24)] for m in range(5)],
        metadata={
            "weathernext3_gee": {
                "collection_id": "projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p05deg",
                "init_time_utc": "2026-12-25T11:00:00+00:00",
                "daily_extremes_c": {
                    "2026-12-26": {
                        "tmax_mean_c": 10.4,
                        "tmax_p10_c": 8.9,
                        "tmax_p90_c": 12.1,
                        "tmin_mean_c": 2.2,
                        "tmin_p10_c": 0.5,
                        "tmin_p90_c": 3.8,
                    }
                },
            }
        },
    )
    meta_before = deepcopy(ens.metadata)

    # 7 buckets from _make_event: center around index 3 (label "10°C", bounds 10..10)
    fairs = [0.02, 0.08, 0.20, 0.40, 0.125, 0.10, 0.075]
    bids = [0.01, 0.06, 0.18, 0.46, 0.17, 0.05, 0.02]
    asks = [0.04, 0.10, 0.22, 0.50, 0.22, 0.09, 0.05]

    prob_snap = EventProbabilitySnapshot(
        event_id=ev.event_id,
        station_icao=eddm.icao,
        model_version="emos-phys-ai-v4.6.2b+wn3",
        computed_at_utc=now,
        buckets=[
            BucketFairProbability(
                event_id=ev.event_id,
                model_version="emos-phys-ai-v4.6.2b+wn3",
                bucket_id=b.bucket_id,
                label=b.label,
                outcome_index=b.outcome_index,
                fair_probability=fairs[i],
                raw_ensemble_probability=fairs[i],
                bias_adjusted_probability=fairs[i],
                intraday_adjusted_probability=fairs[i],
                is_impossible=False,
            )
            for i, b in enumerate(ev.buckets)
        ],
    )
    books = {
        b.bucket_id: OrderBookSnapshot(
            event_id=ev.event_id,
            bucket_id=b.bucket_id,
            token_id=b.token_id,
            bids=[OrderLevel(price=bids[i], size=200.0)],
            asks=[OrderLevel(price=asks[i], size=200.0)],
            best_bid=bids[i],
            best_ask=asks[i],
            midpoint=round((bids[i] + asks[i]) / 2.0, 4),
            spread=round(asks[i] - bids[i], 4),
            tick_size=0.01,
            ingested_at_utc=now,
            is_stale=False,
        )
        for i, b in enumerate(ev.buckets)
    }

    mv_rec = ModelVersionRecord(
        model_version="emos-phys-ai-v4.6.2b+wn3",
        model_type="ensemble_3layer",
        description="test",
        feature_schema_hash="h",
        config_json={},
        is_active=True,
        created_at_utc=now,
    )
    sv_rec = StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.5.4",
        description="test",
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30.0,
        cutoff_minutes_before_settlement=30,
        config_json={},
        is_active=True,
        created_at_utc=now,
    )

    _, xrays = _build_terminal_views(
        now=now,
        events=[ev],
        model_versions=[mv_rec],
        strategy_versions=[sv_rec],
        selected_mv=mv_rec.model_version,
        selected_sv=sv_rec.strategy_version,
        probs_by_event={ev.event_id: prob_snap},
        books_by_event={ev.event_id: books},
        ensembles_by_event={ev.event_id: ens},
        metars_by_station={eddm.icao: []},
        orders=[],
        fills=[],
        positions=[],
        audit_items=[],
    )

    # Zero mutation of live ensemble metadata
    assert ens.metadata == meta_before

    xray = xrays[ev.event_id]
    # Bucket index 4: fair_YES=0.125 -> fair_NO=0.875; YES 17c/22c -> NO 78c/83c -> maker ref 79c -> NO edge = +8.5c
    b4 = xray.buckets[4]
    assert b4.no_net_edge == pytest.approx(0.085, abs=1e-4)
    assert b4.no_bid_depth_usd == pytest.approx(200.0 * 0.78, abs=1e-2)
    assert b4.no_ask_depth_usd == pytest.approx(200.0 * 0.83, abs=1e-2)

    # Fan carries WN3 daily extreme summary & valid market implied mean
    assert xray.ensemble_fan.wn3_mean == pytest.approx(10.4, abs=1e-2)
    assert xray.ensemble_fan.wn3_p10 == pytest.approx(8.9, abs=1e-2)
    assert xray.ensemble_fan.wn3_p90 == pytest.approx(12.1, abs=1e-2)
    assert xray.ensemble_fan.market_mean is not None
    assert 9.0 <= xray.ensemble_fan.market_mean <= 11.5


# ---------------------------------------------------------------------------
# 8. Cycle Stage Stall Watchdog (non-invasive warning + Telegram alert)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stall_watchdog_warns_and_alerts_without_aborting_slow_feed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """When a feed stage stalls past threshold, watchdog must log WARNING + Telegram alert without cutting off the feed."""
    import logging

    t0 = datetime(2026, 12, 26, 19, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    db = Database(str(tmp_path / "watchdog.db"))
    await db.initialize()
    try:
        katl = get_station("KATL")
        assert katl is not None
        ev = _make_event(katl, date(2026, 12, 27), "ev-katl-stall")
        await db.upsert_weather_event(ev)

        archive = ParquetArchiveStore(str(tmp_path / "arch"))
        alerts: list[dict[str, Any]] = []

        class _FakeBot:
            async def notify_runtime_alert(self, **kwargs: Any) -> bool:
                alerts.append(kwargs)
                return True

        app = FastAPI()
        app.state.db = db
        app.state.clock = clock
        app.state.archive_store = archive
        app.state.telegram_bot = _FakeBot()

        rt = AutonomousRuntime(
            app,
            stall_watchdog_threshold_seconds=0.05,
            stall_watchdog_poll_seconds=0.02,
            stall_watchdog_repeat_seconds=60.0,
        )

        release_mos = asyncio.Event()
        entered_mos = asyncio.Event()

        class _FakeFetcher:
            async def fetch_ensemble(self, *, station: Any, event_id: str, local_date: Any = None) -> EnsembleSnapshot:
                return _rich_ensemble(
                    station,
                    event_id=event_id,
                    start_utc=t0 - timedelta(hours=12),
                    fetched_at_utc=t0,
                    ingested_at_utc=t0,
                )

        class _SlowMosHub:
            async def enrich_ensemble_for_dates(
                self, snap: EnsembleSnapshot, station: Any, target_dates: Any, *, primary_date: Any
            ) -> EnsembleSnapshot:
                entered_mos.set()
                await release_mos.wait()
                meta = dict(snap.metadata or {})
                meta["slow_mos_marker"] = "completed"
                return snap.model_copy(update={"metadata": meta})

        with caplog.at_level(logging.WARNING):
            fetch_task = asyncio.create_task(
                rt._ensure_event_ensemble(
                    ev,
                    _FakeFetcher(),  # type: ignore[arg-type]
                    archive,
                    t0,
                    mos_hub=_SlowMosHub(),  # type: ignore[arg-type]
                    allow_network_fetch=True,
                    allow_enrichment=True,
                )
            )
            await asyncio.wait_for(entered_mos.wait(), timeout=2.0)

            # Before threshold: not stalled yet
            res_early = await rt.check_cycle_stall_once()
            assert res_early["stage"] == "mos_hub:KATL"

            # Wait past 50ms threshold -> must alert ONCE with exact stage & station
            await asyncio.sleep(0.08)
            res_stalled = await rt.check_cycle_stall_once()
            assert res_stalled["stalled"] is True
            assert res_stalled["alerted"] is True
            assert res_stalled["stage"] == "mos_hub:KATL"
            assert len(alerts) == 1
            assert alerts[0]["alert_code"] == "CYCLE_STAGE_STALL"
            assert "mos_hub:KATL" in alerts[0]["summary"]
            assert any("[STALL WATCHDOG]" in r.message and "mos_hub:KATL" in r.message for r in caplog.records)

            # Immediate repeat check must be deduplicated (no spam)
            res_dedup = await rt.check_cycle_stall_once()
            assert res_dedup["stalled"] is True
            assert res_dedup["alerted"] is False
            assert len(alerts) == 1

            # Feed MUST NOT be cancelled/aborted: once unblocked, enrichment finishes intact
            release_mos.set()
            snap_out = await fetch_task
            assert snap_out is not None
            assert (snap_out.metadata or {}).get("slow_mos_marker") == "completed"

            # Clearing stage after stall logs recovery and resets state
            rt._set_cycle_stage(None)
            assert any("Recovered from stage=mos_hub:KATL" in r.message for r in caplog.records)
            res_after = await rt.check_cycle_stall_once()
            assert res_after["stalled"] is False
            assert res_after["stage"] is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_telegram_alerts_only_suppresses_trades_and_allows_system_alerts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TELEGRAM_ALERTS_ONLY=true must suppress signals/fills/METAR/digest while keeping runtime & stale alerts."""
    from weather_quant.domain.models import FillRecord, PortfolioSummary, SignalCard
    from weather_quant.telegram.radar_bot import TelegramRadarBot

    t0 = datetime(2026, 12, 26, 20, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    sent: list[tuple[str, str]] = []

    class _FakeTransport:
        async def send_message(self, chat_id: str, text: str) -> None:
            sent.append((chat_id, text))

    # Verify from_env parses TELEGRAM_ALERTS_ONLY=true and optional TELEGRAM_API_BASE_URL
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "dummy-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456")
    monkeypatch.setenv("TELEGRAM_ALERTS_ONLY", "true")
    monkeypatch.setenv("TELEGRAM_API_BASE_URL", "https://tg-proxy.example.workers.dev/")
    env_bot = TelegramRadarBot.from_env(clock=clock)
    assert env_bot.enabled is True
    assert env_bot.alerts_only is True
    assert env_bot.is_polling is False
    assert getattr(env_bot.transport, "base_url", None) == "https://tg-proxy.example.workers.dev"

    bot = TelegramRadarBot(
        transport=_FakeTransport(),
        chat_id="123456",
        clock=clock,
        alerts_only=True,
    )

    sig = SignalCard(
        signal_id="sig-1",
        event_id="ev-1",
        station_icao="KATL",
        bucket_id="b-1",
        bucket_label="14°C",
        side="BUY",
        phase="PREMARKET_ENTRY",
        fair_probability=0.80,
        limit_price=0.70,
        edge=0.10,
        suggested_size_usd=5.0,
        model_version="emos-phys-ai-v5-beta1",
        strategy_version="kelly-multi-strict-v6.5.4",
        created_at_utc=t0,
    )
    fill = FillRecord(
        fill_id="fill-1",
        order_id="ord-1",
        event_id="ev-1",
        station_icao="KATL",
        bucket_id="b-1",
        side="BUY",
        fill_price=0.70,
        fill_shares=7.14,
        fill_usd=4.998,
        fee_usd=0.0,
        is_maker=True,
        model_version="emos-phys-ai-v5-beta1",
        strategy_version="kelly-multi-strict-v6.5.4",
        filled_at_utc=t0,
    )
    prev_m = MetarObservation(
        station_icao="KATL",
        raw_report="METAR KATL 261900Z 10/05",
        observed_at_utc=t0 - timedelta(hours=1),
        ingested_at_utc=t0 - timedelta(hours=1),
        temp_c=10.0,
        whole_temp_c=10.0,
        is_routine=True,
    )
    curr_m = MetarObservation(
        station_icao="KATL",
        raw_report="METAR KATL 262000Z 13/05",
        observed_at_utc=t0,
        ingested_at_utc=t0,
        temp_c=13.0,
        whole_temp_c=13.0,
        is_routine=True,
    )
    summary = PortfolioSummary(
        equity_usd=100.0,
        cash_usd=95.0,
        locked_collateral_usd=5.0,
        realized_pnl_usd=0.0,
        unrealized_pnl_usd=0.0,
        intraday_cash_reserve_usd=40.0,
        available_premarket_cash_usd=55.0,
        open_positions_count=1,
        resting_orders_count=0,
        operator_paused=False,
        active_model_version="emos-phys-ai-v5-beta1",
        active_strategy_version="kelly-multi-strict-v6.5.4",
        as_of_utc=t0,
    )

    # Trading / routine notifications MUST be suppressed
    assert await bot.send_signal(sig) is False
    assert await bot.notify_fill(fill) is False
    assert await bot.notify_metar_shift(prev_m, curr_m) is False
    assert await bot.send_daily_digest(summary) is False
    assert len(sent) == 0

    # Failure / health alerts MUST still be delivered
    assert await bot.notify_runtime_alert(
        alert_code="CYCLE_STAGE_STALL",
        summary="Cycle stuck in mos_hub:KATL for 185s",
        now_utc=t0,
    ) is True
    assert await bot.notify_stale_feed(
        stale_count=50,
        total_count=2000,
        dead_seconds=150.0,
        now_utc=t0,
    ) is True
    assert len(sent) == 2
    assert "CYCLE_STAGE_STALL" in sent[0][1]
    assert "CLOB STALE_FEED" in sent[1][1]




