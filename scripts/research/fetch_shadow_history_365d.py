"""Fetch and cache 365-day D-1/D-2 Previous Runs for AI & regional high-res shadow models.

Caches raw Open-Meteo previous-runs JSON under ``data/ml/raw_365d/shadow_{ICAO}_2025-11-26_2026-11-25.json``
and exports leak-free daily extremes (HIGHEST / LOWEST) to ``data/ml/shadow_daily_365d.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from weather_quant.discovery.stations import list_stations
from weather_quant.domain.models import Station
from weather_quant.feeds.shadow_models import select_shadow_models_for_station

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
DEFAULT_START_DATE = "2025-11-26"
DEFAULT_END_DATE = "2026-11-25"

SHADOW_P95_LATENCY_HOURS: dict[str, float] = {
    "gfs_hrrr": 4.0,
    "icon_d2": 4.0,
    "icon_eu": 4.0,
    "ukmo_uk_deterministic_2km": 4.0,
    "meteofrance_arome_france": 4.0,
    "ncep_aigfs025": 5.5,
    "ncep_nbm_conus": 5.5,
    "ecmwf_aifs025_single": 7.0,
}


async def _retry_http(coro_fn: Any, label: str, max_attempts: int = 5) -> Any:
    delay = 6.0
    for attempt in range(1, max_attempts + 1):
        try:
            return await coro_fn()
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if code in (429, 500, 502, 503, 504) and attempt < max_attempts:
                retry_hdr = exc.response.headers.get("Retry-After")
                wait_s = delay
                if retry_hdr:
                    try:
                        wait_s = max(wait_s, min(90.0, float(retry_hdr) + 1.0))
                    except ValueError:
                        pass
                print(
                    f"  [HTTP {code}] {label}: sleeping {wait_s:.1f}s (attempt {attempt}/{max_attempts})",
                    flush=True,
                )
                await asyncio.sleep(wait_s)
                delay = min(90.0, delay * 2.0)
                continue
            raise
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            if attempt < max_attempts:
                print(
                    f"  [NET] {label}: {exc} -> sleeping {delay:.1f}s (attempt {attempt}/{max_attempts})",
                    flush=True,
                )
                await asyncio.sleep(delay)
                delay = min(90.0, delay * 1.8)
                continue
            raise


def _parse_iso_utc(raw_ts: str) -> datetime:
    cleaned = raw_ts.strip().replace(" ", "T")
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _opt_float(series: list[Any], pos: int) -> float | None:
    if pos >= len(series) or series[pos] is None:
        return None
    return float(series[pos])


def extract_daily_extremes_for_station(
    payload: dict[str, Any] | list[dict[str, Any]],
    *,
    station: Station,
    models: tuple[str, ...],
    min_hours_per_day: int = 18,
    decision_hour_utc_offset_hours: int = -6,
) -> dict[tuple[str, str], dict[str, float]]:
    """Aggregate leak-free hourly previous_day1/day2 curves into daily (HIGHEST, LOWEST) extremes."""
    blocks = payload if isinstance(payload, list) else [payload]
    station_tz = ZoneInfo(station.timezone)
    # (local_date_iso, model_name) -> list of valid hourly temps
    by_day_model: dict[tuple[str, str], list[float]] = defaultdict(list)

    for idx, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        hourly = block.get("hourly")
        if not isinstance(hourly, dict):
            continue
        raw_times = hourly.get("time") or []
        if not raw_times:
            continue

        model_series: list[tuple[str, str]] = []
        if "temperature_2m_previous_day1" in hourly or "temperature_2m_previous_day2" in hourly:
            m_name = str(block.get("model") or (models[idx] if idx < len(models) else "unknown"))
            model_series.append((m_name, ""))
        else:
            for m_name in models:
                k1 = f"temperature_2m_previous_day1_{m_name}"
                k2 = f"temperature_2m_previous_day2_{m_name}"
                if k1 in hourly or k2 in hourly:
                    model_series.append((m_name, f"_{m_name}"))

        parsed_times = [_parse_iso_utc(str(t)) for t in raw_times]
        for model_name, suffix in model_series:
            s1 = hourly.get(f"temperature_2m_previous_day1{suffix}") or []
            s2 = hourly.get(f"temperature_2m_previous_day2{suffix}") or []
            pub_latency_h = SHADOW_P95_LATENCY_HOURS.get(model_name, 6.0)

            for pos, valid_utc in enumerate(parsed_times):
                p_temp = _opt_float(s1, pos)
                f_temp = _opt_float(s2, pos)
                if p_temp is None and f_temp is None:
                    continue

                local_day = valid_utc.astimezone(station_tz).date()
                local_midnight_utc = datetime(
                    local_day.year, local_day.month, local_day.day, 0, 0, tzinfo=station_tz
                ).astimezone(timezone.utc)
                cutoff_utc = local_midnight_utc + timedelta(hours=decision_hour_utc_offset_hours)

                init_d1 = valid_utc.date() - timedelta(days=1)
                avail_d1 = datetime(init_d1.year, init_d1.month, init_d1.day, 0, 0, tzinfo=timezone.utc) + timedelta(
                    hours=pub_latency_h
                )
                init_d2 = valid_utc.date() - timedelta(days=2)
                avail_d2 = datetime(init_d2.year, init_d2.month, init_d2.day, 0, 0, tzinfo=timezone.utc) + timedelta(
                    hours=pub_latency_h
                )

                chosen: float | None = None
                if p_temp is not None and avail_d1 < cutoff_utc:
                    chosen = p_temp
                elif f_temp is not None and avail_d2 < cutoff_utc:
                    chosen = f_temp

                if chosen is not None:
                    by_day_model[(local_day.isoformat(), model_name)].append(chosen)

    daily_out: dict[tuple[str, str], dict[str, float]] = {}
    for (day_iso, model_name), vals in by_day_model.items():
        if len(vals) < min_hours_per_day:
            continue
        daily_out.setdefault((day_iso, "HIGHEST"), {})[model_name] = round(max(vals), 3)
        daily_out.setdefault((day_iso, "LOWEST"), {})[model_name] = round(min(vals), 3)
    return daily_out


async def main(*, start_date: str, end_date: str, delay_seconds: float) -> None:
    t0 = time.perf_counter()
    raw_dir = ROOT / "data" / "ml" / "raw_365d"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = ROOT / "data" / "ml" / "shadow_daily_365d.json"

    stations = sorted(list_stations(), key=lambda s: s.icao)
    daily_records: dict[str, dict[str, float]] = {}
    model_stats: dict[str, dict[str, Any]] = {}

    async with httpx.AsyncClient(timeout=45.0) as client:
        for idx, station in enumerate(stations, start=1):
            icao = station.icao.upper()
            _, hr_models, _ = select_shadow_models_for_station(station)
            cache_path = raw_dir / f"shadow_{icao}_{start_date}_{end_date}.json"

            if cache_path.exists():
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                src = "cache"
            else:
                params = {
                    "latitude": station.lat,
                    "longitude": station.lon,
                    "elevation": station.elevation_m,
                    "start_date": start_date,
                    "end_date": end_date,
                    "hourly": "temperature_2m_previous_day1,temperature_2m_previous_day2",
                    "models": ",".join(hr_models),
                    "timezone": "UTC",
                }

                async def _do_get() -> Any:
                    resp = await client.get(PREVIOUS_RUNS_URL, params=params)
                    resp.raise_for_status()
                    return resp.json()

                payload = await _retry_http(_do_get, f"{icao} ({idx}/{len(stations)})")
                cache_path.write_text(json.dumps(payload), encoding="utf-8")
                src = "network"
                if idx < len(stations) and delay_seconds > 0:
                    await asyncio.sleep(delay_seconds)

            station_daily = extract_daily_extremes_for_station(
                payload, station=station, models=hr_models
            )
            for (day_iso, pol), model_map in station_daily.items():
                key = f"{icao}|{day_iso}|{pol}"
                daily_records[key] = model_map
                if pol == "HIGHEST":
                    for m_name in model_map:
                        st_stat = model_stats.setdefault(
                            m_name,
                            {"stations": set(), "days": 0, "min_date": day_iso, "max_date": day_iso},
                        )
                        st_stat["stations"].add(icao)
                        st_stat["days"] += 1
                        if day_iso < st_stat["min_date"]:
                            st_stat["min_date"] = day_iso
                        if day_iso > st_stat["max_date"]:
                            st_stat["max_date"] = day_iso

            n_hi = sum(1 for (_, p) in station_daily if p == "HIGHEST")
            print(
                f"[{idx:02d}/{len(stations)}] {icao:<4} ({src:<7}) -> {n_hi} HIGHEST days | models={len(hr_models)}",
                flush=True,
            )

    summary_stats = {
        m: {
            "stations": len(info["stations"]),
            "highest_station_days": info["days"],
            "min_date": info["min_date"],
            "max_date": info["max_date"],
        }
        for m, info in sorted(model_stats.items())
    }
    out_obj = {
        "meta": {
            "start_date": start_date,
            "end_date": end_date,
            "station_count": len(stations),
            "record_count": len(daily_records),
            "model_coverage": summary_stats,
        },
        "daily": daily_records,
    }
    out_path.write_text(json.dumps(out_obj), encoding="utf-8")
    print(f"\nSaved {len(daily_records)} daily records to {out_path} in {time.perf_counter()-t0:.1f}s")
    print("Model coverage (HIGHEST):")
    for m, st in summary_stats.items():
        print(
            f"  {m:<32}: stations={st['stations']:2d}, days={st['highest_station_days']:5d}, "
            f"range={st['min_date']}..{st['max_date']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch 365d AI & regional high-res shadow history.")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=DEFAULT_END_DATE)
    parser.add_argument("--delay", type=float, default=4.0)
    args = parser.parse_args()
    asyncio.run(main(start_date=args.start_date, end_date=args.end_date, delay_seconds=args.delay))
