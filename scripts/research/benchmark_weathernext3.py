"""Causal walk-forward benchmark for Google WeatherNext 3 (0.05 deg Earth Engine) vs Routine METAR.

Usage:
    # 1) First check access, collections, bands, and live 1-point sample:
    .\\.venv\\Scripts\\python.exe scripts\\research\\benchmark_weathernext3.py --probe-only --project YOUR_GCP_PROJECT_ID

    # 2) Run causal walk-forward benchmark over recent days on KLGA, EDDM, EGLC:
    .\\.venv\\Scripts\\python.exe scripts\\research\\benchmark_weathernext3.py ^
        --project YOUR_GCP_PROJECT_ID ^
        --stations KLGA EDDM EGLC ^
        --days 14 ^
        --out data/cache/wn3_gee_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
BACKEND_SRC = ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

from weather_quant.discovery.stations import get_station
from weather_quant.domain.models import Station
from weather_quant.feeds.weathernext import (
    WN3_GEE_COLLECTION_0P05DEG,
    WN3_GEE_COLLECTION_0P1DEG,
    WeatherNextGeeShadowFeed,
)


def _load_routine_metar_extremes(
    db_path: Path,
    stations: list[Station],
    start_date: date,
    end_date: date,
) -> dict[tuple[str, date], dict[str, float]]:
    """Compute observed Routine METAR daily Tmax / Tmin in each station's local timezone."""
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        out: dict[tuple[str, date], dict[str, float]] = {}
        for st in stations:
            tz = ZoneInfo(st.timezone)
            # Fetch generous UTC window around [start_date, end_date]
            utc_start = (datetime.combine(start_date - timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)).isoformat()
            utc_end = (datetime.combine(end_date + timedelta(days=2), datetime.min.time(), tzinfo=timezone.utc)).isoformat()
            rows = conn.execute(
                """
                SELECT observed_at_utc, temp_c
                FROM metar_observations
                WHERE station_icao = ?
                  AND is_routine = 1
                  AND observed_at_utc >= ?
                  AND observed_at_utc <= ?
                ORDER BY observed_at_utc
                """,
                (st.icao.upper(), utc_start, utc_end),
            ).fetchall()
            by_day: dict[date, list[float]] = {}
            for r in rows:
                obs_raw = str(r["observed_at_utc"]).replace("Z", "+00:00")
                obs_utc = datetime.fromisoformat(obs_raw)
                if obs_utc.tzinfo is None:
                    obs_utc = obs_utc.replace(tzinfo=timezone.utc)
                loc_day = obs_utc.astimezone(tz).date()
                if start_date <= loc_day <= end_date:
                    by_day.setdefault(loc_day, []).append(float(r["temp_c"]))
            for d, vals in by_day.items():
                if len(vals) >= 12:
                    out[(st.icao.upper(), d)] = {
                        "tmax_c": max(vals),
                        "tmin_c": min(vals),
                        "obs_count": float(len(vals)),
                    }
        return out
    finally:
        conn.close()


def _extract_wn3_daily_extremes(
    hourly_temp_c: dict[str, dict[str, float]],
    st: Station,
    target_day: date,
) -> dict[str, float] | None:
    """Extract WeatherNext 3 daily Tmax/Tmin for ``target_day`` in station local timezone."""
    tz = ZoneInfo(st.timezone)
    day_means: list[float] = []
    day_p50: list[float] = []
    day_p10: list[float] = []
    day_p90: list[float] = []
    for iso_ts, stats in hourly_temp_c.items():
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        if dt.astimezone(tz).date() != target_day:
            continue
        m_val = stats.get("mean", stats.get("value"))
        if m_val is not None:
            day_means.append(float(m_val))
        if "p50" in stats:
            day_p50.append(float(stats["p50"]))
        if "p10" in stats:
            day_p10.append(float(stats["p10"]))
        if "p90" in stats:
            day_p90.append(float(stats["p90"]))

    primary = day_means or day_p50
    if len(primary) < 4:
        return None
    res: dict[str, float] = {
        "pred_tmax_c": max(primary),
        "pred_tmin_c": min(primary),
        "n_steps": float(len(primary)),
    }
    if day_p10 and day_p90:
        res["pred_tmax_p10_c"] = max(day_p10)
        res["pred_tmax_p90_c"] = max(day_p90)
        res["pred_tmin_p10_c"] = min(day_p10)
        res["pred_tmin_p90_c"] = min(day_p90)
    return res


def _summarize_errors(errs: list[float]) -> dict[str, float | int]:
    if not errs:
        return {"n": 0, "mae": float("nan"), "bias": float("nan"), "rmse": float("nan")}
    n = len(errs)
    mae = sum(abs(e) for e in errs) / n
    bias = sum(errs) / n
    rmse = math.sqrt(sum(e * e for e in errs) / n)
    return {"n": n, "mae": round(mae, 4), "bias": round(bias, 4), "rmse": round(rmse, 4)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Causal walk-forward benchmark for Google WeatherNext 3 (Earth Engine).")
    parser.add_argument("--project", default=None, help="GCP project ID for ee.Initialize(project=...).")
    parser.add_argument("--db", default=str(ROOT / "data" / "weather_quant.db"), help="Path to SQLite DB (read-only).")
    parser.add_argument("--collection", default=WN3_GEE_COLLECTION_0P05DEG, help="Primary Earth Engine WeatherNext collection.")
    parser.add_argument("--stations", nargs="+", default=["KLGA", "EDDM", "EGLC"], help="Station ICAOs to evaluate.")
    parser.add_argument("--days", type=int, default=14, help="Lookback days ending yesterday UTC.")
    parser.add_argument("--decision-utc-hour", type=int, default=18, help="Causal premarket cutoff UTC hour on D-1 (default 18:00 UTC).")
    parser.add_argument("--no-strict-pub-latency", action="store_true", help="Disable strict ingestion_time_utc <= cutoff_utc check.")
    parser.add_argument("--probe-only", action="store_true", help="Only probe Earth Engine collection accessibility, bands & 1 sample.")
    parser.add_argument("--out", default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    stations: list[Station] = []
    for code in args.stations:
        st = get_station(code.upper())
        if st is None:
            raise SystemExit(f"Unknown station ICAO: {code}")
        stations.append(st)

    feed = WeatherNextGeeShadowFeed(
        project_id=args.project,
        collection_id=args.collection,
        enabled=True,
    )

    if args.probe_only:
        print("=== Google Earth Engine WeatherNext 3 Probe ===")
        for cid in (args.collection, WN3_GEE_COLLECTION_0P1DEG):
            try:
                info = feed.probe_collection_sync(cid, sample_station=stations[0])
                print(json.dumps(info, indent=2))
            except Exception as exc:
                print(f"[ERROR] {cid}: {exc}")
        return 0

    end_day = (datetime.now(timezone.utc) - timedelta(days=1)).date()
    start_day = end_day - timedelta(days=max(1, args.days) - 1)
    print(f"Benchmarking {args.collection} | stations={[s.icao for s in stations]} | window={start_day}..{end_day}")

    truth = _load_routine_metar_extremes(Path(args.db), stations, start_day, end_day)
    print(f"Loaded {len(truth)} station-days of Routine METAR truth from {args.db}")

    rows: list[dict[str, Any]] = []
    cur = start_day
    while cur <= end_day:
        # Strictly causal decision time on D-1 at decision_utc_hour (e.g. 18:00 UTC -> premarket lead)
        decision_utc = datetime(
            (cur - timedelta(days=1)).year,
            (cur - timedelta(days=1)).month,
            (cur - timedelta(days=1)).day,
            args.decision_utc_hour,
            0,
            tzinfo=timezone.utc,
        )
        batch = feed.fetch_batch_sync(
            stations,
            collection_id=args.collection,
            as_of_utc=decision_utc,
            max_lead_hours=60,
            strict_pub_latency=not args.no_strict_pub_latency,
        )
        day_matched = 0
        for st in stations:
            icao = st.icao.upper()
            obs = truth.get((icao, cur))
            payload = batch.get(icao)
            if obs is None or payload is None:
                continue
            pred = _extract_wn3_daily_extremes(payload.get("hourly_temp_c") or {}, st, cur)
            if pred is None:
                continue
            day_matched += 1
            rows.append(
                {
                    "station_icao": icao,
                    "local_date": cur.isoformat(),
                    "init_time_utc": payload.get("init_time_utc"),
                    "obs_tmax_c": obs["tmax_c"],
                    "pred_tmax_c": pred["pred_tmax_c"],
                    "err_tmax_c": round(pred["pred_tmax_c"] - obs["tmax_c"], 4),
                    "obs_tmin_c": obs["tmin_c"],
                    "pred_tmin_c": pred["pred_tmin_c"],
                    "err_tmin_c": round(pred["pred_tmin_c"] - obs["tmin_c"], 4),
                    "n_steps": int(pred["n_steps"]),
                }
            )
        print(f"  [day] {cur.isoformat()} | cutoff={decision_utc.strftime('%Y-%m-%d %H:%MZ')} | matched={day_matched}/{len(stations)}", flush=True)
        cur += timedelta(days=1)

    print("\n=== WeatherNext 3 Causal Walk-Forward Summary (Pred - Routine METAR, °C) ===")
    print(f"{'Station':<10} {'N':>4} {'Tmax MAE':>10} {'Tmax Bias':>10} {'Tmax RMSE':>10} | {'Tmin MAE':>10} {'Tmin Bias':>10} {'Tmin RMSE':>10}")
    print("-" * 86)
    summary: dict[str, Any] = {}
    for st in stations:
        icao = st.icao.upper()
        s_rows = [r for r in rows if r["station_icao"] == icao]
        hi = _summarize_errors([r["err_tmax_c"] for r in s_rows])
        lo = _summarize_errors([r["err_tmin_c"] for r in s_rows])
        summary[icao] = {"highest": hi, "lowest": lo}
        print(
            f"{icao:<10} {hi['n']:>4d} {hi['mae']:>10.3f} {hi['bias']:>+10.3f} {hi['rmse']:>10.3f} | "
            f"{lo['mae']:>10.3f} {lo['bias']:>+10.3f} {lo['rmse']:>10.3f}"
        )
    all_hi = _summarize_errors([r["err_tmax_c"] for r in rows])
    all_lo = _summarize_errors([r["err_tmin_c"] for r in rows])
    summary["ALL"] = {"highest": all_hi, "lowest": all_lo}
    print("-" * 86)
    print(
        f"{'ALL':<10} {all_hi['n']:>4d} {all_hi['mae']:>10.3f} {all_hi['bias']:>+10.3f} {all_hi['rmse']:>10.3f} | "
        f"{all_lo['mae']:>10.3f} {all_lo['bias']:>+10.3f} {all_lo['rmse']:>10.3f}"
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "collection_id": args.collection,
                    "window": [start_day.isoformat(), end_day.isoformat()],
                    "summary": summary,
                    "rows": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved benchmark report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
