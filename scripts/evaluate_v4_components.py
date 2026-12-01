"""Per-component evaluation & weight rebalancing diagnostic ("сверка часов") for emos-phys-ai-v4.

Evaluates each individual model cog (Old3, HighRes, AI, MOS) on any short window (--days 14/30/60)
using either cached 365d history (--source history) or live settled Parquet markets (--source live),
and checks whether regional family weights (old3, highres, ai) need rebalancing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.discovery.stations import get_station
from weather_quant.domain.models import MetarObservation, Polarity, Station
from weather_quant.probability.engine import EnsembleProbabilityEngine
from weather_quant.probability.student_t_emos import (
    AI_SHADOW_MODELS,
    DEFAULT_REGIONAL_FAMILY_WEIGHTS,
    DEFAULT_REGIONAL_NWP_WEIGHTS,
    DEFAULT_SHADOW_MODEL_WEIGHTS,
    HIGHRES_SHADOW_MODELS,
    extract_shadow_model_extremes_c,
    region_of_station,
)
from weather_quant.replay.runner import _ensure_utc, _metar_available_at_utc, _select_freshest_ensemble
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import settlement_close_utc
from zoneinfo import ZoneInfo


def _weighted_family(sh: dict[str, float], models: tuple[str, ...]) -> float | None:
    items = [(sh[m], DEFAULT_SHADOW_MODEL_WEIGHTS.get(m, 0.30)) for m in models if m in sh]
    if not items:
        return None
    return sum(v * w for v, w in items) / sum(w for _, w in items)


def _load_history_records(days: int, max_date: date, polarity: str) -> list[dict[str, Any]]:
    rows = json.loads((ROOT / "data" / "ml" / "mos_history_365d.json").read_text(encoding="utf-8"))
    shadow = json.loads((ROOT / "data" / "ml" / "shadow_daily_365d.json").read_text(encoding="utf-8"))["daily"]
    min_date = max_date - timedelta(days=max(1, days) - 1)
    out: list[dict[str, Any]] = []
    for r in rows:
        if r.get("target_temp_c") is None or r["polarity"] != polarity:
            continue
        d = date.fromisoformat(r["local_date"])
        if d < min_date or d > max_date:
            continue
        st = get_station(r["station_icao"])
        if st is None:
            continue
        reg = region_of_station(st)
        wo = DEFAULT_REGIONAL_NWP_WEIGHTS[f"{reg}_{polarity}"]
        f = r["features"]
        e, g, i = float(f["ecmwf_extreme_c"]), float(f["gfs_extreme_c"]), float(f["icon_extreme_c"])
        old3 = wo[0] * e + wo[1] * g + wo[2] * i
        sh = dict(shadow.get(f"{r['station_icao']}|{r['local_date']}|{polarity}", {}))
        sh.update({"ecmwf_ifs025": e, "gfs_seamless": g, "icon_seamless": i, "old3_weighted": old3})
        out.append({"icao": r["station_icao"], "reg": reg, "date": r["local_date"], "y": float(r["target_temp_c"]), "models": sh})
    return out


async def _load_live_records(days: int, polarity: str) -> list[dict[str, Any]]:
    now_utc = datetime.now(timezone.utc)
    start_utc = now_utc - timedelta(days=max(2, days + 2))
    min_local_date = (now_utc - timedelta(days=days)).date()

    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    try:
        events = await db.list_weather_events(active_only=False)
    finally:
        await db.close()

    store = ParquetArchiveStore(ROOT / "data" / "archive")
    ensembles = store.read_ensemble_snapshots(start_utc=start_utc)
    metars = store.read_metar_observations(start_utc=start_utc)

    ens_by_station: dict[str, list[Any]] = defaultdict(list)
    for e in ensembles:
        ens_by_station[e.station_icao.upper()].append(e)
    metars_by_station: dict[str, list[MetarObservation]] = defaultdict(list)
    for m in metars:
        if m.is_routine and not m.raw_report.strip().upper().startswith("SPECI"):
            metars_by_station[m.station_icao.upper()].append(m)

    out: list[dict[str, Any]] = []
    for ev in events:
        if ev.polarity.value != polarity or ev.local_date < min_local_date or settlement_close_utc(ev) > now_utc:
            continue
        st = ev.station
        tz = ZoneInfo(st.timezone)
        icao = st.icao.upper()
        day_metars = [
            m for m in metars_by_station.get(icao, ())
            if _ensure_utc(m.observed_at_utc).astimezone(tz).date() == ev.local_date
        ]
        if len(day_metars) < 6:
            continue
        obs_temps = [EnsembleProbabilityEngine.obs_settlement_temp_c(m, ev.remark_tenths_enabled) for m in day_metars]
        y = max(obs_temps) if ev.polarity == Polarity.HIGHEST else min(obs_temps)

        pre_ens = [e for e in ens_by_station.get(icao, ()) if _ensure_utc(e.ingested_at_utc) <= _ensure_utc(settlement_close_utc(ev)) - timedelta(hours=12)]
        ens = _select_freshest_ensemble(ev, None, pre_ens[-1] if pre_ens else None, tz)
        if ens is None:
            continue
        day_indices = [
            idx for idx, ts in enumerate(ens.hourly_timestamps_utc)
            if _ensure_utc(ts).astimezone(tz).date() == ev.local_date
        ]
        if not day_indices:
            continue

        reg = region_of_station(st)
        wo = DEFAULT_REGIONAL_NWP_WEIGHTS[f"{reg}_{polarity}"]
        meta = ens.metadata or {}
        mhm = meta.get("model_hourly_means_c") or {}
        models_map: dict[str, float] = {}
        for m_n in ("ecmwf_ifs025", "gfs_seamless", "icon_seamless"):
            series = mhm.get(m_n)
            if isinstance(series, list) and len(series) > max(day_indices):
                vs = [float(series[i]) for i in day_indices]
                models_map[m_n] = max(vs) if ev.polarity == Polarity.HIGHEST else min(vs)
        if all(k in models_map for k in ("ecmwf_ifs025", "gfs_seamless", "icon_seamless")):
            models_map["old3_weighted"] = (
                wo[0] * models_map["ecmwf_ifs025"]
                + wo[1] * models_map["gfs_seamless"]
                + wo[2] * models_map["icon_seamless"]
            )
        else:
            continue

        sh_ext = extract_shadow_model_extremes_c(ens, ev.local_date, st.timezone, ev.polarity)
        models_map.update(sh_ext)
        if meta.get("mosmix_high_c") is not None and polarity == "HIGHEST":
            models_map["mos_anchor"] = float(meta["mosmix_high_c"])
        elif meta.get("nbm_high_c") is not None and polarity == "HIGHEST":
            models_map["mos_anchor"] = float(meta["nbm_high_c"])
        out.append({"icao": icao, "reg": reg, "date": ev.local_date.isoformat(), "y": y, "models": models_map})
    return out


def analyze_records(records: list[dict[str, Any]], *, polarity: str, shrink_prior_strength: float = 0.50) -> None:
    if not records:
        print("No records found in selected window.")
        return
    dates = sorted({r["date"] for r in records})
    print(f"=== V4 COMPONENT SCORECARD & REBALANCE CHECK (n={len(records)}, {dates[0]}..{dates[-1]}, {polarity}) ===")

    for reg in ("US", "EU", "ASIA_OTHER"):
        sub = [r for r in records if r["reg"] == reg]
        if not sub:
            continue
        cur_w = DEFAULT_REGIONAL_FAMILY_WEIGHTS[f"{reg}_{polarity}"]

        per_model_errs: dict[str, list[float]] = defaultdict(list)
        fam_pts: list[tuple[float, float, float, float, float]] = []
        for r in sub:
            m = r["models"]
            y = r["y"]
            mu_hr = _weighted_family(m, HIGHRES_SHADOW_MODELS)
            mu_ai = _weighted_family(m, AI_SHADOW_MODELS)
            for k, val in m.items():
                per_model_errs[k].append(y - val)
            if mu_hr is not None:
                per_model_errs["HIGHRES_FAMILY"].append(y - mu_hr)
            if mu_ai is not None:
                per_model_errs["AI_FAMILY"].append(y - mu_ai)
            if mu_hr is not None and mu_ai is not None:
                v4_cur = cur_w[0] * m["old3_weighted"] + cur_w[1] * mu_hr + cur_w[2] * mu_ai
                per_model_errs["V4_CURRENT"].append(y - v4_cur)
                fam_pts.append((m["old3_weighted"], mu_hr, mu_ai, v4_cur, y))

        print(f"\n[{reg} | settled={len(sub)}, with_shadow={len(fam_pts)}]")
        ranked: list[tuple[float, str, int, float, float, float]] = []
        for m_name, errs in per_model_errs.items():
            if len(errs) < max(3, min(10, len(sub) // 4)):
                continue
            arr = np.asarray(errs, dtype=np.float64)
            bias = float(np.mean(arr))
            raw_rmse = float(np.sqrt(np.mean(arr * arr)))
            deb_rmse = float(np.sqrt(np.mean((arr - bias) ** 2)))
            mae = float(np.mean(np.abs(arr)))
            ranked.append((deb_rmse, m_name, len(arr), raw_rmse, mae, bias))
        ranked.sort()
        for deb_rmse, m_name, n_m, raw_rmse, mae, bias in ranked:
            print(
                f"  {m_name:<30} n={n_m:4d} | DebiasedRMSE={deb_rmse:.3f}C  "
                f"RawRMSE={raw_rmse:.3f}C  MAE={mae:.3f}C  Bias={bias:+.3f}C"
            )

        if len(fam_pts) >= 30:
            arr = np.asarray(fam_pts, dtype=np.float64)
            y_v = arr[:, 4]
            biases = np.mean(y_v[:, None] - arr[:, :3], axis=0)
            X = arr[:, :3] + biases
            res = optimize.minimize(
                lambda w: float(np.mean((X @ w - y_v) ** 2)),
                x0=np.asarray(cur_w, dtype=np.float64),
                bounds=[(0.0, 1.0)] * 3,
                constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
            )
            opt_w = res.x
            blended_w = (1.0 - shrink_prior_strength) * opt_w + shrink_prior_strength * np.asarray(cur_w)
            cur_deb_rmse = float(np.sqrt(np.mean(((X @ np.asarray(cur_w)) - y_v) ** 2)))
            reb_deb_rmse = float(np.sqrt(np.mean(((X @ blended_w) - y_v) ** 2)))
            max_dw = float(np.max(np.abs(blended_w - np.asarray(cur_w))))
            rel_gain = (cur_deb_rmse - reb_deb_rmse) / max(cur_deb_rmse, 1e-6)
            status = "REBALANCE_SUGGESTED" if (max_dw > 0.12 and rel_gain > 0.02) else "HOLD"
            print(
                f"  -> Family Weights: cur={[round(x,3) for x in cur_w]} (RMSE={cur_deb_rmse:.3f}) | "
                f"shrunk_opt={[round(float(x),3) for x in blended_w]} (RMSE={reb_deb_rmse:.3f}, "
                f"max_dw={max_dw:.3f}, gain={rel_gain*100:+.1f}%) => [{status}]"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate individual v4 cogs and check weight rebalancing.")
    parser.add_argument("--source", choices=("history", "live"), default="history")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--max-date", default="2026-11-24")
    parser.add_argument("--polarity", choices=("HIGHEST", "LOWEST"), default="HIGHEST")
    args = parser.parse_args()

    if args.source == "history":
        recs = _load_history_records(args.days, date.fromisoformat(args.max_date), args.polarity)
    else:
        recs = asyncio.run(_load_live_records(args.days, args.polarity))
    analyze_records(recs, polarity=args.polarity)


if __name__ == "__main__":
    main()
