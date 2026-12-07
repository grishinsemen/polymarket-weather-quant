"""Generate <=2026-11-24 Phys+AI warm-start cache, register emos-phys-ai-v4, and run live sanity check.

Strictly enforces local_date <= 2026-11-24 on warm-start generation so 2026-11-25+ live
Parquet Experiment Replay remains 100% pure Out-of-Sample.
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import Bucket, ModelVersionRecord, Polarity, Station, WeatherEvent
from weather_quant.ml.dataset_builder import MosDatasetSample
from weather_quant.ml.quantile_mos import register_model_version
from weather_quant.probability.calibration import build_synthetic_degree_buckets
from weather_quant.probability.engine import EnsembleProbabilityEngine, round_half_away, to_event_unit
from weather_quant.probability.student_t_emos import (
    AI_SHADOW_MODELS,
    DEFAULT_REGIONAL_DEBIASED_HET_VAR,
    DEFAULT_REGIONAL_FAMILY_HET_VAR,
    DEFAULT_REGIONAL_FAMILY_WEIGHTS,
    DEFAULT_REGIONAL_NWP_WEIGHTS,
    DEFAULT_SHADOW_MODEL_WEIGHTS,
    HIGHRES_SHADOW_MODELS,
    region_polarity_key,
)
from weather_quant.storage.database import Database

MAX_WARMSTART_DATE = date(2026, 11, 24)
WARMSTART_PATH = ROOT / "data" / "models" / "emos_phys_ai_v4_warmstart_2026-11-24.json"
DATASET_365D_PATH = ROOT / "data" / "ml" / "mos_history_365d.json"
SHADOW_365D_PATH = ROOT / "data" / "ml" / "shadow_daily_365d.json"


def _weighted_shadow_mean(
    extremes: dict[str, float],
    models: tuple[str, ...],
    weights_map: dict[str, float],
) -> float | None:
    num = 0.0
    den = 0.0
    for m_name in models:
        val = extremes.get(m_name)
        if val is None:
            continue
        w = max(0.05, float(weights_map.get(m_name, 0.30)))
        num += w * float(val)
        den += w
    return (num / den) if den > 1e-9 else None


def _causal_ewma_bias(
    hist: list[dict[str, Any]],
    field_name: str,
    target_date: date,
    *,
    half_life_days: float = 14.0,
    shrinkage_days: float = 7.0,
) -> float:
    num = 0.0
    den = 0.0
    for h in hist[-60:]:
        v = h.get(field_name)
        if v is None:
            continue
        age = (target_date - h["_date"]).days
        if 0 < age <= 60:
            w = 0.5 ** ((age - 1) / half_life_days)
            num += w * (h["observed_extreme_c"] - float(v))
            den += w
    return (num / (den + shrinkage_days)) if den > 1e-9 else 0.0


def build_v4_warmstart_file(
    dataset_path: Path = DATASET_365D_PATH,
    shadow_path: Path = SHADOW_365D_PATH,
    out_path: Path = WARMSTART_PATH,
    max_date: date = MAX_WARMSTART_DATE,
    keep_last_days: int = 60,
) -> dict[str, int]:
    """Export strictly pre-OOS (<= max_date) Phys+AI, per-family, and Old3 DailyBiasObservation pairs."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    shadow_daily: dict[str, dict[str, float]] = json.loads(shadow_path.read_text(encoding="utf-8"))["daily"]
    grouped_samples: dict[str, list[tuple[MosDatasetSample, Station]]] = defaultdict(list)

    for item in raw:
        s = MosDatasetSample.model_validate(item)
        if s.target_temp_c is None or s.local_date > max_date:
            continue
        st = get_station(s.station_icao)
        if st is None:
            continue
        key = f"{s.station_icao.upper()}_{s.polarity.value}"
        grouped_samples[key].append((s, st))

    trimmed: dict[str, list[dict[str, Any]]] = {}
    total_rows = 0
    for key, pairs in sorted(grouped_samples.items()):
        pairs.sort(key=lambda pair: pair[0].local_date)
        hist: list[dict[str, Any]] = []
        for s, st in pairs:
            rp_key = region_polarity_key(st, s.polarity)
            w_e, w_g, w_i = DEFAULT_REGIONAL_NWP_WEIGHTS[rp_key]
            c0, c1 = DEFAULT_REGIONAL_DEBIASED_HET_VAR[rp_key]
            c0_f, c1_f, c2_f = DEFAULT_REGIONAL_FAMILY_HET_VAR[rp_key]

            e_t = float(s.features["ecmwf_extreme_c"])
            g_t = float(s.features["gfs_extreme_c"])
            i_t = float(s.features["icon_extreme_c"])
            old3_mean = w_e * e_t + w_g * g_t + w_i * i_t
            eq_m = (e_t + g_t + i_t) / 3.0
            im_var = ((e_t - eq_m) ** 2 + (g_t - eq_m) ** 2 + (i_t - eq_m) ** 2) / 3.0

            sh = shadow_daily.get(f"{s.station_icao.upper()}|{s.local_date.isoformat()}|{s.polarity.value}", {})
            mu_hr = _weighted_shadow_mean(sh, HIGHRES_SHADOW_MODELS, DEFAULT_SHADOW_MODEL_WEIGHTS)
            mu_ai = _weighted_shadow_mean(sh, AI_SHADOW_MODELS, DEFAULT_SHADOW_MODEL_WEIGHTS)

            if mu_hr is None and mu_ai is None:
                phys_ai_mean = old3_mean
                het_std = max(0.35, math.sqrt(max(0.05, c0 + c1 * im_var)))
            else:
                w_old3, w_hr, w_ai = DEFAULT_REGIONAL_FAMILY_WEIGHTS[rp_key]
                terms = [(old3_mean, w_old3)]
                if mu_hr is not None:
                    terms.append((mu_hr, w_hr))
                if mu_ai is not None:
                    terms.append((mu_ai, w_ai))
                w_tot = sum(w for _, w in terms)
                phys_ai_mean = sum(v * w for v, w in terms) / w_tot if w_tot > 1e-9 else old3_mean

                b_old3 = _causal_ewma_bias(hist, "old3_extreme_c", s.local_date)
                fam_vals = [old3_mean + b_old3]
                if mu_hr is not None:
                    fam_vals.append(mu_hr + _causal_ewma_bias(hist, "highres_extreme_c", s.local_date))
                if mu_ai is not None:
                    fam_vals.append(mu_ai + _causal_ewma_bias(hist, "ai_extreme_c", s.local_date))
                if len(fam_vals) >= 2:
                    mean_f = sum(fam_vals) / len(fam_vals)
                    fam_var = min(16.0, sum((v - mean_f) ** 2 for v in fam_vals) / len(fam_vals))
                    het_std = max(0.35, math.sqrt(max(0.05, c0_f + c1_f * im_var + c2_f * fam_var)))
                else:
                    het_std = max(0.35, math.sqrt(max(0.05, c0 + c1 * im_var)))

            obs_utc = s.target_observed_at_utc or datetime(
                s.local_date.year, s.local_date.month, s.local_date.day, 23, 0, tzinfo=timezone.utc
            )
            hist.append(
                {
                    "_date": s.local_date,
                    "local_date": s.local_date.isoformat(),
                    "forecast_extreme_c": round(phys_ai_mean, 4),
                    "raw_forecast_extreme_c": round(old3_mean, 4),
                    "old3_extreme_c": round(old3_mean, 4),
                    "highres_extreme_c": round(mu_hr, 4) if mu_hr is not None else None,
                    "ai_extreme_c": round(mu_ai, 4) if mu_ai is not None else None,
                    "observed_extreme_c": round(float(s.target_temp_c), 4),
                    "forecast_std_c": round(het_std, 4),
                    "observed_at_utc": obs_utc.isoformat(),
                    "is_routine": True,
                }
            )

        kept = [{k: v for k, v in row.items() if k != "_date"} for row in hist[-keep_last_days:]]
        trimmed[key] = kept
        total_rows += len(kept)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(trimmed, separators=(",", ":")), encoding="utf-8")
    return {"keys": len(trimmed), "total_rows": total_rows}


def _make_sanity_buckets(station: Station, center_c: float, event_id: str) -> list[Bucket]:
    if station.country.strip().upper() != "US":
        return build_synthetic_degree_buckets(round_half_away(center_c), event_id=event_id, half_width=5)
    center_f = round_half_away(to_event_unit(center_c, "F"))
    if center_f % 2 != 0:
        center_f += 1
    lo_edge = center_f - 10
    hi_edge = center_f + 10
    buckets: list[Bucket] = [
        Bucket(
            bucket_id=f"{event_id}-b0",
            market_id=f"{event_id}-m0",
            token_id=f"{event_id}-t0",
            label=f"{lo_edge}°F or below",
            lower_bound=None,
            upper_bound=float(lo_edge),
            unit="F",
            outcome_index=0,
        )
    ]
    idx = 1
    for deg in range(lo_edge + 2, hi_edge, 2):
        buckets.append(
            Bucket(
                bucket_id=f"{event_id}-b{idx}",
                market_id=f"{event_id}-m{idx}",
                token_id=f"{event_id}-t{idx}",
                label=f"{deg - 1}-{deg}°F",
                lower_bound=float(deg - 1),
                upper_bound=float(deg),
                unit="F",
                outcome_index=idx,
            )
        )
        idx += 1
    buckets.append(
        Bucket(
            bucket_id=f"{event_id}-b{idx}",
            market_id=f"{event_id}-m{idx}",
            token_id=f"{event_id}-t{idx}",
            label=f"{hi_edge - 1}°F or higher",
            lower_bound=float(hi_edge - 1),
            upper_bound=None,
            unit="F",
            outcome_index=idx,
        )
    )
    return buckets


async def main() -> None:
    stats_ws = build_v4_warmstart_file()
    print(
        f"Built v4 warm-start cache <= {MAX_WARMSTART_DATE.isoformat()}: "
        f"{stats_ws['keys']} station-polarity pools, {stats_ws['total_rows']} rows -> {WARMSTART_PATH}",
        flush=True,
    )

    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    try:
        existing = {m.model_version: m for m in await db.list_model_versions()}
        v4_cfg: dict[str, Any] = {
            "distribution_mode": "student_t_cdf",
            "student_t_df": 6.0,
            "bias_window_days": 60,
            "bias_half_life_days": 14.0,
            "scale_half_life_days": 21.0,
            "use_regional_nwp_weights": True,
            "use_shadow_phys_ai": True,
            "use_family_variance": True,
            "align_warmstart_bias_basis": True,
            "use_censored_max": True,
            "use_intraday_nowcast": True,
            "mos_anchor_weight": 0.30,
            "regional_nwp_weights": {k: list(v) for k, v in DEFAULT_REGIONAL_NWP_WEIGHTS.items()},
            "regional_family_weights": {k: list(v) for k, v in DEFAULT_REGIONAL_FAMILY_WEIGHTS.items()},
            "shadow_model_weights": dict(DEFAULT_SHADOW_MODEL_WEIGHTS),
            "regional_het_var": {k: list(v) for k, v in DEFAULT_REGIONAL_DEBIASED_HET_VAR.items()},
            "regional_family_het_var": {k: list(v) for k, v in DEFAULT_REGIONAL_FAMILY_HET_VAR.items()},
            "warmstart_bias_path": "data/models/emos_phys_ai_v4_warmstart_2026-11-24.json",
        }
        v4_rec = ModelVersionRecord(
            model_version="emos-phys-ai-v4",
            model_type="emos_student_t",
            description=(
                "Two-family Hybrid Phys+HighRes+AI Student-t(df=6) EMOS + Autonomous Intraday Nowcast "
                "(dT/dt, cloud/wind, HRRR 15m/LAMP, Kalman transition), 365d <=2026-11-24 warm-start"
            ),
            feature_schema_hash="emos-phys-ai-v4",
            train_start_utc=datetime(2025, 11, 26, 0, 0, tzinfo=timezone.utc),
            train_end_utc=datetime(2026, 11, 24, 23, 59, 59, tzinfo=timezone.utc),
            brier_score=None,
            pinball_loss=None,
            config_json=v4_cfg,
            is_active=False,
            created_at_utc=datetime.now(timezone.utc),
        )
        if "emos-phys-ai-v4" in existing:
            await db.conn.execute(
                "UPDATE model_versions SET config_json = ?, description = ? WHERE model_version = ?",
                (json.dumps(v4_cfg), v4_rec.description, "emos-phys-ai-v4"),
            )
            await db.conn.commit()
            print("Updated ModelVersion 'emos-phys-ai-v4' config_json (is_active preserved).", flush=True)
            v4_rec = existing["emos-phys-ai-v4"].model_copy(
                update={"config_json": v4_cfg, "description": v4_rec.description}
            )
        else:
            await register_model_version(db, v4_rec, activate=False)
            print("Registered ModelVersion 'emos-phys-ai-v4' (is_active=False).", flush=True)

        v2_rec = existing.get("emos-student-t-v2")
    finally:
        await db.close()

    # Live side-by-side sanity check on archived snapshots with shadow_models
    if v2_rec is None:
        print("Skipping side-by-side live comparison: emos-student-t-v2 not found in DB.", flush=True)
        return

    store = ParquetArchiveStore(ROOT / "data" / "archive")
    recent_snaps = store.read_latest_ensemble_snapshots(
        start_utc=datetime.now(timezone.utc) - timedelta(days=2),
        dedupe_by="station",
        keep="latest",
    )
    shadow_snaps = [
        s for s in recent_snaps if isinstance((s.metadata or {}).get("shadow_models"), dict)
    ]
    print(
        f"\n=== LIVE SIDE-BY-SIDE SANITY CHECK (shadow-covered latest snapshots={len(shadow_snaps)}) ===",
        flush=True,
    )
    if not shadow_snaps:
        print("No shadow-covered snapshots found yet in archive; restart backend or wait 1 cycle.", flush=True)
        return

    eng_v2 = EnsembleProbabilityEngine.from_model_config(v2_rec.config_json)
    eng_v4 = EnsembleProbabilityEngine.from_model_config(v4_rec.config_json)
    target_date = datetime.now(timezone.utc).date() + timedelta(days=1)

    for snap in sorted(shadow_snaps, key=lambda s: s.station_icao)[:10]:
        st = get_station(snap.station_icao)
        if st is None:
            continue
        meta = snap.metadata or {}
        center_guess = float(snap.member_temps_c[0][0]) if snap.member_temps_c and snap.member_temps_c[0] else 12.0
        ext_map = meta.get("model_extremes_c")
        if isinstance(ext_map, dict) and ext_map:
            center_guess = sum(float(v) for v in ext_map.values()) / len(ext_map)

        unit = "F" if st.country.upper() == "US" else "C"
        buckets = _make_sanity_buckets(st, center_guess, f"sanity-{st.icao}")
        event = WeatherEvent(
            event_id=f"sanity-{st.icao}",
            slug=f"sanity-{st.icao}",
            title=f"Sanity {st.icao}",
            url="https://polymarket.com",
            station=st,
            local_date=target_date,
            polarity=Polarity.HIGHEST,
            remark_tenths_enabled=True,
            unit=unit,
            buckets=buckets,
            fees_enabled=True,
            fee_type="weather_fees",
            taker_base_fee_bps=1000,
            maker_base_fee_bps=0,
            neg_risk=True,
            active=True,
            discovered_at_utc=snap.ingested_at_utc,
        )
        clock = VirtualClock(snap.ingested_at_utc + timedelta(seconds=1))
        try:
            station_tz = ZoneInfo(st.timezone)
            day_indices = [
                idx
                for idx, ts in enumerate(snap.hourly_timestamps_utc)
                if (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).astimezone(station_tz).date() == target_date
            ]
            day_trajectories = [
                [float(traj[idx]) for idx in day_indices]
                for traj in snap.member_temps_c
                if day_indices and len(traj) > max(day_indices)
            ]
            raw_extremes_c = [max(traj) for traj in day_trajectories]
            s_v2 = eng_v2.evaluate_premarket_layer2(
                station=st,
                event=event,
                ensemble=snap,
                day_indices=day_indices,
                day_trajectories=day_trajectories,
                raw_extremes_c=raw_extremes_c,
                decision_time=clock.now(),
            )
            s_v4 = eng_v4.evaluate_premarket_layer2(
                station=st,
                event=event,
                ensemble=snap,
                day_indices=day_indices,
                day_trajectories=day_trajectories,
                raw_extremes_c=raw_extremes_c,
                decision_time=clock.now(),
            )
            p_v2 = eng_v2.compute_probabilities(
                station=st, event=event, ensemble=snap, clock=clock, model_version="emos-student-t-v2"
            )
            p_v4 = eng_v4.compute_probabilities(
                station=st, event=event, ensemble=snap, clock=clock, model_version="emos-phys-ai-v4"
            )
        except Exception as exc:
            print(f"  {st.icao}: skipped ({exc})", flush=True)
            continue

        top_v2 = max(p_v2.buckets, key=lambda b: b.fair_probability)
        top_v4 = max(p_v4.buckets, key=lambda b: b.fair_probability)
        n_sh = len(((meta.get("shadow_models") or {}).get("highres") or {}))
        mu2 = float(s_v2.mu_c)
        mu4 = float(s_v4.mu_c)
        sig2 = float(s_v2.sigma_c)
        sig4 = float(s_v4.sigma_c)
        print(
            f"  {st.icao:<4} (shadow={n_sh}m): "
            f"v2 mu={mu2:6.2f}C sig={sig2:.2f}C top={top_v2.label}({top_v2.fair_probability*100:.1f}%) | "
            f"v4 mu={mu4:6.2f}C sig={sig4:.2f}C top={top_v4.label}({top_v4.fair_probability*100:.1f}%) | "
            f"dMu={mu4-mu2:+.2f}C",
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
