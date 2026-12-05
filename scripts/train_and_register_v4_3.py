"""Leak-free (<= 2026-11-24) walk-forward calibration and registration of emos-phys-ai-v4.3.

Trains strictly on cached 365-day historical data <= 2026-11-24 (zero OOS leakage into 2026-11-25+):
1. Per-model debiased OOS MSE weights (so raw physical 1.3-3km models like HRRR are not penalized
   for constant station biases relative to pre-debiased statistical MOS).
2. Clean regional family simplex weights (Old3, Convective HighRes 1.3-3km, AI) on stations/days
   where convective HighRes actually exists.
3. Heteroscedastic Student-t(df=6) variance coefficients (c0, c1_im_var, c2_fam_var).
4. Enriched 60-day warm-start cache ``data/models/emos_phys_ai_v4_3_warmstart_2026-11-24.json``
   containing ``shadow_extremes_c``, ``raw_forecast_std_c``, and ``station_icao``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, special

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from weather_quant.discovery.stations import get_station
from weather_quant.domain.models import ModelVersionRecord, Polarity
from weather_quant.ml.quantile_mos import register_model_version
from weather_quant.probability.student_t_emos import (
    AI_SHADOW_MODELS,
    CONVECTIVE_HIGHRES_MODELS,
    DEFAULT_REGIONAL_DEBIASED_HET_VAR,
    DEFAULT_REGIONAL_NWP_WEIGHTS,
    MOS_SHADOW_MODELS,
    SYNOPTIC_SHADOW_MODELS,
    region_polarity_key,
    solve_weighted_t_mle_location,
)
from weather_quant.storage.database import Database

TRAIN_END_DATE = "2026-11-24"
MODEL_VERSION_V4_3 = "emos-phys-ai-v4.3"
WARMSTART_V4_3_PATH = ROOT / "data" / "models" / "emos_phys_ai_v4_3_warmstart_2026-11-24.json"


def _ewma_bias(
    history: list[tuple[date, float]],
    target_day: date,
    *,
    half_life: float = 10.0,
    shrinkage: float = 6.0,
    window_days: int = 60,
) -> float:
    errs: list[float] = []
    weights: list[float] = []
    for d, err in history:
        age = (target_day - d).days
        if 0 < age <= window_days:
            errs.append(err)
            weights.append(0.5 ** ((age - 1) / half_life))
    if not errs:
        return 0.0
    w_sum = sum(weights)
    raw = solve_weighted_t_mle_location(errs, weights, nu=6.0) if len(errs) >= 3 else (
        sum(w * e for w, e in zip(weights, errs)) / max(w_sum, 1e-9)
    )
    n_eff = (w_sum * w_sum) / max(sum(w * w for w in weights), 1e-9)
    return (n_eff * raw) / (n_eff + shrinkage)


def _student_t_nll(residuals: np.ndarray, im_vars: np.ndarray, fam_vars: np.ndarray, nu: float = 6.0) -> tuple[float, float, float]:
    def loss(params: np.ndarray) -> float:
        c0, c1, c2 = float(params[0]), float(params[1]), float(params[2])
        var = np.maximum(0.12, c0 + c1 * im_vars + c2 * fam_vars)
        sigma = np.sqrt(var)
        scale = sigma * math.sqrt((nu - 2.0) / nu)
        z = residuals / scale
        nll = (
            np.log(scale)
            + 0.5 * (nu + 1.0) * np.log1p((z * z) / nu)
            + special.gammaln(0.5 * nu)
            - special.gammaln(0.5 * (nu + 1.0))
            + 0.5 * math.log(nu * math.pi)
        )
        return float(np.mean(nll))

    res = optimize.minimize(
        loss,
        x0=np.array([0.75, 0.15, 0.90], dtype=np.float64),
        bounds=[(0.25, 2.5), (0.02, 0.80), (0.10, 2.50)],
        method="L-BFGS-B",
    )
    c0, c1, c2 = res.x
    return round(float(c0), 3), round(float(c1), 3), round(float(c2), 3)


def fit_v4_3_parameters() -> tuple[dict[str, float], dict[str, list[float]], dict[str, list[float]], dict[str, list[dict[str, Any]]]]:
    mh = json.loads((ROOT / "data" / "ml" / "mos_history_365d.json").read_text(encoding="utf-8"))
    sd = json.loads((ROOT / "data" / "ml" / "shadow_daily_365d.json").read_text(encoding="utf-8"))["daily"]

    # Group strictly <= TRAIN_END_DATE chronologically per (icao, polarity)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in mh:
        ld = str(rec["local_date"])
        if ld > TRAIN_END_DATE:
            continue
        icao = str(rec["station_icao"]).strip().upper()
        pol = str(rec["polarity"]).strip().upper()
        st = get_station(icao)
        if st is None:
            continue
        grouped[(icao, pol)].append(rec)

    for k in grouped:
        grouped[k].sort(key=lambda r: str(r["local_date"]))

    # Pass 1: Walk-forward per-model debiased OOS errors (strictly causal: days < d)
    model_raw_sq: dict[str, list[float]] = defaultdict(list)
    model_deb_sq: dict[str, list[float]] = defaultdict(list)
    per_record_debiased: dict[tuple[str, str, str], dict[str, float]] = {}

    for (icao, pol), recs in grouped.items():
        hist_by_model: dict[str, list[tuple[date, float]]] = defaultdict(list)
        for rec in recs:
            ld_str = str(rec["local_date"])
            ld = date.fromisoformat(ld_str)
            obs_c = float(rec["target_temp_c"])
            sh_map = sd.get(f"{icao}|{ld_str}|{pol}") or {}
            deb_map: dict[str, float] = {}
            for m_name, raw_v in sh_map.items():
                if raw_v is None or not math.isfinite(float(raw_v)):
                    continue
                val = float(raw_v)
                b_m = _ewma_bias(hist_by_model[m_name], ld)
                deb_val = val + b_m
                deb_map[m_name] = deb_val
                if len(hist_by_model[m_name]) >= 14:
                    model_raw_sq[m_name].append((obs_c - val) ** 2)
                    model_deb_sq[m_name].append((obs_c - deb_val) ** 2)
                hist_by_model[m_name].append((ld, obs_c - val))
            per_record_debiased[(icao, pol, ld_str)] = deb_map

    shadow_model_weights: dict[str, float] = {}
    print("=== PASS 1: PER-MODEL DEBIASED OOS RMSE (<= 2026-11-24) ===")
    all_tracked = (*CONVECTIVE_HIGHRES_MODELS, *MOS_SHADOW_MODELS, *AI_SHADOW_MODELS, *SYNOPTIC_SHADOW_MODELS)
    for m_name in all_tracked:
        deb_errs = model_deb_sq.get(m_name, [])
        raw_errs = model_raw_sq.get(m_name, [])
        if len(deb_errs) < 30:
            shadow_model_weights[m_name] = 0.35
            continue
        deb_mse = float(np.mean(deb_errs))
        raw_rmse = math.sqrt(float(np.mean(raw_errs)))
        deb_rmse = math.sqrt(deb_mse)
        w = round(1.0 / max(0.35, deb_mse), 4)
        shadow_model_weights[m_name] = w
        print(f"  {m_name:32s}: n={len(deb_errs):5d} | raw_RMSE={raw_rmse:.3f}C -> deb_RMSE={deb_rmse:.3f}C | w={w:.4f}")

    # Pass 2: Clean family simplex weights (Old3, Convective HighRes 1.3-3km, AI, independent MOS) + het variance
    pool_rows: dict[str, list[tuple[float, float, float, float, float | None, float]]] = defaultdict(list)
    warmstart_out: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for (icao, pol), recs in grouped.items():
        st = get_station(icao)
        assert st is not None
        polarity = Polarity.HIGHEST if pol == "HIGHEST" else Polarity.LOWEST
        rp_key = region_polarity_key(st, polarity)
        w_e, w_g, w_i = DEFAULT_REGIONAL_NWP_WEIGHTS[rp_key]
        c0_r, c1_r = DEFAULT_REGIONAL_DEBIASED_HET_VAR[rp_key]
        old3_hist: list[tuple[date, float]] = []

        for rec in recs:
            ld_str = str(rec["local_date"])
            ld = date.fromisoformat(ld_str)
            obs_c = float(rec["target_temp_c"])
            feats = rec["features"]
            ec = float(feats["ecmwf_extreme_c"])
            gf = float(feats["gfs_extreme_c"])
            ic = float(feats["icon_extreme_c"])
            mu_old3 = w_e * ec + w_g * gf + w_i * ic
            mean3 = (ec + gf + ic) / 3.0
            im_var = ((ec - mean3) ** 2 + (gf - mean3) ** 2 + (ic - mean3) ** 2) / 3.0
            raw_std_c = round(max(0.35, math.sqrt(max(0.05, c0_r + c1_r * im_var))), 4)

            b_old3 = _ewma_bias(old3_hist, ld)
            d_old3 = mu_old3 + b_old3
            old3_hist.append((ld, obs_c - mu_old3))

            deb_map = per_record_debiased[(icao, pol, ld_str)]
            sh_raw = sd.get(f"{icao}|{ld_str}|{pol}") or {}

            def _wmean(models: tuple[str, ...], src: dict[str, float]) -> float | None:
                num, den = 0.0, 0.0
                for m in models:
                    if m in src and math.isfinite(float(src[m])):
                        wm = shadow_model_weights.get(m, 0.35)
                        num += wm * float(src[m])
                        den += wm
                return (num / den) if den > 1e-9 else None

            d_hr = _wmean(CONVECTIVE_HIGHRES_MODELS, deb_map)
            d_ai = _wmean(AI_SHADOW_MODELS, deb_map)
            d_mos = _wmean(MOS_SHADOW_MODELS, deb_map)
            raw_hr = _wmean(CONVECTIVE_HIGHRES_MODELS, sh_raw)
            raw_ai = _wmean(AI_SHADOW_MODELS, sh_raw)

            if len(old3_hist) >= 20 and d_hr is not None and d_ai is not None:
                pool_rows[rp_key].append((obs_c, d_old3, d_hr, d_ai, d_mos, im_var))

            # Store clean warmstart observation for last 60 days <= 2026-11-24
            if (date.fromisoformat(TRAIN_END_DATE) - ld).days < 60:
                clean_sh = {
                    k: round(float(v), 4)
                    for k, v in sh_raw.items()
                    if v is not None and math.isfinite(float(v))
                }
                warmstart_out[f"{icao}_{pol}"].append(
                    {
                        "local_date": ld_str,
                        "forecast_extreme_c": round(mu_old3, 4),
                        "raw_forecast_extreme_c": round(mu_old3, 4),
                        "raw_forecast_std_c": raw_std_c,
                        "old3_extreme_c": round(mu_old3, 4),
                        "highres_extreme_c": round(raw_hr, 4) if raw_hr is not None else None,
                        "ai_extreme_c": round(raw_ai, 4) if raw_ai is not None else None,
                        "shadow_extremes_c": clean_sh or None,
                        "observed_extreme_c": round(obs_c, 4),
                        "forecast_std_c": raw_std_c,
                        "observed_at_utc": rec.get("target_observed_at_utc"),
                        "is_routine": True,
                        "station_icao": icao,
                    }
                )

    regional_family_weights: dict[str, list[float]] = {}
    regional_family_het_var: dict[str, list[float]] = {}
    print("\n=== PASS 2: CLEAN CONVECTIVE HIGHRES FAMILY SIMPLEX WEIGHTS (<= 2026-11-24) ===")
    for rp_key in ("US_HIGHEST", "US_LOWEST", "EU_HIGHEST", "EU_LOWEST", "ASIA_OTHER_HIGHEST", "ASIA_OTHER_LOWEST"):
        rows = pool_rows.get(rp_key, [])
        if len(rows) < 30:
            regional_family_weights[rp_key] = [0.25, 0.45, 0.30, 0.0]
            regional_family_het_var[rp_key] = [0.75, 0.15, 0.90]
            continue
        has_mos = rp_key.startswith("US_") and sum(1 for r in rows if r[4] is not None) >= 50
        if has_mos:
            m_rows = [r for r in rows if r[4] is not None]
            arr = np.asarray([(r[0], r[1], r[2], r[3], float(r[4]), r[5]) for r in m_rows], dtype=np.float64)
            y, x_o3, x_hr, x_ai, x_mos, im_v = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]

            def loss_4(u: np.ndarray) -> float:
                w = np.array([u[0], u[1], u[2], 1.0 - u[0] - u[1] - u[2]], dtype=np.float64)
                pred = w[0] * x_o3 + w[1] * x_hr + w[2] * x_ai + w[3] * x_mos
                err = y - pred
                return float(np.mean(np.log1p((err * err) / 6.0)))

            res = optimize.minimize(
                loss_4,
                x0=np.array([0.20, 0.15, 0.30], dtype=np.float64),
                bounds=[(0.05, 0.55), (0.05, 0.45), (0.10, 0.55)],
                constraints={"type": "ineq", "fun": lambda u: (1.0 - u[0] - u[1] - u[2]) - 0.10},
                method="SLSQP",
            )
            w0, w1, w2 = float(res.x[0]), float(res.x[1]), float(res.x[2])
            w3 = max(0.10, 1.0 - w0 - w1 - w2)
            s = w0 + w1 + w2 + w3
            w_list = [round(w0 / s, 3), round(w1 / s, 3), round(w2 / s, 3), round(w3 / s, 3)]
            regional_family_weights[rp_key] = w_list

            pred = w_list[0] * x_o3 + w_list[1] * x_hr + w_list[2] * x_ai + w_list[3] * x_mos
            resid = y - pred
            anchor_mid = (x_hr + x_ai + x_mos) / 3.0
            capped_o3 = anchor_mid + np.clip(x_o3 - anchor_mid, -2.0, 2.0)
            fam_stack = np.stack([capped_o3, x_hr, x_ai, x_mos], axis=1)
            fam_v = np.minimum(9.0, np.var(fam_stack, axis=1))
            c0, c1, c2 = _student_t_nll(resid, im_v, fam_v, nu=6.0)
            regional_family_het_var[rp_key] = [c0, c1, c2]
            print(
                f"  {rp_key:18s} (n={len(m_rows):4d}): w4={w_list} | MAE old3={np.mean(np.abs(y-x_o3)):.3f} hr={np.mean(np.abs(y-x_hr)):.3f} ai={np.mean(np.abs(y-x_ai)):.3f} mos={np.mean(np.abs(y-x_mos)):.3f} => blend={np.mean(np.abs(resid)):.3f}C | het={[c0, c1, c2]}"
            )
        else:
            arr = np.asarray([(r[0], r[1], r[2], r[3], r[5]) for r in rows], dtype=np.float64)
            y, x_o3, x_hr, x_ai, im_v = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]

            def mse_obj(u: np.ndarray) -> float:
                w = np.array([u[0], u[1], 1.0 - u[0] - u[1]], dtype=np.float64)
                pred = w[0] * x_o3 + w[1] * x_hr + w[2] * x_ai
                err = y - pred
                return float(np.mean(np.log1p((err * err) / 6.0)))

            res = optimize.minimize(
                mse_obj,
                x0=np.array([0.25, 0.45], dtype=np.float64),
                bounds=[(0.05, 0.70), (0.10, 0.80)],
                constraints={"type": "ineq", "fun": lambda u: (1.0 - u[0] - u[1]) - 0.10},
                method="SLSQP",
            )
            w_o3 = float(res.x[0])
            w_hr = float(res.x[1])
            w_ai = max(0.10, 1.0 - w_o3 - w_hr)
            s = w_o3 + w_hr + w_ai
            w_list = [round(w_o3 / s, 3), round(w_hr / s, 3), round(w_ai / s, 3), 0.0]
            regional_family_weights[rp_key] = w_list

            pred = w_list[0] * x_o3 + w_list[1] * x_hr + w_list[2] * x_ai
            resid = y - pred
            hr_ai_mid = 0.5 * (x_hr + x_ai)
            capped_o3 = hr_ai_mid + np.clip(x_o3 - hr_ai_mid, -2.0, 2.0)
            fam_stack = np.stack([capped_o3, x_hr, x_ai], axis=1)
            fam_v = np.minimum(9.0, np.var(fam_stack, axis=1))
            c0, c1, c2 = _student_t_nll(resid, im_v, fam_v, nu=6.0)
            regional_family_het_var[rp_key] = [c0, c1, c2]

            mae_o3 = float(np.mean(np.abs(y - x_o3)))
            mae_hr = float(np.mean(np.abs(y - x_hr)))
            mae_ai = float(np.mean(np.abs(y - x_ai)))
            mae_bl = float(np.mean(np.abs(resid)))
            print(
                f"  {rp_key:18s} (n={len(rows):4d}): w={w_list} | MAE old3={mae_o3:.3f} hr={mae_hr:.3f} ai={mae_ai:.3f} => blend={mae_bl:.3f}C | het={[c0, c1, c2]}"
            )

    # Backfill calibrated 3-family forecast_std_c into warmstart_out using fitted het_var
    for key, obs_list in warmstart_out.items():
        icao, pol = key.split("_", 1)
        st = get_station(icao)
        if st is None:
            continue
        rp_key = region_polarity_key(st, Polarity.HIGHEST if pol == "HIGHEST" else Polarity.LOWEST)
        c0_f, c1_f, c2_f = regional_family_het_var[rp_key]
        w_o3, w_hr, w_ai = regional_family_weights[rp_key][:3]
        w_mos = regional_family_weights[rp_key][3] if len(regional_family_weights[rp_key]) >= 4 else 0.0
        for item in obs_list:
            o3 = item["old3_extreme_c"]
            hr = item["highres_extreme_c"]
            ai = item["ai_extreme_c"]
            sh_m = item.get("shadow_extremes_c") or {}
            mos_v = sh_m.get("ncep_nbm_conus") if w_mos > 0.0 else None
            terms = [(o3, w_o3)]
            if hr is not None:
                terms.append((hr, w_hr))
            if ai is not None:
                terms.append((ai, w_ai))
            if mos_v is not None:
                terms.append((float(mos_v), w_mos))
            wt = sum(w for _, w in terms)
            item["forecast_extreme_c"] = round(sum(v * w for v, w in terms) / max(wt, 1e-9), 4)
            c0_r, c1_r = DEFAULT_REGIONAL_DEBIASED_HET_VAR[rp_key]
            approx_im_var = max(0.0, (item["raw_forecast_std_c"] ** 2 - c0_r) / max(c1_r, 1e-6))
            vals = [v for v in (o3, hr, ai, mos_v) if v is not None]
            fv = float(np.var(vals)) if len(vals) >= 2 else 0.0
            item["forecast_std_c"] = round(
                max(0.35, math.sqrt(max(0.05, c0_f + c1_f * approx_im_var + c2_f * min(fv, 9.0)))),
                4,
            )

    return shadow_model_weights, regional_family_weights, regional_family_het_var, dict(warmstart_out)


def build_v4_3_config(
    shadow_model_weights: dict[str, float],
    regional_family_weights: dict[str, list[float]],
    regional_family_het_var: dict[str, list[float]],
) -> dict[str, Any]:
    return {
        "distribution_mode": "student_t_cdf",
        "student_t_df": 6.0,
        "bias_window_days": 60,
        "bias_half_life_days": 10.0,
        "scale_half_life_days": 21.0,
        "use_regional_nwp_weights": True,
        "use_shadow_phys_ai": True,
        "use_family_variance": True,
        "align_warmstart_bias_basis": True,
        "use_robust_t_bias": True,
        "use_per_family_debias": True,
        "use_per_model_debias": True,
        "use_horizon_sigma_scaling": True,
        "horizon_sigma_ref_hours": 36.0,
        "horizon_sigma_floor": 0.90,
        "ai_ensemble_spread_weight": 0.25,
        "use_premarket_minutely_15": False,
        "use_censored_max": True,
        "use_intraday_nowcast": True,
        "use_v4_1_censored_max": True,
        "use_diurnal_censored_max": True,
        "use_unbiased_intraday_prior": True,
        "use_freshest_premarket_bias": True,
        "align_cloud_cover_to_day": True,
        "mos_anchor_weight": 0.15,
        "mos_sigma_shrink_strength": 0.0,
        "regional_nwp_weights": {k: list(v) for k, v in DEFAULT_REGIONAL_NWP_WEIGHTS.items()},
        "regional_family_weights": regional_family_weights,
        "shadow_model_weights": shadow_model_weights,
        "regional_het_var": {k: list(v) for k, v in DEFAULT_REGIONAL_DEBIASED_HET_VAR.items()},
        "regional_family_het_var": regional_family_het_var,
        "warmstart_bias_path": "data/models/emos_phys_ai_v4_3_warmstart_2026-11-24.json",
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activate", action="store_true", help="Set emos-phys-ai-v4.3 active in DB")
    args = parser.parse_args()

    smw, rfw, rfhv, ws = fit_v4_3_parameters()
    WARMSTART_V4_3_PATH.parent.mkdir(parents=True, exist_ok=True)
    WARMSTART_V4_3_PATH.write_text(json.dumps(ws, indent=2), encoding="utf-8")
    print(f"\nSaved warmstart ({len(ws)} station-polarity series) -> {WARMSTART_V4_3_PATH}")

    cfg = build_v4_3_config(smw, rfw, rfhv)
    now = datetime.now(timezone.utc)
    rec = ModelVersionRecord(
        model_version=MODEL_VERSION_V4_3,
        model_type="emos_student_t",
        description=(
            "Phase P1 EMOS Phys+AI v4.3: clean 1.3-3km Convective HighRes isolation, "
            "per-model EWMA debias, NBP quantile MOS anchor, diurnal-decoupled censored-max, "
            "minutely_15 disabled, horizon_sigma_floor=0.76 (trained <= 2026-11-24)"
        ),
        feature_schema_hash="emos-phys-ai-v4.3-20261205",
        train_start_utc=datetime(2025, 11, 26, 0, 0, tzinfo=timezone.utc),
        train_end_utc=datetime(2026, 11, 24, 23, 59, 59, tzinfo=timezone.utc),
        config_json=cfg,
        is_active=bool(args.activate),
        created_at_utc=now,
    )
    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    try:
        await register_model_version(db, rec, activate=bool(args.activate))
        print(f"Registered {MODEL_VERSION_V4_3} in data/weather_quant.db (is_active={bool(args.activate)})")
    finally:
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
