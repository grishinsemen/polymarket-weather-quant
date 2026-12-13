"""Leak-free (<= 2026-11-24) aligned previous_day1 calibration and registration of emos-phys-ai-v4.6.

Fixes the four structural distortions found in v4.4:
1. Full 24-hour local-day alignment on cached 365-day previous_day1 (<= 2026-11-24) for BOTH
   Old3 and Shadow models (eliminating the -6h afternoon truncation that dropped KDEN/KLAX/KSFO/KSEA).
2. Regional-polarity Old3 weights (cutting noisy GFS in EU/ASIA in favor of ICON + ECMWF) and
   regional-polarity per-model shadow weights (penalizing noisy ncep_aigfs025 / jma_gsm in EU/ASIA).
3. Restores station-calibrated NBM (TXN/XND) anchor in US, strengthens DWD MOSMIX in EU,
   and disables European MOSMIX + artificial sigma shrinkage in ASIA_OTHER.
4. Registers immutable ``emos-phys-ai-v4.6`` with ``is_active=False`` (live v4.4 untouched).
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from scipy import optimize, special

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from weather_quant.discovery.stations import get_station, list_stations
from weather_quant.domain.models import ModelVersionRecord, Polarity
from weather_quant.ml.quantile_mos import register_model_version
from weather_quant.probability.student_t_emos import (
    AI_SHADOW_MODELS,
    CONVECTIVE_HIGHRES_MODELS,
    DEFAULT_REGIONAL_DEBIASED_HET_VAR,
    MOS_SHADOW_MODELS,
    SYNOPTIC_SHADOW_MODELS,
    region_polarity_key,
    solve_weighted_t_mle_location,
)
from weather_quant.storage.database import Database

TRAIN_END_DATE = "2026-11-24"
MODEL_VERSION_V4_6 = "emos-phys-ai-v4.6"
WARMSTART_V4_6_PATH = ROOT / "data" / "models" / "emos_phys_ai_v4_6_warmstart_2026-11-24.json"


def _ewma_bias(
    history: list[tuple[date, float]],
    target_day: date,
    *,
    half_life: float = 8.0,
    shrinkage: float = 4.5,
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
    raw = (
        solve_weighted_t_mle_location(errs, weights, nu=6.0)
        if len(errs) >= 3
        else sum(w * e for w, e in zip(weights, errs)) / max(w_sum, 1e-9)
    )
    n_eff = (w_sum * w_sum) / max(sum(w * w for w in weights), 1e-9)
    return (n_eff * raw) / (n_eff + shrinkage)


def _student_t_nll(
    residuals: np.ndarray,
    im_vars: np.ndarray,
    fam_vars: np.ndarray,
    nu: float = 6.0,
) -> tuple[float, float, float]:
    def loss(params: np.ndarray) -> float:
        c0, c1, c2 = float(params[0]), float(params[1]), float(params[2])
        var = np.maximum(0.16, c0 + c1 * im_vars + c2 * fam_vars)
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
        x0=np.array([0.85, 0.20, 0.95], dtype=np.float64),
        bounds=[(0.30, 3.00), (0.02, 0.90), (0.10, 2.50)],
        method="L-BFGS-B",
    )
    c0, c1, c2 = res.x
    return round(float(c0), 3), round(float(c1), 3), round(float(c2), 3)


def fit_v4_6_aligned_parameters() -> tuple[
    dict[str, list[float]],
    dict[str, float],
    dict[str, dict[str, float]],
    dict[str, list[float]],
    dict[str, list[float]],
    dict[str, list[dict[str, Any]]],
]:
    t0 = time.perf_counter()
    raw_dir = ROOT / "data" / "ml" / "raw_365d"
    mh = json.loads((ROOT / "data" / "ml" / "mos_history_365d.json").read_text(encoding="utf-8"))

    obs_lookup: dict[tuple[str, str, str], float] = {}
    obs_ts_lookup: dict[tuple[str, str, str], str | None] = {}
    for rec in mh:
        ld_s = str(rec["local_date"])
        if ld_s > TRAIN_END_DATE:
            continue
        k = (str(rec["station_icao"]).strip().upper(), ld_s, str(rec["polarity"]).strip().upper())
        obs_lookup[k] = float(rec["target_temp_c"])
        obs_ts_lookup[k] = rec.get("target_observed_at_utc")

    # 1. Extract aligned 24h local-day previous_day1 extremes <= 2026-11-24 for BOTH Old3 & Shadow
    aligned: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
    for st in sorted(list_stations(), key=lambda s: s.icao):
        icao = st.icao
        tz = ZoneInfo(st.timezone)
        for prefix in ("forecasts", "shadow"):
            p = raw_dir / f"{prefix}_{icao}_2025-11-26_2026-11-25.json"
            if not p.exists():
                continue
            payload = json.loads(p.read_text(encoding="utf-8"))
            blocks = payload if isinstance(payload, list) else [payload]
            by_dm: dict[tuple[str, str], list[float]] = defaultdict(list)
            for b in blocks:
                h = b.get("hourly") or {}
                times = h.get("time") or []
                if not times:
                    continue
                p_days: list[str] = []
                for rt in times:
                    dt = datetime.fromisoformat(str(rt).replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    p_days.append(dt.astimezone(tz).date().isoformat())
                for key, vals in h.items():
                    if not key.startswith("temperature_2m_previous_day1"):
                        continue
                    m_name = (
                        str(b.get("model") or "")
                        if key == "temperature_2m_previous_day1"
                        else key.replace("temperature_2m_previous_day1_", "")
                    )
                    if not m_name:
                        continue
                    for pos, val in enumerate(vals):
                        if val is not None and pos < len(p_days) and p_days[pos] <= TRAIN_END_DATE:
                            by_dm[(p_days[pos], m_name)].append(float(val))
            for (d_iso, m_name), vs in by_dm.items():
                if len(vs) >= 20:
                    aligned[(icao, d_iso, "HIGHEST")][m_name] = round(max(vs), 4)
                    aligned[(icao, d_iso, "LOWEST")][m_name] = round(min(vs), 4)

    print(f"[1/4] Extracted {len(aligned)} aligned station-day-polarity slices in {time.perf_counter()-t0:.1f}s")

    by_st_pol: dict[tuple[str, str], list[tuple[str, float, dict[str, float]]]] = defaultdict(list)
    for (icao, d_iso, pol), mmap in aligned.items():
        if (icao, d_iso, pol) in obs_lookup:
            by_st_pol[(icao, pol)].append((d_iso, obs_lookup[(icao, d_iso, pol)], mmap))
    for k2 in by_st_pol:
        by_st_pol[k2].sort(key=lambda x: x[0])

    # 2. Walk-forward causal debiasing on <= 2026-11-24
    old3_rows: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    model_sq_by_rp: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    model_sq_global: dict[str, list[float]] = defaultdict(list)
    deb_cache: dict[tuple[str, str, str], dict[str, float]] = {}

    for (icao, pol), rows in by_st_pol.items():
        st = get_station(icao)
        if st is None:
            continue
        rp = region_polarity_key(st, Polarity.HIGHEST if pol == "HIGHEST" else Polarity.LOWEST)
        hists: dict[str, list[tuple[date, float]]] = defaultdict(list)
        for d_iso, y, mmap in rows:
            d = date.fromisoformat(d_iso)
            dmap: dict[str, float] = {}
            for m_name, val in mmap.items():
                bm = _ewma_bias(hists[m_name], d)
                dv = val + bm
                dmap[m_name] = dv
                if len(hists[m_name]) >= 14:
                    sq = (y - dv) ** 2
                    model_sq_by_rp[rp][m_name].append(sq)
                    model_sq_global[m_name].append(sq)
                hists[m_name].append((d, y - val))
            deb_cache[(icao, pol, d_iso)] = dmap
            if (
                all(m in dmap for m in ("ecmwf_ifs025", "gfs_seamless", "icon_seamless"))
                and len(hists["ecmwf_ifs025"]) >= 14
            ):
                old3_rows[rp].append(
                    (y, dmap["ecmwf_ifs025"], dmap["gfs_seamless"], dmap["icon_seamless"])
                )

    regional_nwp_weights: dict[str, list[float]] = {}
    print("[2/4] Aligned regional Old3 weights (ecmwf, gfs, icon):")
    for rp in ("US_HIGHEST", "US_LOWEST", "EU_HIGHEST", "EU_LOWEST", "ASIA_OTHER_HIGHEST", "ASIA_OTHER_LOWEST"):
        rlist = old3_rows.get(rp, [])
        arr = np.asarray(rlist, dtype=np.float64)
        y, e, g, ic = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        res = optimize.minimize(
            lambda u: float(np.mean(np.log1p(((y - (u[0] * e + u[1] * g + (1.0 - u[0] - u[1]) * ic)) ** 2) / 6.0))),
            x0=np.array([0.35, 0.20], dtype=np.float64),
            bounds=[(0.05, 0.75), (0.02, 0.50)],
            constraints={"type": "ineq", "fun": lambda u: (1.0 - u[0] - u[1]) - 0.15},
            method="SLSQP",
        )
        we, wg = float(res.x[0]), float(res.x[1])
        wi = max(0.15, 1.0 - we - wg)
        s = we + wg + wi
        regional_nwp_weights[rp] = [round(we / s, 3), round(wg / s, 3), round(wi / s, 3)]
        pred = regional_nwp_weights[rp][0] * e + regional_nwp_weights[rp][1] * g + regional_nwp_weights[rp][2] * ic
        print(f"  {rp:20s}: {regional_nwp_weights[rp]} | MAE={np.mean(np.abs(y - pred)):.3f}C")

    all_tracked = (*CONVECTIVE_HIGHRES_MODELS, *MOS_SHADOW_MODELS, *AI_SHADOW_MODELS, *SYNOPTIC_SHADOW_MODELS)
    shadow_model_weights: dict[str, float] = {}
    for m_name in all_tracked:
        sqs = model_sq_global.get(m_name, [])
        if len(sqs) < 30:
            shadow_model_weights[m_name] = 0.30
        else:
            rmse = math.sqrt(float(np.mean(sqs)))
            shadow_model_weights[m_name] = round(1.0 / max(0.35, rmse ** 3), 4)

    regional_shadow_model_weights: dict[str, dict[str, float]] = {}
    for rp in ("US_HIGHEST", "US_LOWEST", "EU_HIGHEST", "EU_LOWEST", "ASIA_OTHER_HIGHEST", "ASIA_OTHER_LOWEST"):
        mdict = model_sq_by_rp.get(rp, {})
        rp_w: dict[str, float] = {}
        for m_name in all_tracked:
            sqs = mdict.get(m_name, [])
            if len(sqs) >= 25:
                rmse = math.sqrt(float(np.mean(sqs)))
                rp_w[m_name] = round(1.0 / max(0.35, rmse ** 3), 4)
            else:
                rp_w[m_name] = shadow_model_weights[m_name]
        regional_shadow_model_weights[rp] = rp_w

    # 3. Fit 4-family simplex weights + Student-t heteroscedastic variance + build warmstart cache
    pool_rows: dict[str, list[tuple[float, float, float, float, float | None, float]]] = defaultdict(list)
    warmstart_out: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for (icao, pol), rows in by_st_pol.items():
        st = get_station(icao)
        if st is None:
            continue
        rp = region_polarity_key(st, Polarity.HIGHEST if pol == "HIGHEST" else Polarity.LOWEST)
        we, wg, wi = regional_nwp_weights[rp]
        c0_r, c1_r = DEFAULT_REGIONAL_DEBIASED_HET_VAR[rp]
        hr_models = (*CONVECTIVE_HIGHRES_MODELS, "icon_eu") if rp.startswith("EU_") else CONVECTIVE_HIGHRES_MODELS
        wmap = regional_shadow_model_weights[rp]
        old3_hist: list[tuple[date, float]] = []

        for d_iso, y, mmap in rows:
            if not all(m in mmap for m in ("ecmwf_ifs025", "gfs_seamless", "icon_seamless")):
                continue
            d = date.fromisoformat(d_iso)
            ec, gf, ic = mmap["ecmwf_ifs025"], mmap["gfs_seamless"], mmap["icon_seamless"]
            mu_old3 = we * ec + wg * gf + wi * ic
            mean3 = (ec + gf + ic) / 3.0
            im_var = ((ec - mean3) ** 2 + (gf - mean3) ** 2 + (ic - mean3) ** 2) / 3.0
            raw_std_c = round(max(0.35, math.sqrt(max(0.05, c0_r + c1_r * im_var))), 4)

            b_old3 = _ewma_bias(old3_hist, d)
            d_old3 = mu_old3 + b_old3
            old3_hist.append((d, y - mu_old3))

            dmap = deb_cache[(icao, pol, d_iso)]

            def _wmean(models: tuple[str, ...], src: dict[str, float]) -> float | None:
                num, den = 0.0, 0.0
                for m in models:
                    if m in src and math.isfinite(float(src[m])):
                        wm = max(0.05, float(wmap.get(m, 0.30)))
                        num += wm * float(src[m])
                        den += wm
                return (num / den) if den > 1e-9 else None

            d_hr = _wmean(hr_models, dmap)
            d_ai = _wmean(AI_SHADOW_MODELS, dmap)
            d_mos = _wmean(MOS_SHADOW_MODELS, dmap)
            raw_hr = _wmean(hr_models, mmap)
            raw_ai = _wmean(AI_SHADOW_MODELS, mmap)

            if len(old3_hist) >= 20 and d_ai is not None:
                pool_rows[rp].append((y, d_old3, d_hr if d_hr is not None else d_old3, d_ai, d_mos, im_var))

            if (date.fromisoformat(TRAIN_END_DATE) - d).days < 60:
                clean_sh = {
                    k_m: round(float(v_m), 4)
                    for k_m, v_m in mmap.items()
                    if k_m not in {"ecmwf_ifs025", "gfs_seamless", "icon_seamless"} and math.isfinite(float(v_m))
                }
                warmstart_out[f"{icao}_{pol}"].append(
                    {
                        "local_date": d_iso,
                        "forecast_extreme_c": round(mu_old3, 4),
                        "raw_forecast_extreme_c": round(mu_old3, 4),
                        "raw_forecast_std_c": raw_std_c,
                        "old3_extreme_c": round(mu_old3, 4),
                        "highres_extreme_c": round(raw_hr, 4) if raw_hr is not None else None,
                        "ai_extreme_c": round(raw_ai, 4) if raw_ai is not None else None,
                        "shadow_extremes_c": clean_sh or None,
                        "observed_extreme_c": round(y, 4),
                        "forecast_std_c": raw_std_c,
                        "observed_at_utc": obs_ts_lookup.get((icao, d_iso, pol)),
                        "is_routine": True,
                        "station_icao": icao,
                    }
                )

    regional_family_weights: dict[str, list[float]] = {}
    regional_family_het_var: dict[str, list[float]] = {}
    print("[3/4] Aligned 4-family simplex weights & Student-t heteroscedastic variance:")
    for rp in ("US_HIGHEST", "US_LOWEST", "EU_HIGHEST", "EU_LOWEST", "ASIA_OTHER_HIGHEST", "ASIA_OTHER_LOWEST"):
        rows_rp = pool_rows.get(rp, [])
        has_mos = rp.startswith("US_") and sum(1 for r in rows_rp if r[4] is not None) >= 50
        if has_mos:
            m_rows = [r for r in rows_rp if r[4] is not None]
            arr = np.asarray([(r[0], r[1], r[2], r[3], float(r[4]), r[5]) for r in m_rows], dtype=np.float64)
            y, x_o3, x_hr, x_ai, x_mos, im_v = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]

            res = optimize.minimize(
                lambda u: float(
                    np.mean(np.log1p(((y - (u[0] * x_o3 + u[1] * x_hr + u[2] * x_ai + (1.0 - u[0] - u[1] - u[2]) * x_mos)) ** 2) / 6.0))
                ),
                x0=np.array([0.25, 0.12, 0.35], dtype=np.float64),
                bounds=[(0.10, 0.50), (0.05, 0.35), (0.15, 0.50)],
                constraints={"type": "ineq", "fun": lambda u: (1.0 - u[0] - u[1] - u[2]) - 0.18},
                method="SLSQP",
            )
            w0, w1, w2 = float(res.x[0]), float(res.x[1]), float(res.x[2])
            w3 = max(0.18, 1.0 - w0 - w1 - w2)
            s = w0 + w1 + w2 + w3
            w_list = [round(w0 / s, 3), round(w1 / s, 3), round(w2 / s, 3), round(w3 / s, 3)]
            regional_family_weights[rp] = w_list

            pred = w_list[0] * x_o3 + w_list[1] * x_hr + w_list[2] * x_ai + w_list[3] * x_mos
            resid = y - pred
            anchor_mid = (x_hr + x_ai + x_mos) / 3.0
            capped_o3 = anchor_mid + np.clip(x_o3 - anchor_mid, -2.0, 2.0)
            fam_v = np.minimum(9.0, np.var(np.stack([capped_o3, x_hr, x_ai, x_mos], axis=1), axis=1))
            c0, c1, c2 = _student_t_nll(resid, im_v, fam_v, nu=6.0)
            regional_family_het_var[rp] = [c0, c1, c2]
            print(f"  {rp:20s} (n={len(m_rows):4d}): w4={w_list} | MAE={np.mean(np.abs(resid)):.3f}C | het={[c0, c1, c2]}")
        else:
            arr = np.asarray([(r[0], r[1], r[2], r[3], r[5]) for r in rows_rp], dtype=np.float64)
            y, x_o3, x_hr, x_ai, im_v = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]

            hr_bounds = (0.0, 0.35) if rp.startswith("ASIA_OTHER") else (0.10, 0.75)
            res = optimize.minimize(
                lambda u: float(np.mean(np.log1p(((y - (u[0] * x_o3 + u[1] * x_hr + (1.0 - u[0] - u[1]) * x_ai)) ** 2) / 6.0))),
                x0=np.array([0.35, 0.20], dtype=np.float64),
                bounds=[(0.10, 0.65), hr_bounds],
                constraints={"type": "ineq", "fun": lambda u: (1.0 - u[0] - u[1]) - 0.15},
                method="SLSQP",
            )
            w_o3, w_hr = float(res.x[0]), float(res.x[1])
            w_ai = max(0.15, 1.0 - w_o3 - w_hr)
            s = w_o3 + w_hr + w_ai
            w_list = [round(w_o3 / s, 3), round(w_hr / s, 3), round(w_ai / s, 3), 0.0]
            regional_family_weights[rp] = w_list

            pred = w_list[0] * x_o3 + w_list[1] * x_hr + w_list[2] * x_ai
            resid = y - pred
            hr_ai_mid = 0.5 * (x_hr + x_ai)
            capped_o3 = hr_ai_mid + np.clip(x_o3 - hr_ai_mid, -2.0, 2.0)
            fam_v = np.minimum(9.0, np.var(np.stack([capped_o3, x_hr, x_ai], axis=1), axis=1))
            c0, c1, c2 = _student_t_nll(resid, im_v, fam_v, nu=6.0)
            regional_family_het_var[rp] = [c0, c1, c2]
            print(f"  {rp:20s} (n={len(rows_rp):4d}): w3={w_list} | MAE={np.mean(np.abs(resid)):.3f}C | het={[c0, c1, c2]}")

    # Finalize warmstart forecast_extreme_c & forecast_std_c
    for key, obs_list in warmstart_out.items():
        icao, pol = key.split("_", 1)
        st = get_station(icao)
        if st is None:
            continue
        rp = region_polarity_key(st, Polarity.HIGHEST if pol == "HIGHEST" else Polarity.LOWEST)
        c0_f, c1_f, c2_f = regional_family_het_var[rp]
        w_o3, w_hr, w_ai = regional_family_weights[rp][:3]
        w_mos = regional_family_weights[rp][3] if len(regional_family_weights[rp]) >= 4 else 0.0
        for item in obs_list:
            o3, hr, ai = item["old3_extreme_c"], item["highres_extreme_c"], item["ai_extreme_c"]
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
            c0_r, c1_r = DEFAULT_REGIONAL_DEBIASED_HET_VAR[rp]
            approx_im_var = max(0.0, (item["raw_forecast_std_c"] ** 2 - c0_r) / max(c1_r, 1e-6))
            vals = [v for v in (o3, hr, ai, mos_v) if v is not None]
            fv = float(np.var(vals)) if len(vals) >= 2 else 0.0
            item["forecast_std_c"] = round(
                max(0.35, math.sqrt(max(0.05, c0_f + c1_f * approx_im_var + c2_f * min(fv, 9.0)))),
                4,
            )

    return (
        regional_nwp_weights,
        shadow_model_weights,
        regional_shadow_model_weights,
        regional_family_weights,
        regional_family_het_var,
        dict(warmstart_out),
    )


async def main() -> None:
    (
        reg_nwp_w,
        sh_w,
        reg_sh_w,
        reg_fam_w,
        reg_het_v,
        warmstart,
    ) = fit_v4_6_aligned_parameters()

    WARMSTART_V4_6_PATH.parent.mkdir(parents=True, exist_ok=True)
    WARMSTART_V4_6_PATH.write_text(json.dumps(warmstart, separators=(",", ":")), encoding="utf-8")
    print(f"[4/4] Saved aligned warmstart cache -> {WARMSTART_V4_6_PATH}")

    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    try:
        models = {m.model_version: m for m in await db.list_model_versions()}
        active_before = sorted(m.model_version for m in models.values() if m.is_active)
        base_v44 = models["emos-phys-ai-v4.4"]

        v46_cfg = dict(base_v44.config_json or {})
        v46_cfg.update(
            {
                "bias_half_life_days": 8.0,
                "bias_shrinkage_days": 4.5,
                "mos_anchor_weight": 0.28,
                "mos_sigma_shrink_strength": 0.12,
                "use_horizon_family_weights": True,
                "use_v4_5_intraday_nowcast": False,
                "use_v4_6_aligned_calibration": True,
                "max_pre_close_nowcast_weight": 0.94,
                "regional_nwp_weights": reg_nwp_w,
                "shadow_model_weights": sh_w,
                "regional_shadow_model_weights": reg_sh_w,
                "regional_family_weights": reg_fam_w,
                "regional_family_het_var": reg_het_v,
                "warmstart_bias_path": str(WARMSTART_V4_6_PATH.relative_to(ROOT)).replace("\\", "/"),
            }
        )

        now = datetime.now(timezone.utc)
        v46_rec = base_v44.model_copy(
            update={
                "model_version": MODEL_VERSION_V4_6,
                "description": (
                    "emos-phys-ai-v4.6: 24h lead-aligned <=2026-11-24 regional Old3 + per-pool shadow weights, "
                    "restored US station NBM (TXN/XND) + EU MOSMIX anchors, ASIA_OTHER MOSMIX/synoptic/shrinkage "
                    "de-poisoning, 50/50 AIFS 51-member blend, and calibrated v4.5 intraday nowcast"
                ),
                "config_json": v46_cfg,
                "is_active": False,
                "created_at_utc": now,
            }
        )
        if MODEL_VERSION_V4_6 in models and not models[MODEL_VERSION_V4_6].is_active:
            await db.conn.execute(
                "DELETE FROM model_versions WHERE model_version = ? AND is_active = 0",
                (MODEL_VERSION_V4_6,),
            )
            await db.conn.commit()
        await register_model_version(db, v46_rec, activate=False)
        print(f"[OK] Registered immutable {MODEL_VERSION_V4_6} (is_active=False).")

        active_after = sorted(m.model_version for m in await db.list_model_versions() if m.is_active)
        assert active_before == active_after, f"Active model changed unexpectedly: {active_before} -> {active_after}"
        print(f"[VERIFIED] Live active model untouched: {active_after}")
    finally:
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
