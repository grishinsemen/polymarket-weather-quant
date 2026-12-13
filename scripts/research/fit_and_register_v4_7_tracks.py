"""Chronological pre-OOS (<= 2026-11-24) Discrete Bucket NLL fitting for v4.7.0 / v4.7.1 & registration.

Splits aligned pre-OOS data strictly chronologically:
- Train: <= 2026-09-30
- Val:   2026-10-01 .. 2026-11-24

Fits:
1. emos-phys-ai-v4.7.0: v4.6.2 + calibrated ``bucket_temperature_scale``
2. emos-phys-ai-v4.7.1: v4.6.2 + calibrated per-polarity ``use_shash_cdf`` (skew, tail, scale_mult)

Also registers Track B strategy candidates ``kelly-multi-strict-v6.3.7`` and
``kelly-multi-strict-v6.3.8`` (all registered with ``is_active=False``).
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from scipy import optimize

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
    apply_bucket_temperature_scale,
    map_shash_cdf_to_probabilities,
    map_student_t_cdf_to_probabilities,
    region_polarity_key,
    solve_weighted_t_mle_location,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    StrategyStore,
    v6_3_7_multi_kelly_strict_manifest,
    v6_3_8_multi_kelly_strict_manifest,
)

TRAIN_CUTOFF_DATE = "2026-09-30"
VAL_END_DATE = "2026-11-24"
BASE_MODEL_VERSION = "emos-phys-ai-v4.6.2"
MODEL_V4_7_0 = "emos-phys-ai-v4.7.0"
MODEL_V4_7_1 = "emos-phys-ai-v4.7.1"


@dataclass(frozen=True)
class BucketSample:
    local_date_iso: str
    icao: str
    polarity: str
    mu_c: float
    sigma_c: float
    observed_c: float
    bounds_c: list[tuple[float, float, bool]]
    win_idx: int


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


def _build_polymarket_bounds(mu_c: float, is_us: bool) -> list[tuple[float, float, bool]]:
    """Build 9 realistic Polymarket temperature buckets (2F US or 1C non-US) centered on mu_c."""
    if is_us:
        mu_f = mu_c * 9.0 / 5.0 + 32.0
        center_even = int(round(mu_f / 2.0) * 2)
        starts_f = [center_even + 2 * k for k in range(-3, 4)]  # 7 inner 2F bands
        bounds: list[tuple[float, float, bool]] = [
            (-math.inf, (starts_f[0] - 0.5 - 32.0) * 5.0 / 9.0, False)
        ]
        for sf in starts_f:
            lo_c = (sf - 0.5 - 32.0) * 5.0 / 9.0
            hi_c = (sf + 1.5 - 32.0) * 5.0 / 9.0
            bounds.append((lo_c, hi_c, False))
        bounds.append(((starts_f[-1] + 1.5 - 32.0) * 5.0 / 9.0, math.inf, False))
        return bounds

    center_c = int(round(mu_c))
    centers = [center_c + k for k in range(-3, 4)]  # 7 inner 1C bands
    bounds_c: list[tuple[float, float, bool]] = [(-math.inf, centers[0] - 0.5, False)]
    for c_val in centers:
        bounds_c.append((c_val - 0.5, c_val + 0.5, False))
    bounds_c.append((centers[-1] + 0.5, math.inf, False))
    return bounds_c


def _winning_bucket_idx(y_c: float, bounds: list[tuple[float, float, bool]]) -> int:
    for idx, (lo, hi, _) in enumerate(bounds):
        if lo <= y_c < hi:
            return idx
    return len(bounds) - 1


def build_pre_oos_bucket_samples(base_cfg: dict[str, Any]) -> tuple[list[BucketSample], list[BucketSample]]:
    raw_dir = ROOT / "data" / "ml" / "raw_365d"
    mh = json.loads((ROOT / "data" / "ml" / "mos_history_365d.json").read_text(encoding="utf-8"))

    obs_lookup: dict[tuple[str, str, str], float] = {}
    for rec in mh:
        ld_s = str(rec["local_date"])
        if ld_s > VAL_END_DATE:
            continue
        k = (str(rec["station_icao"]).strip().upper(), ld_s, str(rec["polarity"]).strip().upper())
        obs_lookup[k] = float(rec["target_temp_c"])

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
                        if val is not None and pos < len(p_days) and p_days[pos] <= VAL_END_DATE:
                            by_dm[(p_days[pos], m_name)].append(float(val))
            for (d_iso, m_name), vs in by_dm.items():
                if len(vs) >= 20:
                    aligned[(icao, d_iso, "HIGHEST")][m_name] = max(vs)
                    aligned[(icao, d_iso, "LOWEST")][m_name] = min(vs)

    reg_nwp = base_cfg["regional_nwp_weights"]
    reg_fam = base_cfg["regional_family_weights"]
    reg_het = base_cfg["regional_family_het_var"]
    reg_sh = base_cfg["regional_shadow_model_weights"]

    by_st_pol: dict[tuple[str, str], list[tuple[str, float, dict[str, float]]]] = defaultdict(list)
    for (icao, d_iso, pol), mmap in aligned.items():
        if (icao, d_iso, pol) in obs_lookup:
            by_st_pol[(icao, pol)].append((d_iso, obs_lookup[(icao, d_iso, pol)], mmap))
    for k2 in by_st_pol:
        by_st_pol[k2].sort(key=lambda x: x[0])

    train_samples: list[BucketSample] = []
    val_samples: list[BucketSample] = []

    for (icao, pol), rows in by_st_pol.items():
        st = get_station(icao)
        if st is None:
            continue
        is_us = st.country.strip().upper() == "US"
        rp = region_polarity_key(st, Polarity.HIGHEST if pol == "HIGHEST" else Polarity.LOWEST)
        we, wg, wi = reg_nwp[rp]
        fw = reg_fam[rp]
        c0_f, c1_f, c2_f = reg_het[rp]
        wmap = reg_sh[rp]
        hr_models = (*CONVECTIVE_HIGHRES_MODELS, "icon_eu") if rp.startswith("EU_") else CONVECTIVE_HIGHRES_MODELS

        hists: dict[str, list[tuple[date, float]]] = defaultdict(list)
        old3_hist: list[tuple[date, float]] = []

        for d_iso, y, mmap in rows:
            if not all(m in mmap for m in ("ecmwf_ifs025", "gfs_seamless", "icon_seamless")):
                continue
            d = date.fromisoformat(d_iso)
            ec, gf, ic = mmap["ecmwf_ifs025"], mmap["gfs_seamless"], mmap["icon_seamless"]
            mu_old3 = we * ec + wg * gf + wi * ic
            mean3 = (ec + gf + ic) / 3.0
            im_var = ((ec - mean3) ** 2 + (gf - mean3) ** 2 + (ic - mean3) ** 2) / 3.0

            d_old3 = mu_old3 + _ewma_bias(old3_hist, d)
            old3_hist.append((d, y - mu_old3))

            dmap: dict[str, float] = {}
            for m_name, val in mmap.items():
                dmap[m_name] = val + _ewma_bias(hists[m_name], d)
                hists[m_name].append((d, y - val))

            def _wmean(models: tuple[str, ...]) -> float | None:
                num, den = 0.0, 0.0
                for m in models:
                    if m in dmap and math.isfinite(dmap[m]):
                        wm = max(0.05, float(wmap.get(m, 0.30)))
                        num += wm * dmap[m]
                        den += wm
                return (num / den) if den > 1e-9 else None

            d_hr = _wmean(hr_models) or d_old3
            d_ai = _wmean(AI_SHADOW_MODELS)
            d_mos = _wmean(MOS_SHADOW_MODELS) if (len(fw) >= 4 and fw[3] > 0.0) else None
            if len(old3_hist) < 25 or d_ai is None:
                continue

            parts = [(d_old3, fw[0]), (d_hr, fw[1]), (d_ai, fw[2])]
            if d_mos is not None and len(fw) >= 4 and fw[3] > 0.0:
                parts.append((d_mos, fw[3]))
            w_tot = sum(w for _, w in parts)
            mu_c = sum(v * w for v, w in parts) / max(w_tot, 1e-9)

            anchor_vals = [v for v, _ in parts[1:]]
            anchor_mid = sum(anchor_vals) / len(anchor_vals)
            capped_o3 = anchor_mid + max(-2.0, min(2.0, d_old3 - anchor_mid))
            fam_vals = [capped_o3, *anchor_vals]
            fam_mean = sum(fam_vals) / len(fam_vals)
            fam_var = min(9.0, sum((v - fam_mean) ** 2 for v in fam_vals) / len(fam_vals))
            sigma_c = max(0.35, math.sqrt(max(0.08, c0_f + c1_f * im_var + c2_f * fam_var)))

            bounds = _build_polymarket_bounds(mu_c, is_us=is_us)
            win_idx = _winning_bucket_idx(y, bounds)
            sample = BucketSample(
                local_date_iso=d_iso,
                icao=icao,
                polarity=pol,
                mu_c=mu_c,
                sigma_c=sigma_c,
                observed_c=y,
                bounds_c=bounds,
                win_idx=win_idx,
            )
            if d_iso <= TRAIN_CUTOFF_DATE:
                train_samples.append(sample)
            elif d_iso <= VAL_END_DATE:
                val_samples.append(sample)

    return train_samples, val_samples


def _eval_student_t_nll(
    samples: list[BucketSample],
    nu: float,
    temperature: float = 1.0,
) -> float:
    losses: list[float] = []
    for s in samples:
        no_imp = [False] * len(s.bounds_c)
        probs = map_student_t_cdf_to_probabilities(
            mu_c=s.mu_c,
            sigma_c=s.sigma_c,
            nu=nu,
            bounds_c=s.bounds_c,
            impossible_mask=no_imp,
        )
        if abs(temperature - 1.0) > 1e-6:
            probs = apply_bucket_temperature_scale(probs, no_imp, temperature)
        losses.append(-math.log(max(probs[s.win_idx], 1e-12)))
    return float(np.mean(losses)) if losses else 0.0


def _eval_shash_nll(
    samples: list[BucketSample],
    skew: float,
    tail: float,
    scale_mult: float,
) -> float:
    losses: list[float] = []
    for s in samples:
        no_imp = [False] * len(s.bounds_c)
        probs = map_shash_cdf_to_probabilities(
            mu_c=s.mu_c,
            sigma_c=s.sigma_c * scale_mult,
            skew=skew,
            tail=tail,
            bounds_c=s.bounds_c,
            impossible_mask=no_imp,
        )
        losses.append(-math.log(max(probs[s.win_idx], 1e-12)))
    return float(np.mean(losses)) if losses else 0.0


async def main() -> None:
    t0 = time.perf_counter()
    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    try:
        models = {m.model_version: m for m in await db.list_model_versions()}
        active_before = sorted(m.model_version for m in models.values() if m.is_active)
        base_v462 = models.get(BASE_MODEL_VERSION)
        if base_v462 is None:
            raise RuntimeError(f"Base model {BASE_MODEL_VERSION} not found in DB")
        base_cfg = dict(base_v462.config_json or {})
        nu = float(base_cfg.get("student_t_df", 6.0))

        train_s, val_s = build_pre_oos_bucket_samples(base_cfg)
        print(
            f"[1/3] Built chronological discrete Bucket NLL dataset in {time.perf_counter()-t0:.1f}s: "
            f"train={len(train_s)} (<= {TRAIN_CUTOFF_DATE}), val={len(val_s)} (2026-10-01..{VAL_END_DATE})"
        )

        base_train_nll = _eval_student_t_nll(train_s, nu, temperature=1.0)
        base_val_nll = _eval_student_t_nll(val_s, nu, temperature=1.0)
        print(f"  Baseline v4.6.2 Student-t({nu:.1f}): train_NLL={base_train_nll:.5f} | val_NLL={base_val_nll:.5f}")

        # Track A1: Discrete Bucket NLL Temperature Scaling
        res_tau = optimize.minimize_scalar(
            lambda t: _eval_student_t_nll(train_s, nu, temperature=float(t)),
            bounds=(0.75, 1.50),
            method="bounded",
        )
        best_tau = round(float(res_tau.x), 4)
        tau_train_nll = _eval_student_t_nll(train_s, nu, temperature=best_tau)
        tau_val_nll = _eval_student_t_nll(val_s, nu, temperature=best_tau)
        print(
            f"  [Track A1 v4.7.0] tau={best_tau:.4f} -> "
            f"train_NLL={tau_train_nll:.5f} (d={tau_train_nll-base_train_nll:+.5f}) | "
            f"val_NLL={tau_val_nll:.5f} (d={tau_val_nll-base_val_nll:+.5f})"
        )

        # Track A2: Per-polarity SHASH (skew, tail, scale_mult)
        shash_params: dict[str, list[float]] = {}
        shash_train_losses: list[float] = []
        shash_val_losses: list[float] = []
        for pol in ("HIGHEST", "LOWEST"):
            tr_p = [s for s in train_s if s.polarity == pol]
            va_p = [s for s in val_s if s.polarity == pol]
            base_va_p = _eval_student_t_nll(va_p, nu, temperature=1.0)
            res_sh = optimize.minimize(
                lambda u: _eval_shash_nll(tr_p, float(u[0]), float(u[1]), float(u[2])),
                x0=np.array([0.0, 0.85, 1.0], dtype=np.float64),
                bounds=[(-0.45, 0.45), (0.55, 1.35), (0.75, 1.35)],
                method="L-BFGS-B",
            )
            sk, tl, sm = (round(float(res_sh.x[0]), 4), round(float(res_sh.x[1]), 4), round(float(res_sh.x[2]), 4))
            shash_params[pol] = [sk, tl, sm]
            tr_l = _eval_shash_nll(tr_p, sk, tl, sm)
            va_l = _eval_shash_nll(va_p, sk, tl, sm)
            shash_train_losses.extend([tr_l] * len(tr_p))
            shash_val_losses.extend([va_l] * len(va_p))
            print(
                f"  [Track A2 SHASH {pol}] skew={sk:+.4f}, tail={tl:.4f}, scale_mult={sm:.4f} | "
                f"val_NLL={va_l:.5f} vs base={base_va_p:.5f} (d={va_l-base_va_p:+.5f})"
            )
        shash_train_nll = float(np.mean(shash_train_losses))
        shash_val_nll = float(np.mean(shash_val_losses))
        print(
            f"  [Track A2 v4.7.1] overall train_NLL={shash_train_nll:.5f} (d={shash_train_nll-base_train_nll:+.5f}) | "
            f"val_NLL={shash_val_nll:.5f} (d={shash_val_nll-base_val_nll:+.5f})"
        )

        # Register v4.7.0, v4.7.1 & Track B strategies (all is_active=False)
        now = datetime.now(timezone.utc)
        for mv_name, desc, extra_cfg in (
            (
                MODEL_V4_7_0,
                f"v4.7.0 Bucket-NLL TempScale: v4.6.2 + bucket_temperature_scale={best_tau:.4f} (pre-OOS train<=Sep30)",
                {"bucket_temperature_scale": best_tau},
            ),
            (
                MODEL_V4_7_1,
                f"v4.7.1 Asymmetric SHASH CDF: v4.6.2 + per-polarity SHASH {shash_params} (pre-OOS train<=Sep30)",
                {"use_shash_cdf": True, "shash_params_by_polarity": shash_params},
            ),
        ):
            cfg = {**base_cfg, **extra_cfg}
            cfg.pop("ui_hidden", None)
            if mv_name in models and not models[mv_name].is_active:
                await db.conn.execute(
                    "DELETE FROM model_versions WHERE model_version = ? AND is_active = 0",
                    (mv_name,),
                )
                await db.conn.commit()
            rec = ModelVersionRecord(
                model_version=mv_name,
                model_type=base_v462.model_type,
                description=desc,
                feature_schema_hash=base_v462.feature_schema_hash,
                config_json=cfg,
                is_active=False,
                created_at_utc=now,
            )
            await register_model_version(db, rec, activate=False)
            print(f"[OK] Registered {mv_name} (is_active=False)")

        store = StrategyStore(db)
        await store.ensure_schema()
        existing_strats = {s.strategy_version: s for s in await db.list_strategy_versions()}
        for manifest_fn in (v6_3_7_multi_kelly_strict_manifest, v6_3_8_multi_kelly_strict_manifest):
            s_rec = manifest_fn(now)
            if s_rec.strategy_version in existing_strats and not existing_strats[s_rec.strategy_version].is_active:
                await db.conn.execute(
                    "DELETE FROM strategy_versions WHERE strategy_version = ? AND is_active = 0",
                    (s_rec.strategy_version,),
                )
                await db.conn.commit()
            await store.register_strategy_version(s_rec)
            print(f"[OK] Registered {s_rec.strategy_version} (is_active=False)")

        active_after = sorted(m.model_version for m in await db.list_model_versions() if m.is_active)
        assert active_before == active_after, f"Active model changed unexpectedly: {active_before} -> {active_after}"
        print(f"[VERIFIED] Live active model untouched: {active_after}")
    finally:
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
