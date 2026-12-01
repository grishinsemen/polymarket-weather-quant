"""Strictly walk-forward 365-day benchmark for emos-phys-ai-v4 (<= 2026-11-24 OOS quarantine).

Evaluates:
  1. Component-by-component deterministic accuracy (Bias, MAE, RMSE) across Old-3 NWP,
     AI models (ecmwf_aifs025_single, ncep_aigfs025), and Regional High-Res physics
     (HRRR, NBM, UKMO 2km, ICON-D2/EU, AROME/ARPEGE, KNMI, JMA MSM, KMA GDPS, GEM).
  2. Strictly chronological walk-forward probabilistic ablation on Polymarket 1C / 2F buckets:
       - B0_v2_baseline      : regional weighted Old-3 + EWMA-14 bias + Student-t MLE (nu=7)
       - V4a_plus_ai         : Old-3 + AI (AIFS/AIGFS) walk-forward blend, nu=7
       - V4b_plus_highres    : Old-3 + Regional High-Res walk-forward blend, nu=7
       - V4c_phys_ai_mean    : Two-family blend Phys (Old-3 + High-Res) + AI, nu=7
       - V4d_disagree_*      : V4c + heteroscedastic |mu_phys - mu_AI|^2 tail calibration sweep
                               over c0 in (1.0, 1.1, 1.2), lambda in (0.0, 0.5, 1.0, 1.5), nu in (5, 6, 7)

Strictly rejects samples with local_date > --max-date (default 2026-11-24) so live Parquet remains OOS.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import optimize, special, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from weather_quant.discovery.stations import get_station
from weather_quant.domain.models import Bucket, Polarity, Station
from weather_quant.probability.calibration import build_synthetic_degree_buckets, resolve_bucket_index
from weather_quant.probability.engine import (
    DEFAULT_BIAS_SHRINKAGE_DAYS,
    DEFAULT_SPREAD_INFLATION,
    Z_P90,
    bucket_effective_bounds_c,
    round_half_away,
    to_event_unit,
)
from weather_quant.probability.student_t_emos import region_of_station, solve_weighted_t_mle_location
from weather_quant.replay.metrics import compute_rps

_EPS = 1e-9
_PROB_CLIP_LL = 1e-4
_CDF_FLOOR = 1e-6
_CRPS_U_101 = (np.arange(1, 102, dtype=np.float64) - 0.5) / 101.0
_T_PPF_GRID_101 = {float(nu): stats.t.ppf(_CRPS_U_101, df=float(nu)) for nu in (5, 6, 7, 10)}
_T_Q90 = {float(nu): float(stats.t.ppf(0.90, df=float(nu))) for nu in (5, 6, 7, 10)}
_CRPS_Z_STD_101 = {
    nu: float(0.5 * np.mean(np.abs(g[:, None] - g[None, :])))
    for nu, g in _T_PPF_GRID_101.items()
}

AI_MODELS: tuple[str, ...] = ("ecmwf_aifs025_single", "ncep_aigfs025")
HIGHRES_MODELS: tuple[str, ...] = (
    "gfs_hrrr",
    "ncep_nbm_conus",
    "gem_hrdps_continental",
    "ukmo_uk_deterministic_2km",
    "icon_d2",
    "icon_eu",
    "meteofrance_arome_france",
    "meteofrance_arpege_europe",
    "knmi_harmonie_arome_europe",
    "jma_msm",
    "kma_gdps",
    "jma_gsm",
    "ukmo_global_deterministic_10km",
    "meteofrance_arpege_world",
    "gem_global",
)


def _season_of(d: date) -> str:
    if d.month in (12, 1, 2):
        return "DJF"
    if d.month in (3, 4, 5):
        return "MAM"
    if d.month in (6, 7, 8):
        return "JJA"
    return "SON"


def _build_polymarket_buckets(station: Station, center_c: float, event_id: str) -> list[Bucket]:
    if station.country.strip().upper() != "US":
        return build_synthetic_degree_buckets(round_half_away(center_c), event_id=event_id, half_width=5)
    center_f = round_half_away(to_event_unit(center_c, "F"))
    if center_f % 2 != 0:
        center_f += 1
    low_edge = center_f - 10
    high_edge = center_f + 10
    buckets: list[Bucket] = [
        Bucket(
            bucket_id=f"{event_id}-b0",
            market_id=f"{event_id}-m0",
            token_id=f"{event_id}-t0",
            label=f"{low_edge}°F or below",
            lower_bound=None,
            upper_bound=float(low_edge),
            unit="F",
            outcome_index=0,
        )
    ]
    idx = 1
    for deg in range(low_edge + 2, high_edge, 2):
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
            label=f"{high_edge - 1}°F or higher",
            lower_bound=float(high_edge - 1),
            upper_bound=None,
            unit="F",
            outcome_index=idx,
        )
    )
    return buckets


def _cdf_probs_student_t(
    mu_c: float,
    sigma_c: float,
    nu: float,
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
) -> list[float]:
    eff_sigma = max(0.20, sigma_c)
    scale = eff_sigma * math.sqrt((nu - 2.0) / nu) if nu > 2.0 else eff_sigma
    c_lo = np.where(np.isfinite(bounds_lo), special.stdtr(nu, (bounds_lo - mu_c) / scale), 0.0)
    c_hi = np.where(np.isfinite(bounds_hi), special.stdtr(nu, (bounds_hi - mu_c) / scale), 1.0)
    raw = np.maximum(_CDF_FLOOR, c_hi - c_lo)
    return (raw / float(np.sum(raw))).tolist()


def _crps_student_t(y: float, mu: float, sigma: float, nu: float) -> float:
    s = max(0.20, sigma)
    scale = s * math.sqrt((nu - 2.0) / nu) if nu > 2.0 else s
    qs = mu + scale * _T_PPF_GRID_101[float(nu)]
    return float(np.mean(np.abs(qs - y))) - scale * _CRPS_Z_STD_101[float(nu)]


def _solve_weighted_t_mle_scale(residuals: Sequence[float], weights: Sequence[float], nu: float) -> float | None:
    if len(residuals) < 3 or nu <= 2.0:
        return None
    w_tot = sum(weights)
    if w_tot <= _EPS:
        return None
    z2 = np.asarray([r * r for r in residuals], dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    s2 = max(0.04, float(np.sum(w * z2) / w_tot))
    for _ in range(18):
        denom = nu + z2 / max(s2, 1e-6)
        u = (nu + 1.0) / denom
        s2_new = max(0.04, float(np.sum(w * u * z2) / w_tot))
        if abs(s2_new - s2) <= 1e-6 * s2:
            s2 = s2_new
            break
        s2 = s2_new
    var_mult = nu / (nu - 2.0)
    return math.sqrt(s2 * var_mult)


def _compute_global_prior_bias(
    global_hist: Sequence[tuple[date, float]],
    current_date: date,
    window_days: int = 60,
) -> float:
    errs: list[float] = []
    for d, err in reversed(global_hist):
        age = (current_date - d).days
        if age > window_days:
            break
        if age > 0:
            errs.append(err)
    n_g = len(errs)
    if n_g < 5:
        return 0.0
    errs.sort()
    mid = n_g // 2
    med = errs[mid] if n_g % 2 == 1 else 0.5 * (errs[mid - 1] + errs[mid])
    return (n_g / (n_g + 10.0)) * med


def _compute_station_ewma_bias(
    station_hist: Sequence[tuple[date, float]],
    prior_bias_c: float,
    current_date: date,
    *,
    window_days: int = 60,
    half_life_days: float = 14.0,
    shrinkage_days: float = DEFAULT_BIAS_SHRINKAGE_DAYS,
) -> float:
    valid: list[tuple[date, float]] = []
    for d, err in reversed(station_hist):
        age = (current_date - d).days
        if age > window_days:
            break
        if age > 0:
            valid.append((d, err))
    if not valid:
        return prior_bias_c
    weights = [0.5 ** (((current_date - d).days - 1) / half_life_days) for d, _ in valid]
    w_sum = sum(weights)
    n_eff = (w_sum * w_sum) / max(sum(w * w for w in weights), _EPS)
    raw_bias = sum(w * e for w, (_, e) in zip(weights, valid)) / max(w_sum, _EPS)
    return (n_eff * raw_bias + shrinkage_days * prior_bias_c) / (n_eff + shrinkage_days)


def _compute_global_t_mle_prior(
    global_z_hist: Sequence[tuple[date, float]],
    current_date: date,
    nu: float,
    *,
    window_days: int = 60,
    half_life_days: float = 21.0,
) -> float:
    z_vals: list[float] = []
    weights: list[float] = []
    for d, z in reversed(global_z_hist):
        age = (current_date - d).days
        if age > window_days:
            break
        if age > 0:
            z_vals.append(z)
            weights.append(0.5 ** ((age - 1) / half_life_days))
    if len(z_vals) < 15:
        return 1.0
    raw = _solve_weighted_t_mle_scale(z_vals, weights, nu)
    if raw is None:
        return 1.0
    w_sum = sum(weights)
    n_eff = (w_sum * w_sum) / max(sum(w * w for w in weights), _EPS)
    return max(0.75, min(1.35, (n_eff * raw + 30.0 * 1.0) / (n_eff + 30.0)))


def _compute_station_t_mle_scale(
    station_z_hist: Sequence[tuple[date, float]],
    global_z_prior: float,
    current_date: date,
    nu: float,
    *,
    window_days: int = 60,
    half_life_days: float = 21.0,
    prior_strength: float = 10.0,
) -> float:
    z_vals: list[float] = []
    weights: list[float] = []
    for d, z in reversed(station_z_hist):
        age = (current_date - d).days
        if age > window_days:
            break
        if age > 0:
            z_vals.append(z)
            weights.append(0.5 ** ((age - 1) / half_life_days))
    if len(z_vals) < 3:
        return global_z_prior
    raw = _solve_weighted_t_mle_scale(z_vals, weights, nu)
    if raw is None:
        return global_z_prior
    w_sum = sum(weights)
    n_eff = (w_sum * w_sum) / max(sum(w * w for w in weights), _EPS)
    return max(0.55, min(2.2, (n_eff * raw + prior_strength * global_z_prior) / (n_eff + prior_strength)))


def _fit_simplex_weights_generic(rows: Sequence[tuple[Sequence[float], float]], k: int, shrink_n: float = 30.0) -> list[float]:
    if len(rows) < 20:
        return [1.0 / k] * k
    X = np.asarray([r[0] for r in rows], dtype=np.float64)
    y = np.asarray([r[1] for r in rows], dtype=np.float64)

    def loss(w: np.ndarray) -> float:
        diff = X @ w - y
        return float(np.mean(diff * diff))

    res = optimize.minimize(
        loss,
        x0=np.full(k, 1.0 / k, dtype=np.float64),
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        method="SLSQP",
        options={"maxiter": 60, "ftol": 1e-7},
    )
    if not res.success:
        return [1.0 / k] * k
    n = float(len(rows))
    uni = 1.0 / k
    shrunk = [(n * float(wi) + shrink_n * uni) / (n + shrink_n) for wi in res.x]
    s = sum(shrunk)
    return [wi / s for wi in shrunk]


def _fit_heteroscedastic_var(rows: Sequence[tuple[float, float]]) -> tuple[float, float]:
    if len(rows) < 20:
        return 1.0, 0.5
    arr = np.asarray(rows, dtype=np.float64)
    v = arr[:, 0]
    r2 = np.minimum(arr[:, 1], float(np.percentile(arr[:, 1], 98)))
    A = np.column_stack([np.ones_like(v), v])
    coef, _ = optimize.nnls(A, r2)
    n = float(len(rows))
    c0 = max(0.25, min(4.0, float(coef[0])))
    c1 = max(0.0, min(3.0, float(coef[1])))
    return (n * c0 + 30.0 * 0.9) / (n + 30.0), (n * c1 + 30.0 * 0.5) / (n + 30.0)


class _MetricAccumulator:
    def __init__(self) -> None:
        self.n = 0
        self.log_losses: list[float] = []
        self.rpss: list[float] = []
        self.briers: list[float] = []
        self.crpss: list[float] = []
        self.cov_hits = 0
        self.abs_errs: list[float] = []
        self.bias_errs: list[float] = []
        self.tail_bins: dict[str, list[tuple[float, float]]] = {"1-5%": [], "5-15%": [], "85-99%": []}
        self.pit_mids: list[float] = []

    def add(self, *, probs: Sequence[float], win_idx: int, actual_c: float, p10_c: float, p50_c: float, p90_c: float, crps_val: float) -> None:
        self.n += 1
        clipped = [max(_PROB_CLIP_LL, min(1.0 - _PROB_CLIP_LL, float(p))) for p in probs]
        tot = sum(clipped)
        p_norm = [x / tot for x in clipped]
        self.log_losses.append(-math.log(p_norm[win_idx]))
        self.rpss.append(compute_rps(p_norm, win_idx))
        self.briers.append(sum((pi - (1.0 if i == win_idx else 0.0)) ** 2 for i, pi in enumerate(p_norm)))
        self.crpss.append(crps_val)
        if p10_c - 1e-9 <= actual_c <= p90_c + 1e-9:
            self.cov_hits += 1
        self.abs_errs.append(abs(actual_c - p50_c))
        self.bias_errs.append(actual_c - p50_c)

        cdf_lo = sum(p_norm[:win_idx])
        p_win = p_norm[win_idx]
        self.pit_mids.append(cdf_lo + 0.5 * p_win)

        for i, pi in enumerate(probs):
            yi = 1.0 if i == win_idx else 0.0
            if 0.01 <= pi < 0.05:
                self.tail_bins["1-5%"].append((pi, yi))
            elif 0.05 <= pi < 0.15:
                self.tail_bins["5-15%"].append((pi, yi))
            elif 0.85 < pi <= 0.99:
                self.tail_bins["85-99%"].append((pi, yi))

    def summarize(self) -> dict[str, Any]:
        if self.n == 0:
            return {"n": 0}
        tail_cnt = sum(len(v) for v in self.tail_bins.values())
        tail_ece = None
        tail_detail: dict[str, dict[str, Any]] = {}
        if tail_cnt > 0:
            w_err = 0.0
            for lbl in ("1-5%", "5-15%", "85-99%"):
                v = self.tail_bins[lbl]
                if not v:
                    continue
                mp = sum(x[0] for x in v) / len(v)
                my = sum(x[1] for x in v) / len(v)
                w_err += len(v) * abs(mp - my)
                tail_detail[lbl] = {"n": len(v), "mean_p": round(mp, 5), "emp_y": round(my, 5)}
            tail_ece = round(w_err / tail_cnt, 5)
        pit_mean = sum(self.pit_mids) / self.n
        pit_std = math.sqrt(sum((u - pit_mean) ** 2 for u in self.pit_mids) / self.n)
        return {
            "n": self.n,
            "log_loss": round(sum(self.log_losses) / self.n, 4),
            "rps": round(sum(self.rpss) / self.n, 5),
            "brier": round(sum(self.briers) / self.n, 4),
            "crps": round(sum(self.crpss) / self.n, 4),
            "cov_p10_p90": round(self.cov_hits / self.n, 4),
            "tail_ece": tail_ece,
            "tail_bins": tail_detail,
            "pit_mean": round(pit_mean, 3),
            "pit_std": round(pit_std, 3),
            "mae_c": round(sum(self.abs_errs) / self.n, 3),
            "bias_c": round(sum(self.bias_errs) / self.n, 3),
        }


def _weighted_inv_mse_mean(
    vals: dict[str, float],
    candidate_models: Sequence[str],
    mse_ewma: dict[str, float],
) -> tuple[float | None, float]:
    items: list[tuple[float, float]] = []
    for m in candidate_models:
        if m not in vals:
            continue
        mse = max(0.30, mse_ewma.get(m, 2.5))
        items.append((vals[m], 1.0 / mse))
    if not items:
        return None, 0.0
    w_sum = sum(w for _, w in items)
    mu = sum(v * w for v, w in items) / w_sum
    var = sum(w * (v - mu) ** 2 for v, w in items) / w_sum if len(items) > 1 else 0.0
    return mu, math.sqrt(max(0.0, var))


def _print_part1_table(rows: list[dict[str, Any]], shadow_daily: dict[str, dict[str, float]], station_cache: dict[str, Station]) -> dict[str, Any]:
    """Deterministic component-by-component RMSE/MAE/Bias table across 365d and matched >= 2026-02-01."""
    print("\n=== PART 1: SINGLE-MODEL COMPONENT ACCURACY (HIGHEST POLARITY, ALL DAYS vs MATCHED >= 2026-02-01) ===", flush=True)
    all_models = ("ecmwf_ifs025", "gfs_seamless", "icon_seamless", "old3_mean", *AI_MODELS, *HIGHRES_MODELS)
    report: dict[str, Any] = {}

    for reg in ("ALL", "US", "EU", "ASIA_OTHER"):
        for slice_name, min_iso in (("full_365d", "2025-11-26"), ("matched_2026-02+", "2026-02-01")):
            errs_by_m: dict[str, list[float]] = defaultdict(list)
            for row in rows:
                if row["polarity"] != "HIGHEST" or row["local_date"] < min_iso:
                    continue
                st = station_cache.get(row["station_icao"])
                if st is None:
                    continue
                if reg != "ALL" and region_of_station(st) != reg:
                    continue
                y = float(row["target_temp_c"])
                f = row["features"]
                sh = shadow_daily.get(f"{row['station_icao']}|{row['local_date']}|HIGHEST", {})
                old3 = (float(f["ecmwf_extreme_c"]) + float(f["gfs_extreme_c"]) + float(f["icon_extreme_c"])) / 3.0
                vals = {
                    "ecmwf_ifs025": float(f["ecmwf_extreme_c"]),
                    "gfs_seamless": float(f["gfs_extreme_c"]),
                    "icon_seamless": float(f["icon_extreme_c"]),
                    "old3_mean": old3,
                    **sh,
                }
                for m in all_models:
                    if m in vals:
                        errs_by_m[m].append(y - vals[m])

            if reg == "ALL" or slice_name == "matched_2026-02+":
                print(f"\n[{reg} | {slice_name}]", flush=True)
                ranked: list[tuple[float, str, int, float, float]] = []
                for m, errs in errs_by_m.items():
                    if len(errs) < 50:
                        continue
                    n = len(errs)
                    bias = sum(errs) / n
                    mae = sum(abs(e) for e in errs) / n
                    rmse = math.sqrt(sum(e * e for e in errs) / n)
                    ranked.append((rmse, m, n, bias, mae))
                    report.setdefault(f"{reg}_{slice_name}", {})[m] = {
                        "n": n, "bias_c": round(bias, 3), "mae_c": round(mae, 3), "rmse_c": round(rmse, 3)
                    }
                ranked.sort()
                for rmse, m, n, bias, mae in ranked:
                    print(f"  {m:<30} n={n:5d} | RMSE={rmse:.3f}C  MAE={mae:.3f}C  Bias={bias:+.3f}C", flush=True)
    return report


def run_benchmark(
    rows: list[dict[str, Any]],
    shadow_daily: dict[str, dict[str, float]],
    *,
    max_date: date,
    warmup_days: int,
) -> dict[str, Any]:
    clean: list[dict[str, Any]] = []
    station_cache: dict[str, Station] = {}
    for r in rows:
        if r.get("target_temp_c") is None:
            continue
        d = date.fromisoformat(r["local_date"])
        if d > max_date:
            continue
        st = get_station(r["station_icao"])
        if st is None:
            continue
        station_cache[r["station_icao"]] = st
        clean.append(r)

    part1_report = _print_part1_table(clean, shadow_daily, station_cache)

    clean.sort(key=lambda r: (r["local_date"], r["station_icao"], r["polarity"]))
    min_date = date.fromisoformat(clean[0]["local_date"])
    score_start_date = min_date + timedelta(days=warmup_days)

    candidates: tuple[tuple[str, str, float, float, float], ...] = (
        # (name, family_mode, c0_scale_mult, lambda_disagree, nu)
        ("B0_v2_baseline", "old3", 1.0, 0.0, 7.0),
        ("V4a_plus_ai", "old3_ai", 1.0, 0.0, 7.0),
        ("V4b_plus_highres", "old3_hr", 1.0, 0.0, 7.0),
        ("V4c_phys_ai_mean", "phys_ai", 1.0, 0.0, 7.0),
        ("V4c_phys_ai_t6", "phys_ai", 1.0, 0.0, 6.0),
        ("V4c_phys_ai_t5", "phys_ai", 1.0, 0.0, 5.0),
        ("V4d_lam0.5_c1.0_t7", "phys_ai", 1.0, 0.5, 7.0),
        ("V4d_lam1.0_c1.0_t7", "phys_ai", 1.0, 1.0, 7.0),
        ("V4d_lam1.5_c1.0_t7", "phys_ai", 1.0, 1.5, 7.0),
        ("V4d_lam1.0_c1.1_t7", "phys_ai", 1.1, 1.0, 7.0),
        ("V4d_lam1.0_c1.1_t6", "phys_ai", 1.1, 1.0, 6.0),
        ("V4d_lam1.0_c1.1_t5", "phys_ai", 1.1, 1.0, 5.0),
        ("V4d_lam1.5_c1.1_t6", "phys_ai", 1.1, 1.5, 6.0),
        ("V4d_lam1.0_c1.2_t7", "phys_ai", 1.2, 1.0, 7.0),
    )
    names = [c[0] for c in candidates]
    acc_all = {n: _MetricAccumulator() for n in names}
    acc_hi = {n: _MetricAccumulator() for n in names}
    acc_oos_hi = {n: _MetricAccumulator() for n in names}  # >= 2026-07-01
    acc_reg = {reg: {n: _MetricAccumulator() for n in names} for reg in ("US", "EU", "ASIA_OTHER")}
    acc_season = {sec: {n: _MetricAccumulator() for n in names} for sec in ("DJF", "MAM", "JJA", "SON")}

    # Strictly walk-forward state (< cur_date)
    # 1. Per-model regional EWMA squared error (for transparent inverse-MSE within High-Res and AI)
    model_mse_ewma: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    # 2. Old-3 simplex weights and heteroscedastic variance
    old3_rows: dict[tuple[str, str], list[tuple[list[float], float]]] = defaultdict(list)
    old3_weights: dict[tuple[str, str], list[float]] = {}
    old3_var_rows: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    old3_var_params: dict[tuple[str, str], tuple[float, float]] = {}

    # 3. Family-mode blend weights (Old-3, HR, AI) and bias/scale histories
    fam_rows: dict[tuple[str, str, str], list[tuple[list[float], float]]] = defaultdict(list)
    fam_weights: dict[tuple[str, str, str], list[float]] = {}

    station_bias_hist: dict[tuple[str, str, str], list[tuple[date, float]]] = defaultdict(list)
    global_bias_hist: dict[tuple[str, str], list[tuple[date, float]]] = defaultdict(list)
    station_z_hist: dict[tuple[str, str, str], list[tuple[date, float]]] = defaultdict(list)
    global_z_hist: dict[tuple[str, str], list[tuple[date, float]]] = defaultdict(list)

    by_date: dict[date, list[dict[str, Any]]] = defaultdict(list)
    for r in clean:
        by_date[date.fromisoformat(r["local_date"])].append(r)

    last_fit_day: date | None = None
    for cur_date in sorted(by_date):
        if last_fit_day is None or (cur_date - last_fit_day).days >= 7:
            last_fit_day = cur_date
            for reg in ("US", "EU", "ASIA_OTHER"):
                for pol in ("HIGHEST", "LOWEST"):
                    old3_weights[(reg, pol)] = _fit_simplex_weights_generic(old3_rows[(reg, pol)][-3000:], 3)
                    old3_var_params[(reg, pol)] = _fit_heteroscedastic_var(old3_var_rows[(reg, pol)][-3000:])
                    for fm, k_f in (("old3_ai", 2), ("old3_hr", 2), ("phys_ai", 3)):
                        fam_weights[(fm, reg, pol)] = _fit_simplex_weights_generic(fam_rows[(fm, reg, pol)][-3000:], k_f)

        prior_bias_by_mode = {
            (fm, pol): _compute_global_prior_bias(global_bias_hist[(fm, pol)], cur_date, window_days=60)
            for fm in ("old3", "old3_ai", "old3_hr", "phys_ai")
            for pol in ("HIGHEST", "LOWEST")
        }
        prior_scale_by_cfg = {
            (fm, nu, pol): _compute_global_t_mle_prior(global_z_hist[(f"{fm}_{nu}", pol)], cur_date, float(nu))
            for fm in ("old3", "old3_ai", "old3_hr", "phys_ai")
            for nu in (5, 6, 7)
            for pol in ("HIGHEST", "LOWEST")
        }

        day_updates: list[dict[str, Any]] = []
        for r in by_date[cur_date]:
            icao = r["station_icao"]
            pol = r["polarity"]
            st = station_cache[icao]
            reg = region_of_station(st)
            season = _season_of(cur_date)
            actual_c = float(r["target_temp_c"])
            f = r["features"]
            e_t, g_t, i_t = float(f["ecmwf_extreme_c"]), float(f["gfs_extreme_c"]), float(f["icon_extreme_c"])
            eq_mean = (e_t + g_t + i_t) / 3.0
            eq_var = ((e_t - eq_mean) ** 2 + (g_t - eq_mean) ** 2 + (i_t - eq_mean) ** 2) / 3.0

            w_o = old3_weights.get((reg, pol), [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
            mu_old3_raw = w_o[0] * e_t + w_o[1] * g_t + w_o[2] * i_t
            c0_v, c1_v = old3_var_params.get((reg, pol), (0.9, 0.5))
            base_het_std = max(0.35, math.sqrt(c0_v + c1_v * eq_var))

            sh = shadow_daily.get(f"{icao}|{r['local_date']}|{pol}", {})
            mse_map = model_mse_ewma[(reg, pol)]
            mu_ai_raw, ai_std = _weighted_inv_mse_mean(sh, AI_MODELS, mse_map)
            mu_hr_raw, hr_std = _weighted_inv_mse_mean(sh, HIGHRES_MODELS, mse_map)

            # Fallback gracefully if a family happens to be absent on a day
            eff_ai = mu_ai_raw if mu_ai_raw is not None else mu_old3_raw
            eff_hr = mu_hr_raw if mu_hr_raw is not None else mu_old3_raw

            w_oa = fam_weights.get(("old3_ai", reg, pol), [0.45, 0.55])
            w_oh = fam_weights.get(("old3_hr", reg, pol), [0.45, 0.55])
            w_pa = fam_weights.get(("phys_ai", reg, pol), [0.25, 0.35, 0.40])

            raw_means: dict[str, float] = {
                "old3": mu_old3_raw,
                "old3_ai": w_oa[0] * mu_old3_raw + w_oa[1] * eff_ai,
                "old3_hr": w_oh[0] * mu_old3_raw + w_oh[1] * eff_hr,
                "phys_ai": w_pa[0] * mu_old3_raw + w_pa[1] * eff_hr + w_pa[2] * eff_ai,
            }
            # Two-family disagreement between weighted Physics center & AI center
            phys_denom = max(_EPS, w_pa[0] + w_pa[1])
            mu_phys_center = (w_pa[0] * mu_old3_raw + w_pa[1] * eff_hr) / phys_denom
            disagree_sq = (mu_phys_center - eff_ai) ** 2

            debiased_mu: dict[str, float] = {}
            for fm, r_mu in raw_means.items():
                pb = prior_bias_by_mode[(fm, pol)]
                b14 = _compute_station_ewma_bias(station_bias_hist[(icao, pol, fm)], pb, cur_date)
                debiased_mu[fm] = r_mu + b14

            day_updates.append(
                {
                    "icao": icao,
                    "reg": reg,
                    "pol": pol,
                    "actual_c": actual_c,
                    "e_t": e_t,
                    "g_t": g_t,
                    "i_t": i_t,
                    "eq_var": eq_var,
                    "mu_old3_raw": mu_old3_raw,
                    "eff_ai": eff_ai,
                    "eff_hr": eff_hr,
                    "raw_means": raw_means,
                    "debiased_mu": debiased_mu,
                    "base_het_std": base_het_std,
                    "sh": sh,
                }
            )

            if cur_date < score_start_date:
                continue

            buckets = _build_polymarket_buckets(st, debiased_mu["phys_ai"], event_id=f"b-{icao}-{r['local_date']}-{pol}")
            bounds_c = [bucket_effective_bounds_c(b, remark_tenths_enabled=True) for b in buckets]
            bounds_lo = np.asarray([b[0] for b in bounds_c], dtype=np.float64)
            bounds_hi = np.asarray([b[1] for b in bounds_c], dtype=np.float64)
            win_idx = resolve_bucket_index(to_event_unit(actual_c, buckets[0].unit), buckets)

            scale_cache: dict[tuple[str, int], float] = {}
            for cname, fm, c0_m, lam_d, nu in candidates:
                nu_i = int(nu)
                if (fm, nu_i) not in scale_cache:
                    p_sc = prior_scale_by_cfg[(fm, nu_i, pol)]
                    scale_cache[(fm, nu_i)] = _compute_station_t_mle_scale(
                        station_z_hist[(icao, pol, f"{fm}_{nu_i}")], p_sc, cur_date, float(nu)
                    )
                mult = scale_cache[(fm, nu_i)]
                mu_f = debiased_mu[fm]
                sig_intra = max(0.35, base_het_std * mult)
                sig_f = math.sqrt((c0_m * sig_intra) ** 2 + lam_d * disagree_sq)
                probs = _cdf_probs_student_t(mu_f, sig_f, nu, bounds_lo, bounds_hi)
                tfac = _T_Q90[nu] * math.sqrt((nu - 2.0) / nu)
                kw = {
                    "probs": probs,
                    "win_idx": win_idx,
                    "actual_c": actual_c,
                    "p10_c": mu_f - tfac * sig_f,
                    "p50_c": mu_f,
                    "p90_c": mu_f + tfac * sig_f,
                    "crps_val": _crps_student_t(actual_c, mu_f, sig_f, nu),
                }
                acc_all[cname].add(**kw)
                if pol == "HIGHEST":
                    acc_hi[cname].add(**kw)
                    acc_reg[reg][cname].add(**kw)
                    acc_season[season][cname].add(**kw)
                    if cur_date >= date(2026, 7, 1):
                        acc_oos_hi[cname].add(**kw)

        # Strictly end-of-day updates after evaluating cur_date
        for u in day_updates:
            icao, reg, pol, actual_c = u["icao"], u["reg"], u["pol"], u["actual_c"]
            old3_rows[(reg, pol)].append(([u["e_t"], u["g_t"], u["i_t"]], actual_c))
            deb_err_old3 = actual_c - u["debiased_mu"]["old3"]
            old3_var_rows[(reg, pol)].append((u["eq_var"], deb_err_old3 * deb_err_old3))
            fam_rows[("old3_ai", reg, pol)].append(([u["mu_old3_raw"], u["eff_ai"]], actual_c))
            fam_rows[("old3_hr", reg, pol)].append(([u["mu_old3_raw"], u["eff_hr"]], actual_c))
            fam_rows[("phys_ai", reg, pol)].append(([u["mu_old3_raw"], u["eff_hr"], u["eff_ai"]], actual_c))

            alpha_mse = 1.0 - math.exp(-math.log(2.0) / 21.0)
            mse_map = model_mse_ewma[(reg, pol)]
            for m_name, pred_c in u["sh"].items():
                sq_e = (actual_c - pred_c) ** 2
                prev = mse_map.get(m_name, sq_e)
                mse_map[m_name] = (1.0 - alpha_mse) * prev + alpha_mse * sq_e

            for fm, r_mu in u["raw_means"].items():
                err = actual_c - r_mu
                station_bias_hist[(icao, pol, fm)].append((cur_date, err))
                global_bias_hist[(fm, pol)].append((cur_date, err))
                z_res = (actual_c - u["debiased_mu"][fm]) / u["base_het_std"]
                for nu_i in (5, 6, 7):
                    station_z_hist[(icao, pol, f"{fm}_{nu_i}")].append((cur_date, z_res))
                    global_z_hist[(f"{fm}_{nu_i}", pol)].append((cur_date, z_res))

    print("\n=== PART 2: WALK-FORWARD PROBABILISTIC ABLATION (HIGHEST POLARITY, ALL vs OOS >= 2026-07-01) ===", flush=True)
    summary_all: dict[str, Any] = {}
    for cname in names:
        sh_i = acc_hi[cname].summarize()
        so_i = acc_oos_hi[cname].summarize()
        sa_i = acc_all[cname].summarize()
        summary_all[cname] = {"all_pol": sa_i, "highest": sh_i, "oos_2026_07+": so_i}
        tb = sh_i.get("tail_bins", {})
        t15 = tb.get("1-5%", {})
        t515 = tb.get("5-15%", {})
        t_str = (
            f"1-5%:{t15.get('mean_p',0)*100:.2f}%->{t15.get('emp_y',0)*100:.2f}% "
            f"5-15%:{t515.get('mean_p',0)*100:.2f}%->{t515.get('emp_y',0)*100:.2f}%"
        )
        print(
            f"[{cname:<20}] HI(n={sh_i['n']}): LL={sh_i['log_loss']:.4f} RPS={sh_i['rps']:.5f} "
            f"CRPS={sh_i['crps']:.4f} TailECE={sh_i['tail_ece']:.5f} PIT={sh_i['pit_mean']:.3f}/{sh_i['pit_std']:.3f} [{t_str}] | "
            f"OOS(07+, n={so_i['n']}): LL={so_i['log_loss']:.4f} RPS={so_i['rps']:.5f}",
            flush=True,
        )

    print("\n--- REGIONAL WALK-FORWARD (HIGHEST) ---", flush=True)
    reg_rep: dict[str, Any] = {}
    for reg in ("US", "EU", "ASIA_OTHER"):
        print(f"Region {reg}:", flush=True)
        for cname in ("B0_v2_baseline", "V4a_plus_ai", "V4b_plus_highres", "V4c_phys_ai_mean", "V4d_lam1.0_c1.1_t7", "V4d_lam1.0_c1.1_t6", "V4d_lam1.5_c1.1_t6"):
            sr = acc_reg[reg][cname].summarize()
            reg_rep.setdefault(reg, {})[cname] = sr
            tb = sr.get("tail_bins", {})
            t15 = tb.get("1-5%", {})
            print(
                f"  {cname:<20} n={sr['n']:4d} LL={sr['log_loss']:.4f} RPS={sr['rps']:.5f} "
                f"CRPS={sr['crps']:.4f} TailECE={sr['tail_ece']:.5f} "
                f"1-5%:{t15.get('mean_p',0)*100:.2f}%->{t15.get('emp_y',0)*100:.2f}%",
                flush=True,
            )

    print("\n--- SEASONAL WALK-FORWARD (HIGHEST: B0 vs V4c vs V4d_lam1.0_c1.1_t6) ---", flush=True)
    season_rep: dict[str, Any] = {}
    for sec in ("DJF", "MAM", "JJA", "SON"):
        print(f"Season {sec}:", flush=True)
        for cname in ("B0_v2_baseline", "V4a_plus_ai", "V4b_plus_highres", "V4c_phys_ai_mean", "V4d_lam1.0_c1.1_t6"):
            ss = acc_season[sec][cname].summarize()
            season_rep.setdefault(sec, {})[cname] = ss
            if ss["n"] == 0:
                continue
            print(
                f"  {cname:<20} n={ss['n']:4d} LL={ss['log_loss']:.4f} RPS={ss['rps']:.5f} TailECE={ss['tail_ece']:.5f}",
                flush=True,
            )

    print("\n--- FINAL LEARNED REGIONAL WEIGHTS (AS OF 2026-11-24, HIGHEST) ---", flush=True)
    learned_weights: dict[str, Any] = {}
    for reg in ("US", "EU", "ASIA_OTHER"):
        w_pa = fam_weights.get(("phys_ai", reg, "HIGHEST"), [])
        w_o3 = old3_weights.get((reg, "HIGHEST"), [])
        learned_weights[reg] = {"phys_ai": [round(x, 3) for x in w_pa], "old3": [round(x, 3) for x in w_o3]}
        print(f"  {reg:<10}: old3/highres/ai={[round(x, 3) for x in w_pa]} | old3(ECMWF/GFS/ICON)={[round(x, 3) for x in w_o3]}", flush=True)

    return {
        "max_date": max_date.isoformat(),
        "score_start_date": score_start_date.isoformat(),
        "part1_single_models": part1_report,
        "part2_probabilistic": summary_all,
        "part2_by_region": reg_rep,
        "part2_by_season": season_rep,
        "learned_regional_weights": learned_weights,
    }


def main() -> None:
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="365d Walk-Forward Benchmark for emos-phys-ai-v4.")
    parser.add_argument("--mos-history", default=str(ROOT / "data" / "ml" / "mos_history_365d.json"))
    parser.add_argument("--shadow-history", default=str(ROOT / "data" / "ml" / "shadow_daily_365d.json"))
    parser.add_argument("--max-date", default="2026-11-24")
    parser.add_argument("--warmup-days", type=int, default=30)
    parser.add_argument("--out", default=str(ROOT / "data" / "ml" / "phys_ai_v4_benchmark_365d.json"))
    args = parser.parse_args()

    print(f"Loading {args.mos_history} & {args.shadow_history}...", flush=True)
    rows = json.loads(Path(args.mos_history).read_text(encoding="utf-8"))
    shadow_obj = json.loads(Path(args.shadow_history).read_text(encoding="utf-8"))
    shadow_daily = shadow_obj["daily"]

    report = run_benchmark(
        rows,
        shadow_daily,
        max_date=date.fromisoformat(args.max_date),
        warmup_days=args.warmup_days,
    )
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark report to {args.out} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
