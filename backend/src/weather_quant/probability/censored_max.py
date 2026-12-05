"""D0 Censored-Max intraday Kalman-Cholesky conditioning for daily temperature extremes.

Models the intraday diurnal trajectory as a Gaussian process conditioned on all
Routine METAR observations recorded so far on the Station's local date, then
simulates remaining routine timestamps via Cholesky decomposition to preserve
the exact point-mass peak-lock probability ``P_lock(t) = P(T_max = M_t | F_t)``.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Sequence

import numpy as np

from weather_quant.domain.models import Polarity

DEFAULT_CENSORED_MAX_SIMULATIONS = 400
DEFAULT_AR1_PHI = 0.85
DEFAULT_OBS_NOISE_C = 0.25
DEFAULT_SYNOPTIC_SHARE = 0.45
DEFAULT_MIN_PRIOR_STD_C = 0.35


@dataclass(frozen=True)
class CensoredMaxResult:
    """Result of D0 Censored-Max conditional simulation for one Weather Event."""

    simulated_extremes_c: list[float]
    realized_extreme_c: float
    lock_probability: float
    conditional_future_mean_c: list[float]


def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _deterministic_seed(seed_key: str) -> int:
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**32 - 1)


def _interp_curve(
    grid_hours: np.ndarray,
    grid_values: np.ndarray,
    target_hours: np.ndarray,
) -> np.ndarray:
    return np.interp(target_hours, grid_hours, grid_values)


def _build_covariance_matrix(
    hours: np.ndarray,
    stds: np.ndarray,
    *,
    phi: float,
    synoptic_share: float,
    diurnal_decoupling: bool = False,
) -> np.ndarray:
    """Construct latent diurnal error covariance matrix.

    When ``diurnal_decoupling=True``, separates nocturnal radiative boundary-layer
    errors (00:00-07:00 local) from daytime convective peak errors (11:00-18:00 local)
    via orthogonal smooth regime loadings plus a small shared synoptic base and short-lag
    AR(1) persistence, guaranteeing a valid PSD correlation matrix with exact variances.
    """
    lag_matrix = np.abs(hours[:, None] - hours[None, :])
    if diurnal_decoupling:
        h_mod = np.mod(hours, 24.0)
        day_loading = np.clip(
            1.0 / (1.0 + np.exp(-0.85 * (h_mod - 8.5)))
            - 1.0 / (1.0 + np.exp(-0.85 * (h_mod - 19.5))),
            0.0,
            1.0,
        )
        night_loading = 1.0 - day_loading
        phi_eff = min(float(phi), 0.75)
        raw_k = (
            0.08
            + 0.44 * np.outer(day_loading, day_loading)
            + 0.44 * np.outer(night_loading, night_loading)
            + 0.48 * (phi_eff ** lag_matrix)
        )
        diag_sqrt = np.sqrt(np.maximum(np.diag(raw_k), 1e-9))
        corr = raw_k / np.outer(diag_sqrt, diag_sqrt)
        return np.outer(stds, stds) * corr

    syn_scale = np.sqrt(max(0.0, min(1.0, synoptic_share))) * stds
    meso_scale = np.sqrt(max(0.0, 1.0 - max(0.0, min(1.0, synoptic_share)))) * stds
    return np.outer(syn_scale, syn_scale) + np.outer(meso_scale, meso_scale) * (phi ** lag_matrix)


def _safe_cholesky(matrix: np.ndarray) -> np.ndarray:
    sym = 0.5 * (matrix + matrix.T)
    try:
        return np.linalg.cholesky(sym + 1e-8 * np.eye(sym.shape[0], dtype=np.float64))
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(sym)
        clipped = np.maximum(eigvals, 1e-8)
        psd = (eigvecs * clipped) @ eigvecs.T
        return np.linalg.cholesky(0.5 * (psd + psd.T) + 1e-8 * np.eye(sym.shape[0], dtype=np.float64))


def simulate_censored_extreme(
    *,
    day_timestamps: Sequence[datetime],
    prior_mean_curve_c: Sequence[float],
    prior_std_curve_c: Sequence[float],
    obs_points: Sequence[tuple[datetime, float]],
    polarity: Polarity,
    seed_key: str,
    n_simulations: int = DEFAULT_CENSORED_MAX_SIMULATIONS,
    phi: float = DEFAULT_AR1_PHI,
    obs_noise_c: float = DEFAULT_OBS_NOISE_C,
    synoptic_share: float = DEFAULT_SYNOPTIC_SHARE,
    min_prior_std_c: float = DEFAULT_MIN_PRIOR_STD_C,
    include_future_obs_noise: bool = False,
    student_t_df: float | None = None,
    future_step_minutes: int = 60,
    future_obs_noise_scale: float = 0.5,
    diurnal_decoupling: bool = False,
) -> CensoredMaxResult:
    """Simulate conditional daily extreme T_max = max(M_t, R_t) (or min for LOWEST).

    Uses exact multivariate Kalman conditioning across all intraday Routine METAR
    observations ``obs_points`` and Cholesky sampling (Gaussian or variance-matched
    Multivariate Student-t) over the remaining timestamps of the local day.
    """
    if not obs_points:
        raise ValueError("obs_points must be non-empty for D0 Censored-Max conditioning.")
    if len(day_timestamps) != len(prior_mean_curve_c) or len(day_timestamps) != len(prior_std_curve_c):
        raise ValueError("day_timestamps, prior_mean_curve_c, and prior_std_curve_c must have equal length.")

    sorted_obs = sorted(((_ensure_utc(ts), float(temp)) for ts, temp in obs_points), key=lambda x: x[0])
    obs_temps = [temp for _, temp in sorted_obs]
    realized_extreme_c = max(obs_temps) if polarity == Polarity.HIGHEST else min(obs_temps)
    latest_obs_utc = sorted_obs[-1][0]

    day_utc = [_ensure_utc(ts) for ts in day_timestamps]
    origin = day_utc[0]
    grid_hours = np.asarray([(ts - origin).total_seconds() / 3600.0 for ts in day_utc], dtype=np.float64)
    grid_means = np.asarray(prior_mean_curve_c, dtype=np.float64)
    grid_stds = np.maximum(np.asarray(prior_std_curve_c, dtype=np.float64), min_prior_std_c)

    obs_hours = np.asarray([(ts - origin).total_seconds() / 3600.0 for ts, _ in sorted_obs], dtype=np.float64)
    latest_obs_h = float(obs_hours[-1])

    if future_step_minutes < 60:
        step_h = max(5, int(future_step_minutes)) / 60.0
        first_step_idx = math.floor(latest_obs_h / step_h + 1e-9) + 1
        first_h = first_step_idx * step_h
        max_h = float(grid_hours[-1]) + max(0.0, 1.0 - step_h)
        if first_h > max_h + 1e-9:
            return CensoredMaxResult(
                simulated_extremes_c=[realized_extreme_c] * n_simulations,
                realized_extreme_c=realized_extreme_c,
                lock_probability=1.0,
                conditional_future_mean_c=[],
            )
        future_hours = np.arange(first_h, max_h + 1e-9, step_h, dtype=np.float64)
        mu_r = _interp_curve(grid_hours, grid_means, future_hours)
        std_r = _interp_curve(grid_hours, grid_stds, future_hours)
    else:
        future_indices = [idx for idx, ts in enumerate(day_utc) if ts > latest_obs_utc]
        if not future_indices:
            return CensoredMaxResult(
                simulated_extremes_c=[realized_extreme_c] * n_simulations,
                realized_extreme_c=realized_extreme_c,
                lock_probability=1.0,
                conditional_future_mean_c=[],
            )
        future_hours = grid_hours[future_indices]
        mu_r = grid_means[future_indices]
        std_r = grid_stds[future_indices]

    mu_o = _interp_curve(grid_hours, grid_means, obs_hours)
    std_o = _interp_curve(grid_hours, grid_stds, obs_hours)

    all_hours = np.concatenate([obs_hours, future_hours])
    all_stds = np.concatenate([std_o, std_r])
    cov = _build_covariance_matrix(
        all_hours,
        all_stds,
        phi=phi,
        synoptic_share=synoptic_share,
        diurnal_decoupling=diurnal_decoupling,
    )

    n_o = len(obs_hours)
    sigma_oo = cov[:n_o, :n_o] + (obs_noise_c ** 2 + 1e-6) * np.eye(n_o, dtype=np.float64)
    sigma_ro = cov[n_o:, :n_o]
    sigma_rr = cov[n_o:, n_o:]

    innovation = np.asarray(obs_temps, dtype=np.float64) - mu_o
    gain_t = np.linalg.solve(sigma_oo, sigma_ro.T)
    mu_r_given_o = mu_r + gain_t.T @ innovation
    sigma_r_given_o = sigma_rr - sigma_ro @ gain_t

    chol = _safe_cholesky(sigma_r_given_o)
    rng = np.random.default_rng(_deterministic_seed(seed_key))
    draws = rng.standard_normal(size=(n_simulations, len(future_hours)))
    if student_t_df is not None and student_t_df > 2.0:
        df_val = float(student_t_df)
        chi2 = rng.chisquare(df=df_val, size=(n_simulations, 1))
        draws = draws * np.sqrt((df_val - 2.0) / np.maximum(chi2, 1e-6))
    future_paths = mu_r_given_o[None, :] + draws @ chol.T
    if include_future_obs_noise and future_obs_noise_scale > 0.0 and obs_noise_c > 0.0:
        # Apply un-inflated Gaussian quantization/sensor noise on top of latent Student-t paths.
        future_noise = float(obs_noise_c) * float(future_obs_noise_scale)
        future_paths = future_paths + rng.normal(0.0, future_noise, size=future_paths.shape)

    if polarity == Polarity.HIGHEST:
        future_ext = np.max(future_paths, axis=1)
        locked = future_ext <= realized_extreme_c
        simulated = np.maximum(realized_extreme_c, future_ext)
    else:
        future_ext = np.min(future_paths, axis=1)
        locked = future_ext >= realized_extreme_c
        simulated = np.minimum(realized_extreme_c, future_ext)

    return CensoredMaxResult(
        simulated_extremes_c=[float(x) for x in simulated],
        realized_extreme_c=realized_extreme_c,
        lock_probability=float(np.mean(locked)),
        conditional_future_mean_c=[float(x) for x in mu_r_given_o],
    )
