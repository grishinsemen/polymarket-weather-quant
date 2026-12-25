"""Opt-in versioned probability model manifests (strictly inactive unless explicitly promoted)."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Mapping

from weather_quant.domain.models import ModelVersionRecord

V4_6_2B_CANONICAL_CONFIG: dict[str, Any] = {
    "ai_ensemble_spread_weight": 0.25,
    "ai_spread_aifs51_only": True,
    "align_cloud_cover_to_day": True,
    "align_warmstart_bias_basis": True,
    "bias_half_life_days": 8.0,
    "bias_shrinkage_days": 4.5,
    "bias_window_days": 60,
    "dedupe_nbm_anchor": True,
    "distribution_mode": "student_t_cdf",
    "horizon_sigma_floor": 0.9,
    "horizon_sigma_ref_hours": 36.0,
    "include_icon_eu_in_eu_highres": True,
    "max_pre_close_nowcast_weight": 0.94,
    "mos_anchor_weight": 0.28,
    "mos_sigma_shrink_strength": 0.12,
    "regional_family_het_var": {
        "ASIA_OTHER_HIGHEST": [0.759, 0.173, 1.327],
        "ASIA_OTHER_LOWEST": [1.104, 0.077, 0.843],
        "EU_HIGHEST": [0.553, 0.288, 1.258],
        "EU_LOWEST": [0.953, 0.323, 1.302],
        "US_HIGHEST": [0.706, 0.067, 1.245],
        "US_LOWEST": [0.862, 0.049, 1.556],
    },
    "regional_family_weights": {
        "ASIA_OTHER_HIGHEST": [0.204, 0.305, 0.491, 0.0],
        "ASIA_OTHER_LOWEST": [0.464, 0.137, 0.399, 0.0],
        "EU_HIGHEST": [0.329, 0.291, 0.38, 0.0],
        "EU_LOWEST": [0.41, 0.278, 0.312, 0.0],
        "US_HIGHEST": [0.338, 0.095, 0.387, 0.18],
        "US_LOWEST": [0.388, 0.05, 0.364, 0.198],
    },
    "regional_het_var": {
        "ASIA_OTHER_HIGHEST": [1.157, 0.138],
        "ASIA_OTHER_LOWEST": [1.258, 0.059],
        "EU_HIGHEST": [0.767, 0.249],
        "EU_LOWEST": [1.082, 0.195],
        "US_HIGHEST": [1.227, 0.137],
        "US_LOWEST": [1.247, 0.215],
    },
    "regional_nwp_weights": {
        "ASIA_OTHER_HIGHEST": [0.317, 0.235, 0.448],
        "ASIA_OTHER_LOWEST": [0.404, 0.213, 0.383],
        "EU_HIGHEST": [0.251, 0.151, 0.598],
        "EU_LOWEST": [0.365, 0.02, 0.615],
        "US_HIGHEST": [0.196, 0.319, 0.484],
        "US_LOWEST": [0.343, 0.242, 0.415],
    },
    "regional_shadow_model_weights": {
        "ASIA_OTHER_HIGHEST": {
            "ecmwf_aifs025_single": 0.5573,
            "gem_global": 0.2191,
            "gem_hrdps_continental": 0.3453,
            "gfs_hrrr": 0.2583,
            "icon_d2": 0.5085,
            "icon_eu": 0.5615,
            "jma_gsm": 0.1477,
            "jma_msm": 0.3897,
            "kma_gdps": 0.1565,
            "knmi_harmonie_arome_europe": 0.31,
            "meteofrance_arome_france": 0.4304,
            "meteofrance_arpege_europe": 0.2941,
            "meteofrance_arpege_world": 0.3308,
            "ncep_aigfs025": 0.4099,
            "ncep_nbm_conus": 0.402,
            "ukmo_global_deterministic_10km": 0.3245,
            "ukmo_uk_deterministic_2km": 0.9608,
        },
        "ASIA_OTHER_LOWEST": {
            "ecmwf_aifs025_single": 0.5436,
            "gem_global": 0.2829,
            "gem_hrdps_continental": 0.207,
            "gfs_hrrr": 0.2583,
            "icon_d2": 0.5085,
            "icon_eu": 0.5615,
            "jma_gsm": 0.16,
            "jma_msm": 0.671,
            "kma_gdps": 0.1706,
            "knmi_harmonie_arome_europe": 0.31,
            "meteofrance_arome_france": 0.4304,
            "meteofrance_arpege_europe": 0.2941,
            "meteofrance_arpege_world": 0.3772,
            "ncep_aigfs025": 0.4193,
            "ncep_nbm_conus": 0.402,
            "ukmo_global_deterministic_10km": 0.2955,
            "ukmo_uk_deterministic_2km": 0.9608,
        },
        "EU_HIGHEST": {
            "ecmwf_aifs025_single": 0.6806,
            "gem_global": 0.2461,
            "gem_hrdps_continental": 0.2738,
            "gfs_hrrr": 0.2583,
            "icon_d2": 0.6268,
            "icon_eu": 0.7027,
            "jma_gsm": 0.1532,
            "jma_msm": 0.4905,
            "kma_gdps": 0.1627,
            "knmi_harmonie_arome_europe": 0.4191,
            "meteofrance_arome_france": 0.5456,
            "meteofrance_arpege_europe": 0.3715,
            "meteofrance_arpege_world": 0.3517,
            "ncep_aigfs025": 0.5262,
            "ncep_nbm_conus": 0.402,
            "ukmo_global_deterministic_10km": 0.3102,
            "ukmo_uk_deterministic_2km": 0.7158,
        },
        "EU_LOWEST": {
            "ecmwf_aifs025_single": 0.4421,
            "gem_global": 0.2461,
            "gem_hrdps_continental": 0.2738,
            "gfs_hrrr": 0.2583,
            "icon_d2": 0.4136,
            "icon_eu": 0.4544,
            "jma_gsm": 0.1532,
            "jma_msm": 0.4905,
            "kma_gdps": 0.1627,
            "knmi_harmonie_arome_europe": 0.234,
            "meteofrance_arome_france": 0.3442,
            "meteofrance_arpege_europe": 0.2354,
            "meteofrance_arpege_world": 0.3517,
            "ncep_aigfs025": 0.2877,
            "ncep_nbm_conus": 0.402,
            "ukmo_global_deterministic_10km": 0.3102,
            "ukmo_uk_deterministic_2km": 1.4646,
        },
        "US_HIGHEST": {
            "ecmwf_aifs025_single": 0.4289,
            "gem_global": 0.2461,
            "gem_hrdps_continental": 0.3306,
            "gfs_hrrr": 0.2375,
            "icon_d2": 0.5085,
            "icon_eu": 0.5615,
            "jma_gsm": 0.1532,
            "jma_msm": 0.4905,
            "kma_gdps": 0.1627,
            "knmi_harmonie_arome_europe": 0.31,
            "meteofrance_arome_france": 0.4304,
            "meteofrance_arpege_europe": 0.2941,
            "meteofrance_arpege_world": 0.3517,
            "ncep_aigfs025": 0.4065,
            "ncep_nbm_conus": 0.3601,
            "ukmo_global_deterministic_10km": 0.3102,
            "ukmo_uk_deterministic_2km": 0.9608,
        },
        "US_LOWEST": {
            "ecmwf_aifs025_single": 0.4627,
            "gem_global": 0.2461,
            "gem_hrdps_continental": 0.2313,
            "gfs_hrrr": 0.286,
            "icon_d2": 0.5085,
            "icon_eu": 0.5615,
            "jma_gsm": 0.1532,
            "jma_msm": 0.4905,
            "kma_gdps": 0.1627,
            "knmi_harmonie_arome_europe": 0.31,
            "meteofrance_arome_france": 0.4304,
            "meteofrance_arpege_europe": 0.2941,
            "meteofrance_arpege_world": 0.3517,
            "ncep_aigfs025": 0.4501,
            "ncep_nbm_conus": 0.4607,
            "ukmo_global_deterministic_10km": 0.3102,
            "ukmo_uk_deterministic_2km": 0.9608,
        },
    },
    "scale_half_life_days": 21.0,
    "shadow_model_weights": {
        "ecmwf_aifs025_single": 0.5133,
        "gem_global": 0.2461,
        "gem_hrdps_continental": 0.2738,
        "gfs_hrrr": 0.2583,
        "icon_d2": 0.5085,
        "icon_eu": 0.5615,
        "jma_gsm": 0.1532,
        "jma_msm": 0.4905,
        "kma_gdps": 0.1627,
        "knmi_harmonie_arome_europe": 0.31,
        "meteofrance_arome_france": 0.4304,
        "meteofrance_arpege_europe": 0.2941,
        "meteofrance_arpege_world": 0.3517,
        "ncep_aigfs025": 0.4043,
        "ncep_nbm_conus": 0.402,
        "ukmo_global_deterministic_10km": 0.3102,
        "ukmo_uk_deterministic_2km": 0.9608,
    },
    "skip_legacy_lamp_shift": True,
    "student_t_df": 6.0,
    "use_atmo_residual_lgb": False,
    "use_censored_max": True,
    "use_clean_direct_nwp_slots": True,
    "use_d1_boundary_v2": True,
    "use_diurnal_censored_max": True,
    "use_family_variance": True,
    "use_freshest_premarket_bias": True,
    "use_horizon_family_weights": True,
    "use_horizon_sigma_scaling": True,
    "use_intraday_nowcast": True,
    "use_lamp_taf_anchors": True,
    "use_log_opinion_nowcast_blend": True,
    "use_nbp_rel_spread": False,
    "use_per_family_debias": True,
    "use_per_model_debias": True,
    "use_premarket_d1_boundary": True,
    "use_premarket_minutely_15": False,
    "use_regional_nwp_weights": True,
    "use_robust_t_bias": True,
    "use_shadow_phys_ai": True,
    "use_tsemos_ar1": True,
    "use_unbiased_intraday_prior": True,
    "use_v4_1_censored_max": True,
    "use_v4_4_calibration": True,
    "use_v4_5_intraday_nowcast": False,
    "use_v4_6_aligned_calibration": True,
    "warmstart_bias_path": "data/models/emos_phys_ai_v4_6_warmstart_2026-11-24.json",
}

V4_6_3A_OPT_IN_OVERRIDES: dict[str, Any] = {
    "enable_phase0_drop1_cleanup": True,
    "enable_phase2_d0_allowlist": True,
    "enable_layer0_warmstart": True,
}

V4_6_2B_WN3_OPT_IN_OVERRIDES: dict[str, Any] = {
    "enable_wn3_gee_overlay": True,
    "wn3_gee_weight": 0.50,
    "wn3_gee_bias_half_life_days": 8.0,
    "wn3_gee_bias_shrinkage_days": 4.5,
    "wn3_gee_warmstart_path": "data/models/gee_wn3_0p05deg_warmstart_2026-12-22.json",
}

V4_6_2B_AICON_WN3_OPT_IN_OVERRIDES: dict[str, Any] = {
    **V4_6_2B_WN3_OPT_IN_OVERRIDES,
    "enable_asia_aicon_only": True,
    "enable_layer0_warmstart": True,
    "enable_phase2_d0_allowlist": False,
    "enable_v4_6_3_shadow_models": False,
    "enable_phase0_drop1_cleanup": False,
}

V4_6_2B_AICON_WN3_C2_OPT_IN_OVERRIDES: dict[str, Any] = {
    **V4_6_2B_AICON_WN3_OPT_IN_OVERRIDES,
    "wn3_gee_weight": 0.62,
    "enable_post_wn3_ar1": True,
    "post_wn3_ar1_phi_by_polarity": {"HIGHEST": 0.0, "LOWEST": 0.18},
    "post_wn3_ar1_clip_c": 1.5,
    "enable_wn3_lowest_dtr_spread_corrector": True,
    "wn3_lowest_dtr_spread_lambda_station": 30.0,
    "wn3_lowest_dtr_spread_lambda_prior": 200.0,
    "wn3_lowest_dtr_spread_min_global_obs": 30,
    "wn3_lowest_dtr_spread_clip_c": 1.5,
}

V5_BETA1_OPT_IN_OVERRIDES: dict[str, Any] = {
    **V4_6_2B_AICON_WN3_OPT_IN_OVERRIDES,
    # 1. C2_LOWEST: keep HIGHEST at exact LIVE 0.50 (Markowitz w*=0.494); upgrade LOWEST to 0.62 + AR(1) + EB DTR+spread
    "wn3_gee_weight": 0.50,
    "wn3_gee_weights": {"HIGHEST": 0.50, "LOWEST": 0.62},
    "enable_post_wn3_ar1": True,
    "post_wn3_ar1_phi_by_polarity": {"HIGHEST": 0.0, "LOWEST": 0.18},
    "post_wn3_ar1_clip_c": 1.5,
    "enable_wn3_lowest_dtr_spread_corrector": True,
    "wn3_lowest_dtr_spread_lambda_station": 30.0,
    "wn3_lowest_dtr_spread_lambda_prior": 200.0,
    "wn3_lowest_dtr_spread_min_global_obs": 30,
    "wn3_lowest_dtr_spread_clip_c": 1.5,
    "wn3_c2_dtr_warmstart_path": "data/models/gee_wn3_0p05deg_dtr_c2_warmstart_2026-12-22.json",
    # 2. One-sided WN3 Tail-Guard on HIGHEST ONLY (strictly sigma >= sigma_M0, zero compression, 0-diff on missing p10/p90)
    "enable_wn3_tail_guard": True,
    "wn3_tail_guard_tau": 0.75,
    "wn3_tail_guard_polarities": ["HIGHEST"],
    # 3. US Midnight Cold-Front Anchor Guard (pk < 6h local & daytime drop >= 2.0C -> skip daytime-only NBP/NBM/NWS, keep LAMP)
    "enable_us_midnight_cold_front_anchor_guard": True,
    "us_midnight_cold_front_min_excess_c": 2.0,
}

V4_6_3A_WN3_OPT_IN_OVERRIDES: dict[str, Any] = {
    **V4_6_3A_OPT_IN_OVERRIDES,
    **V4_6_2B_WN3_OPT_IN_OVERRIDES,
}


def v4_6_3a_model_manifest(
    base_model: ModelVersionRecord | None = None,
    *,
    created_at_utc: datetime | None = None,
) -> ModelVersionRecord:
    """Return the opt-in ``emos-phys-ai-v4.6.3a`` manifest (inactive by default; LIVE v4.6.2b untouched).

    Composition (verified across 90d 48-station OOS + 20d live probe-neutral + Dec 12-21 v6.5.0 safety-check):
    - ``enable_phase0_drop1_cleanup=True``: Phase 0 Drop-1 with ``gfs_mu_only`` and ``NZWN`` arpege_world exception.
    - ``enable_phase2_d0_allowlist=True``: confirmed 2026 D0 stack (AICON global excl. UK_LO, WN2 EU_HI+UK only,
      D2_EPS replacing icon_d2 excl. EPWA, AIFS_ens 50/50 with aifs_single; Phase 0 KILL models excluded).
    - ``enable_layer0_warmstart=True``: strictly 4-slot warmstart (AICON/WN2/D2_EPS/AIFS_ens only on existing dates,
      bitwise 0-diff on legacy v4.6.2b slots across all 48 stations including NEW-15).
    """
    base_cfg = deepcopy(base_model.config_json) if (base_model is not None and base_model.config_json) else deepcopy(V4_6_2B_CANONICAL_CONFIG)
    cfg = {**base_cfg, **V4_6_3A_OPT_IN_OVERRIDES}
    return ModelVersionRecord(
        model_version="emos-phys-ai-v4.6.3a",
        model_type=base_model.model_type if base_model is not None else "emos_student_t",
        description=(
            "V4.6.3a Clean 4-Slot D0 + Drop-1 (opt-in): LIVE v4.6.2b + Phase 0 Drop-1 (gfs_mu_only, NZWN keeps arpege_world) "
            "+ confirmed D0 allowlist (AICON global excl. UK_LO, WN2 EU_HI+UK, D2_EPS replacing icon_d2 excl. EPWA, "
            "AIFS_ens 50/50) + strictly 4-slot Layer-0 warmstart (0-diff on legacy v4.6.2b slots)"
        ),
        feature_schema_hash="emos-phys-ai-v4.6.3a-20261222",
        config_json=cfg,
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v4_6_3a_wn3_model_manifest(
    base_model: ModelVersionRecord | None = None,
    *,
    created_at_utc: datetime | None = None,
) -> ModelVersionRecord:
    """Return the opt-in ``emos-phys-ai-v4.6.3a+wn3`` manifest (inactive by default; LIVE untouched).

    Stage 1 Pre-Dec winner (W2_flat50 over 5,472 station-days, 2026-10-05..2026-11-30):
    - Base: exact ``emos-phys-ai-v4.6.3a`` (4-slot D0 + Drop-1 sans NZWN, sigma untouched).
    - Overlay: isolated ``gee_wn3_0p05deg`` slot (hl=8d, shrinkage=4.5d toward causal regional prior,
      flat 0.50 blend weight on center mu_c, bitwise 0-diff when weight=0 or WN3 absent).
    """
    base_cfg = (
        deepcopy(base_model.config_json)
        if (base_model is not None and base_model.config_json)
        else deepcopy(V4_6_2B_CANONICAL_CONFIG)
    )
    cfg = {**base_cfg, **V4_6_3A_WN3_OPT_IN_OVERRIDES}
    return ModelVersionRecord(
        model_version="emos-phys-ai-v4.6.3a+wn3",
        model_type=base_model.model_type if base_model is not None else "emos_student_t",
        description=(
            "V4.6.3a + GEE WeatherNext 3 0p05deg Overlay (opt-in): exact v4.6.3a base + strictly isolated "
            "gee_wn3_0p05deg EWMA debias (hl=8d, regional prior shrinkage) at flat 0.50 center weight, "
            "sigma untouched, bitwise 0-diff at weight=0"
        ),
        feature_schema_hash="emos-phys-ai-v4.6.3a+wn3-20261222",
        config_json=cfg,
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v4_6_2b_wn3_model_manifest(
    base_model: ModelVersionRecord | None = None,
    *,
    created_at_utc: datetime | None = None,
) -> ModelVersionRecord:
    """Return the opt-in ``emos-phys-ai-v4.6.2b+wn3`` manifest (inactive by default; LIVE v4.6.2b untouched).

    Strictly overlays isolated ``gee_wn3_0p05deg`` (flat 0.50 center weight, hl=8d, regional prior shrinkage,
    tau=1.00, sigma untouched) directly onto canonical ``V4_6_2B_CANONICAL_CONFIG`` for clean A/B vs v4.6.3a+wn3.
    """
    base_cfg = (
        deepcopy(base_model.config_json)
        if (base_model is not None and base_model.config_json)
        else deepcopy(V4_6_2B_CANONICAL_CONFIG)
    )
    cfg = {**base_cfg, **V4_6_2B_WN3_OPT_IN_OVERRIDES}
    return ModelVersionRecord(
        model_version="emos-phys-ai-v4.6.2b+wn3",
        model_type=base_model.model_type if base_model is not None else "emos_student_t",
        description=(
            "V4.6.2b + GEE WeatherNext 3 0p05deg Overlay (opt-in): canonical LIVE v4.6.2b base + strictly isolated "
            "gee_wn3_0p05deg EWMA debias (hl=8d, regional prior shrinkage) at flat 0.50 center weight, "
            "tau=1.00, sigma untouched, bitwise 0-diff at weight=0"
        ),
        feature_schema_hash="emos-phys-ai-v4.6.2b+wn3-20261222",
        config_json=cfg,
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v4_6_2b_aicon_wn3_model_manifest(
    base_model: ModelVersionRecord | None = None,
    *,
    created_at_utc: datetime | None = None,
) -> ModelVersionRecord:
    """Return the opt-in ``emos-phys-ai-v4.6.2b+aicon+wn3`` manifest (inactive by default; LIVE untouched).

    Verified Candidate #1 (90d Pre-Dec + Dec 17-21 v6.5.4 + Dec 20-23 live archive):
    - Base: canonical ``v4.6.2b+wn3`` (flat 0.50 isolated ``gee_wn3_0p05deg``, hl=8d, tau=1.00, sigma untouched).
    - Adds strictly ``dwd_aicon_global_native`` in ``ASIA_OTHER`` (``enable_asia_aicon_only=True``)
      with ``enable_layer0_warmstart=True`` (0-diff on legacy v4.6.2b slots and 0-diff on US/EU).
    - Explicitly disables ``Drop-1`` (``enable_phase0_drop1_cleanup=False``) and extra D0 slots
      (``WN2``/``D2_EPS``/``AIFS_ens``).
    """
    base_cfg = (
        deepcopy(base_model.config_json)
        if (base_model is not None and base_model.config_json)
        else deepcopy(V4_6_2B_CANONICAL_CONFIG)
    )
    cfg = {**base_cfg, **V4_6_2B_AICON_WN3_OPT_IN_OVERRIDES}
    return ModelVersionRecord(
        model_version="emos-phys-ai-v4.6.2b+aicon+wn3",
        model_type=base_model.model_type if base_model is not None else "emos_student_t",
        description=(
            "V4.6.2b + AICON + GEE WeatherNext 3 0p05deg (opt-in Candidate #1): canonical v4.6.2b+wn3 + "
            "strictly ASIA_OTHER dwd_aicon_global_native with Layer-0 warmstart, NO Drop-1, "
            "bitwise 0-diff on US/EU and legacy v4.6.2b slots"
        ),
        feature_schema_hash="emos-phys-ai-v4.6.2b+aicon+wn3-20261224",
        config_json=cfg,
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v4_6_2b_aicon_wn3_c2_model_manifest(
    base_model: ModelVersionRecord | None = None,
    *,
    created_at_utc: datetime | None = None,
) -> ModelVersionRecord:
    """Return the opt-in ``emos-phys-ai-v4.6.2b+aicon+wn3+c2`` manifest (inactive by default; LIVE untouched).

    Zero-RPC center-mu upgrade on top of ``emos-phys-ai-v4.6.2b+aicon+wn3`` (sigma M0 untouched, tau=1.00):
    1. Flat ``wn3_gee_weight=0.62`` (captures >100% of 4-segment causal gain with 1 parameter).
    2. Strictly causal post-WN3 ``AR(1)`` on ``LOWEST`` ONLY when WN3 applies (``HIGHEST=0.0``, ``LOWEST=0.18``);
       preserves legacy ``use_tsemos_ar1`` (``EU_HIGHEST=0.12``) on ``HIGHEST`` and on ``NO_WN3`` fallback ticks
       for strict 0-diff when WN3 is unavailable.
    3. Strictly causal Hierarchical Empirical-Bayes Ridge on WN3 ``(DTR, spread)`` for ``LOWEST ONLY``
       (``lambda_station=30``, ``lambda_prior=200``, clean 0-diff fallback when DTR/spread absent).
    All 3 center shifts propagate through ``post_blend_shift_c`` into Intraday Layer 3 (Lesson C-1).
    """
    base_cfg = (
        deepcopy(base_model.config_json)
        if (base_model is not None and base_model.config_json)
        else deepcopy(V4_6_2B_CANONICAL_CONFIG)
    )
    cfg = {**base_cfg, **V4_6_2B_AICON_WN3_C2_OPT_IN_OVERRIDES}
    return ModelVersionRecord(
        model_version="emos-phys-ai-v4.6.2b+aicon+wn3+c2",
        model_type=base_model.model_type if base_model is not None else "emos_student_t",
        description=(
            "V4.6.2b + AICON + WN3 + C2 Zero-RPC Center-Mu (opt-in): flat 0.62 WN3 weight + "
            "post-WN3 AR(1) on LOWEST when WN3 applies (legacy EU_HIGHEST AR1 & NO_WN3 0-diff preserved) + "
            "Hierarchical EB DTR+spread corrector on LOWEST ONLY, sigma untouched (tau=1.00), Lesson C-1 preserved"
        ),
        feature_schema_hash="emos-phys-ai-v4.6.2b+aicon+wn3+c2-20261225",
        config_json=cfg,
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v5_beta1_model_manifest(
    base_model: ModelVersionRecord | None = None,
    *,
    created_at_utc: datetime | None = None,
) -> ModelVersionRecord:
    """Return the opt-in ``emos-phys-ai-v5-beta1`` experimental prototype manifest (inactive by default; LIVE untouched).

    Combines 3 independently verified zero-new-RPC upgrades on top of LIVE ``emos-phys-ai-v4.6.2b+aicon+wn3``
    (sharing the untouched LIVE ``gee_wn3_0p05deg_warmstart_2026-12-22.json``):
    1. ``C2_LOWEST``: keeps ``HIGHEST`` WN3 weight at exact LIVE ``0.50``; upgrades ``LOWEST`` to ``0.62`` +
       post-WN3 ``AR(1)=0.18`` + Hierarchical EB Ridge on ``(DTR, spread)`` via isolated sidecar warmstart.
    2. One-sided ``WN3 Tail-Guard`` on ``HIGHEST ONLY``: ``sigma = max(sigma_M0, 0.75 * wn3_std)``
       (zero compression below M0, clean 0-diff fallback when ``p10/p90`` absent/NaN).
    3. ``US Midnight Cold-Front Anchor Guard``: on ``US HIGHEST`` when ensemble peaks ``< 06:00`` local with
       daytime (``09..18``) drop ``>= 2.0 C``, drops daytime-only ``NBP/NBM/NWS`` anchors while keeping 24h ``LAMP``.
    """
    base_cfg = (
        deepcopy(base_model.config_json)
        if (base_model is not None and base_model.config_json)
        else deepcopy(V4_6_2B_CANONICAL_CONFIG)
    )
    cfg = {**base_cfg, **V5_BETA1_OPT_IN_OVERRIDES}
    return ModelVersionRecord(
        model_version="emos-phys-ai-v5-beta1",
        model_type=base_model.model_type if base_model is not None else "emos_student_t",
        description=(
            "V5-Beta1 Prototype (opt-in): LIVE aicon+wn3 (HI 0.50) + C2_LOWEST (0.62/AR1/EB DTR+spread via isolated sidecar) "
            "+ One-Sided WN3 Tail-Guard on HIGHEST (tau=0.75, sigma>=M0) + US Midnight Cold-Front Anchor Guard"
        ),
        feature_schema_hash="emos-phys-ai-v5-beta1-20261226",
        config_json=cfg,
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def builtin_opt_in_model_manifest(
    model_version: str,
    existing_models: Mapping[str, ModelVersionRecord] | None = None,
) -> ModelVersionRecord | None:
    """Resolve an opt-in code-defined ModelVersionRecord without mutating LIVE DB."""
    if model_version == "emos-phys-ai-v4.6.2b+wn3":
        base = existing_models.get("emos-phys-ai-v4.6.2b") if existing_models else None
        return v4_6_2b_wn3_model_manifest(base_model=base)
    if model_version == "emos-phys-ai-v4.6.2b+aicon+wn3":
        base = existing_models.get("emos-phys-ai-v4.6.2b") if existing_models else None
        return v4_6_2b_aicon_wn3_model_manifest(base_model=base)
    if model_version == "emos-phys-ai-v4.6.2b+aicon+wn3+c2":
        base = existing_models.get("emos-phys-ai-v4.6.2b") if existing_models else None
        return v4_6_2b_aicon_wn3_c2_model_manifest(base_model=base)
    if model_version == "emos-phys-ai-v5-beta1":
        base = existing_models.get("emos-phys-ai-v4.6.2b") if existing_models else None
        return v5_beta1_model_manifest(base_model=base)
    if model_version == "emos-phys-ai-v4.6.3a":
        base = existing_models.get("emos-phys-ai-v4.6.2b") if existing_models else None
        return v4_6_3a_model_manifest(base_model=base)
    if model_version == "emos-phys-ai-v4.6.3a+wn3":
        base = existing_models.get("emos-phys-ai-v4.6.2b") if existing_models else None
        return v4_6_3a_wn3_model_manifest(base_model=base)
    return None
