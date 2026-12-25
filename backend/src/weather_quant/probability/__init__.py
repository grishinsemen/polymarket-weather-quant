"""Three-layer ensemble probability engine and Open-Meteo ensemble client."""

from __future__ import annotations

from weather_quant.probability.engine import (
    DEFAULT_MODEL_VERSION,
    DailyBiasObservation,
    EnsembleProbabilityEngine,
    get_latest_event_probability_snapshot,
    list_latest_event_probability_snapshots,
    list_station_routine_metars,
    save_event_probability_snapshot,
)
from weather_quant.probability.ensemble_fetcher import (
    DEFAULT_ENSEMBLE_MODELS,
    OPEN_METEO_ENSEMBLE_URL,
    EnsembleFetcherPort,
    OpenMeteoEnsembleFetcher,
)
from weather_quant.probability.manifests import (
    V4_6_2B_AICON_WN3_C2_OPT_IN_OVERRIDES,
    V4_6_2B_AICON_WN3_OPT_IN_OVERRIDES,
    V4_6_2B_WN3_OPT_IN_OVERRIDES,
    V4_6_3A_OPT_IN_OVERRIDES,
    V4_6_3A_WN3_OPT_IN_OVERRIDES,
    V5_BETA1_OPT_IN_OVERRIDES,
    builtin_opt_in_model_manifest,
    v4_6_2b_aicon_wn3_c2_model_manifest,
    v4_6_2b_aicon_wn3_model_manifest,
    v4_6_2b_wn3_model_manifest,
    v4_6_3a_model_manifest,
    v4_6_3a_wn3_model_manifest,
    v5_beta1_model_manifest,
)

__all__ = [
    "DEFAULT_ENSEMBLE_MODELS",
    "DEFAULT_MODEL_VERSION",
    "OPEN_METEO_ENSEMBLE_URL",
    "V4_6_2B_AICON_WN3_C2_OPT_IN_OVERRIDES",
    "V4_6_2B_AICON_WN3_OPT_IN_OVERRIDES",
    "V4_6_2B_WN3_OPT_IN_OVERRIDES",
    "V4_6_3A_OPT_IN_OVERRIDES",
    "V4_6_3A_WN3_OPT_IN_OVERRIDES",
    "V5_BETA1_OPT_IN_OVERRIDES",
    "DailyBiasObservation",
    "EnsembleFetcherPort",
    "EnsembleProbabilityEngine",
    "OpenMeteoEnsembleFetcher",
    "builtin_opt_in_model_manifest",
    "get_latest_event_probability_snapshot",
    "list_latest_event_probability_snapshots",
    "list_station_routine_metars",
    "save_event_probability_snapshot",
    "v4_6_2b_aicon_wn3_c2_model_manifest",
    "v4_6_2b_aicon_wn3_model_manifest",
    "v4_6_2b_wn3_model_manifest",
    "v4_6_3a_model_manifest",
    "v4_6_3a_wn3_model_manifest",
    "v5_beta1_model_manifest",
]
