"""Tests for Phase 0.4 DWD ICON-D2-EPS 20-member shadow collector and Phase 1 Brain-b modules."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from weather_quant.discovery.stations import STATION_CATALOG
from weather_quant.domain.clock import VirtualClock
from weather_quant.feeds.direct_nwp import (
    DWD_ICON_D2_EPS_BASE,
    ICON_D2_DOMAIN_STATIONS,
    DirectNwpShadowFeed,
    DwdIconD2EpsShadowClient,
    aggregate_icon_d2_eps_daily,
    build_dwd_icon_d2_eps_coord_url,
    build_dwd_icon_d2_eps_url,
    extract_unstructured_2m_temps_c,
    match_unstructured_grid_stations,
)


def test_dwd_icon_d2_eps_url_builders() -> None:
    cyc = datetime(2026, 12, 14, 6, 0, tzinfo=timezone.utc)
    assert (
        build_dwd_icon_d2_eps_url(cyc, 1, 12, param="TMAX_2M")
        == f"{DWD_ICON_D2_EPS_BASE}/TMAX_2M/r/2026-12-14T06%3A00/e/01/s/PT012H00M.grib2"
    )
    assert (
        build_dwd_icon_d2_eps_url(cyc, 20, 48, param="TMIN_2M")
        == f"{DWD_ICON_D2_EPS_BASE}/TMIN_2M/r/2026-12-14T06%3A00/e/20/s/PT048H00M.grib2"
    )
    assert (
        build_dwd_icon_d2_eps_coord_url(cyc, coord="CLAT")
        == f"{DWD_ICON_D2_EPS_BASE}/CLAT/r/2026-12-14T06%3A00/e/01/s/PT000H00M.grib2"
    )
    assert (
        build_dwd_icon_d2_eps_coord_url(cyc, coord="CLON")
        == f"{DWD_ICON_D2_EPS_BASE}/CLON/r/2026-12-14T06%3A00/e/01/s/PT000H00M.grib2"
    )
    assert "EPWA" not in ICON_D2_DOMAIN_STATIONS
    assert {"EDDM", "EHAM", "LFPB", "LFPG", "LIMC", "LOWW", "LSZH", "EGLC"}.issubset(ICON_D2_DOMAIN_STATIONS)


def test_match_unstructured_grid_stations_rejects_out_of_domain_epwa() -> None:
    eddm = STATION_CATALOG["EDDM"]
    eglc = STATION_CATALOG["EGLC"]
    epwa = STATION_CATALOG["EPWA"]

    # Synthetic icosahedral cells near EDDM and EGLC, easternmost cell stops at lon 19.5 (EPWA is 20.97)
    cell_lats = np.array([eddm.lat + 0.005, eglc.lat - 0.004, 52.16], dtype=np.float64)
    cell_lons = np.array([eddm.lon + 0.005, eglc.lon + 0.003, 19.50], dtype=np.float64)

    matched = match_unstructured_grid_stations(cell_lats, cell_lons, [eddm, eglc, epwa], max_dist_km=10.0)
    assert "EDDM" in matched and matched["EDDM"][0] == 0 and matched["EDDM"][1] < 2.0
    assert "EGLC" in matched and matched["EGLC"][0] == 1 and matched["EGLC"][1] < 2.0
    assert "EPWA" not in matched


def test_extract_unstructured_2m_temps_filters_dwd_9999_sentinel() -> None:
    station_indices = {"EDDM": (0, 0.8), "EGLC": (1, 1.1), "LIMC": (2, 0.4)}
    values = np.array([278.15, 9999.0, float("nan")], dtype=np.float64)
    out = extract_unstructured_2m_temps_c(values, station_indices)
    assert out == {"EDDM": 5.0}


def test_aggregate_icon_d2_eps_daily_computes_20_member_distribution() -> None:
    eddm = STATION_CATALOG["EDDM"]
    cyc = datetime(2026, 12, 14, 0, 0, tzinfo=timezone.utc)
    fetched = datetime(2026, 12, 14, 1, 15, tzinfo=timezone.utc)

    # 20 members across 6h steps covering Dec 14 (steps 6, 12, 18, 24) and Dec 15 (steps 30, 36, 42, 48)
    tmax: dict[int, dict[int, float]] = {}
    tmin: dict[int, dict[int, float]] = {}
    for mem in range(1, 21):
        offset = (mem - 10.5) * 0.1  # spread centered around 0
        tmax[mem] = {
            6: 3.0 + offset,
            12: 7.5 + offset,
            18: 8.0 + offset,  # Dec 14 daily peak
            24: 4.0 + offset,
            30: 2.5 + offset,
            36: 6.5 + offset,
            42: 7.0 + offset,  # Dec 15 daily peak
            48: 3.5 + offset,
        }
        tmin[mem] = {
            6: 1.0 + offset,  # Dec 14 daily min
            12: 3.0 + offset,
            18: 4.5 + offset,
            24: 2.0 + offset,
            30: 0.5 + offset,  # Dec 15 daily min
            36: 2.0 + offset,
            42: 3.0 + offset,
            48: 1.5 + offset,
        }

    agg = aggregate_icon_d2_eps_daily(eddm, cyc, tmax, tmin, fetched_at_utc=fetched)
    assert agg is not None
    assert agg["model"] == "dwd_icon_d2_eps"
    assert agg["source_latency_min"] == 75.0
    d14 = agg["by_date"]["2026-12-14"]
    d15 = agg["by_date"]["2026-12-15"]
    assert d14["high_member_count"] == 20
    assert d14["low_member_count"] == 20
    assert abs(d14["high_mean_c"] - 8.0) < 1e-3
    assert abs(d14["low_mean_c"] - 1.0) < 1e-3
    assert d14["high_p10_c"] < d14["high_mean_c"] < d14["high_p90_c"]
    assert d14["high_std_c"] > 0.5
    assert abs(d15["high_mean_c"] - 7.0) < 1e-3
    assert abs(d15["low_mean_c"] - 0.5) < 1e-3


@pytest.mark.asyncio
async def test_direct_nwp_shadow_feed_attaches_and_caches_icon_d2_eps(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = VirtualClock(datetime(2026, 12, 14, 8, 0, tzinfo=timezone.utc))
    feed = DirectNwpShadowFeed(clock=clock, enabled=True, enable_grib2_decode=True, enable_icon_d2_eps_shadow=True)

    calls = {"eps": 0}

    async def fake_national(st):
        return None

    async def fake_aifs_probe():
        return None

    async def fake_dwd_probe():
        return {
            "model": "dwd_icon_d2",
            "cycle_init_utc": "2026-12-14T06:00:00+00:00",
            "fetched_at_utc": "2026-12-14T08:00:00+00:00",
            "source_latency_min": 120.0,
        }

    async def fake_eps_fetch(cyc, stations, **_kwargs):
        calls["eps"] += 1
        return {
            "EDDM": {"model": "dwd_icon_d2_eps", "cycle_init_utc": cyc.isoformat(), "by_date": {"2026-12-14": {"high_mean_c": 7.5}}},
            "EGLC": {"model": "dwd_icon_d2_eps", "cycle_init_utc": cyc.isoformat(), "by_date": {"2026-12-14": {"high_mean_c": 9.2}}},
        }

    monkeypatch.setattr(feed._national_local, "fetch_hourly", fake_national)
    monkeypatch.setattr(feed._ecmwf_aifs, "probe_latest_cycle", fake_aifs_probe)
    monkeypatch.setattr(feed._dwd_icon_d2, "probe_latest_cycle", fake_dwd_probe)
    monkeypatch.setattr(feed._dwd_icon_d2_eps, "fetch_cycle_daily_ensemble", fake_eps_fetch)

    p_eddm = await feed.get_shadow_payload(STATION_CATALOG["EDDM"])
    p_eglc = await feed.get_shadow_payload(STATION_CATALOG["EGLC"])
    p_epwa = await feed.get_shadow_payload(STATION_CATALOG["EPWA"])

    assert calls["eps"] == 1  # fleet-shared cache across EDDM & EGLC
    assert p_eddm["dwd_icon_d2_eps"]["by_date"]["2026-12-14"]["high_mean_c"] == 7.5
    assert p_eglc["dwd_icon_d2_eps"]["by_date"]["2026-12-14"]["high_mean_c"] == 9.2
    assert "dwd_icon_d2_eps" not in p_epwa
    assert isinstance(feed._dwd_icon_d2_eps, DwdIconD2EpsShadowClient)


def test_atmo_residual_lgb_corrector_strictly_causal_and_bounded() -> None:
    from dataclasses import dataclass
    from datetime import date

    from weather_quant.domain.models import EnsembleSnapshot, Polarity
    from weather_quant.probability.atmo_corrector import (
        DEFAULT_ATMO_LGB_MODEL_PATH,
        build_atmo_feature_vector,
        compute_atmo_residual_lgb_shift_c,
    )
    from weather_quant.probability.engine import EnsembleProbabilityEngine

    assert DEFAULT_ATMO_LGB_MODEL_PATH.exists()

    @dataclass
    class _BiasObs:
        local_date: date
        observed_at_utc: datetime
        observed_temp_c: float
        forecast_extreme_c: float

    st = STATION_CATALOG["KLGA"]
    dec_t = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    ens = EnsembleSnapshot(
        event_id="ev1",
        station_icao="KLGA",
        fetched_at_utc=datetime(2026, 12, 10, 11, 0, tzinfo=timezone.utc),
        ingested_at_utc=datetime(2026, 12, 10, 11, 1, tzinfo=timezone.utc),
        models=["ecmwf_ifs025"],
        member_count=1,
        hourly_timestamps_utc=[datetime(2026, 12, 11, 18, 0, tzinfo=timezone.utc)],
        member_temps_c=[[10.0]],
        metadata={
            "cloud_cover": [80.0, 90.0],
            "cloud_cover_timestamps_utc": [
                "2026-12-11T15:00:00+00:00",
                "2026-12-11T18:00:00+00:00",
            ],
            "model_spread_c": 1.2,
            "mos_anchors_by_date": {
                "2026-12-11": {
                    "nbm_atmo_wind_speed_mean_ms": 5.0,
                    "nbm_atmo_wind_dir_sin": 0.5,
                    "nbm_atmo_wind_dir_cos": -0.866,
                }
            },
        },
    )
    # Include one valid past obs and one future obs (must be ignored!)
    obs_list = [
        _BiasObs(date(2026, 12, 9), datetime(2026, 12, 10, 5, 0, tzinfo=timezone.utc), 12.0, 10.5),
        _BiasObs(date(2026, 12, 10), datetime(2026, 12, 11, 5, 0, tzinfo=timezone.utc), 25.0, 10.0),
    ]

    x = build_atmo_feature_vector(
        station=st,
        local_date=date(2026, 12, 11),
        polarity=Polarity.HIGHEST,
        ensemble=ens,
        base_mu_c=10.0,
        raw_std_c=1.1,
        peak_utc=datetime(2026, 12, 11, 18, 0, tzinfo=timezone.utc),
        recent_bias_obs=obs_list,
        station_bias_c=0.2,
        decision_time=dec_t,
    )
    assert x.shape == (1, 20)
    assert abs(float(x[0, 0]) - 85.0) < 1e-3  # cloud_cover_mean
    assert abs(float(x[0, 1]) - 1.3) < 1e-3   # lag1_res = (12.0 - 10.5) - 0.2 (ignored Dec 10 future obs!)
    assert abs(float(x[0, 15]) - 18.0) < 1e-3  # 5.0 m/s -> 18.0 km/h

    shift = compute_atmo_residual_lgb_shift_c(
        station=st,
        local_date=date(2026, 12, 11),
        polarity=Polarity.HIGHEST,
        ensemble=ens,
        base_mu_c=10.0,
        raw_std_c=1.1,
        peak_utc=datetime(2026, 12, 11, 18, 0, tzinfo=timezone.utc),
        recent_bias_obs=obs_list,
        station_bias_c=0.2,
        decision_time=dec_t,
        weight=0.5,
        clip_c=1.0,
    )
    assert -1.0 <= shift <= 1.0
    assert shift != 0.0

    # Verify strict default=False gating in EnsembleProbabilityEngine
    eng_default = EnsembleProbabilityEngine.from_model_config({})
    assert eng_default.use_atmo_residual_lgb is False
    eng_on = EnsembleProbabilityEngine.from_model_config({"use_atmo_residual_lgb": True, "atmo_residual_weight": 0.4})
    assert eng_on.use_atmo_residual_lgb is True
    assert eng_on.atmo_residual_weight == 0.4

