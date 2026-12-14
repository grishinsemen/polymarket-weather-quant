"""Tests for Patch B Brain (tsEMOS AR(1), NBP relative spread) & Phase 0 free covariates / 30h freshness."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone

import pytest

from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import TemporalIntegrityError
from weather_quant.domain.models import Bucket, EnsembleSnapshot, Polarity, WeatherEvent
from weather_quant.feeds.direct_nwp import should_refresh_station_ensemble
from weather_quant.feeds.mosmix import parse_mosmix_kml
from weather_quant.feeds.noaa_text import parse_noaa_text_bulletin
from weather_quant.probability.engine import DailyBiasObservation, EnsembleProbabilityEngine
from weather_quant.probability.student_t_emos import (
    compute_nbp_relative_spread_scale,
    compute_tsemos_ar1_shift_c,
)


def test_should_refresh_station_ensemble_covers_h6_to_h1_evening_premarket() -> None:
    us_st = get_station("KDEN")
    assert us_st is not None
    ev = WeatherEvent(
        event_id="evt-kden-d14",
        slug="highest-kden",
        title="Highest in Denver?",
        url="https://polymarket.com/event/test",
        station=us_st,
        local_date=date(2026, 12, 14),
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=False,
        unit="F",
        buckets=[],
        discovered_at_utc=datetime(2026, 12, 12, 0, 0, tzinfo=timezone.utc),
    )
    # 2026-12-14 06:00 UTC = 2026-12-13 23:00 MST (h1 premarket, ~25h before Dec 14 23:59 MST close)
    # Previously >24h triggered 180m far-premarket TTL; now <=30h triggers 45m / :50 cycle refresh!
    now_h1 = datetime(2026, 12, 14, 5, 55, tzinfo=timezone.utc)
    last_fetch = datetime(2026, 12, 14, 4, 40, tzinfo=timezone.utc)  # 75m old (< 180m, > 45m)
    assert (
        should_refresh_station_ensemble(
            station=us_st,
            last_fetched_utc=last_fetch,
            now_utc=now_h1,
            active_events=[ev],
        )
        is True
    )

    # Far premarket (>30h before close, e.g. 40h out) still keeps 180m TTL
    now_far = datetime(2026, 12, 13, 14, 0, tzinfo=timezone.utc)
    last_far = datetime(2026, 12, 13, 13, 0, tzinfo=timezone.utc)  # 60m old < 180m
    assert (
        should_refresh_station_ensemble(
            station=us_st,
            last_fetched_utc=last_far,
            now_utc=now_far,
            active_events=[ev],
        )
        is False
    )


def test_parse_mosmix_kml_extracts_free_atmospheric_covariates() -> None:
    st = get_station("EDDM")
    assert st is not None
    kml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <kml xmlns:dwd="https://opendata.dwd.de/weather/lib/pointforecast_dwd_extension_V1_0.xsd">
      <Document>
        <dwd:IssueTime>2026-12-13T12:00:00Z</dwd:IssueTime>
        <dwd:ForecastTimeSteps>
          <dwd:TimeStep>2026-12-13T12:00:00Z</dwd:TimeStep>
          <dwd:TimeStep>2026-12-14T06:00:00Z</dwd:TimeStep>
          <dwd:TimeStep>2026-12-14T12:00:00Z</dwd:TimeStep>
        </dwd:ForecastTimeSteps>
        <dwd:Forecast dwd:elementName="TTT"><dwd:value>275.15 276.15 280.15</dwd:value></dwd:Forecast>
        <dwd:Forecast dwd:elementName="E_TTT"><dwd:value>1.0 0.9 1.1</dwd:value></dwd:Forecast>
        <dwd:Forecast dwd:elementName="Td"><dwd:value>273.15 274.15 275.15</dwd:value></dwd:Forecast>
        <dwd:Forecast dwd:elementName="FF"><dwd:value>3.0 4.0 6.0</dwd:value></dwd:Forecast>
        <dwd:Forecast dwd:elementName="DD"><dwd:value>90 180 180</dwd:value></dwd:Forecast>
        <dwd:Forecast dwd:elementName="PPPP"><dwd:value>102000 101200 101000</dwd:value></dwd:Forecast>
        <dwd:Forecast dwd:elementName="Neff"><dwd:value>50 80 60</dwd:value></dwd:Forecast>
        <dwd:Forecast dwd:elementName="Rad1h"><dwd:value>200 50 450</dwd:value></dwd:Forecast>
      </Document>
    </kml>
    """
    res = parse_mosmix_kml(kml, station=st, target_local_date=date(2026, 12, 14))
    assert res is not None
    atmo = res.metadata.get("atmo_covariates")
    assert isinstance(atmo, dict)
    assert atmo["wind_speed_mean_ms"] == pytest.approx(5.0, abs=1e-2)
    assert atmo["wind_dir_sin"] == pytest.approx(0.0, abs=1e-3)
    assert atmo["wind_dir_cos"] == pytest.approx(-1.0, abs=1e-3)
    assert atmo["cloud_cover_mean"] == pytest.approx(70.0, abs=1e-2)
    assert atmo["pressure_msl_mean_hpa"] == pytest.approx(1011.0, abs=1e-2)
    assert atmo["pressure_msl_tendency_24h"] == pytest.approx(-9.0, abs=1e-2)
    assert atmo["shortwave_rad_sum_kj_m2"] == pytest.approx(500.0, abs=1e-1)
    assert 50.0 < atmo["relative_humidity_mean"] < 95.0


def test_parse_noaa_nbs_extracts_free_atmospheric_covariates() -> None:
    st = get_station("KDEN")
    assert st is not None
    raw = """
KDEN    NBM  NBS GUIDANCE    12/14/2026  0000 UTC
 UTC  06 09 12 15 18 21 00
 TMP  32 30 32 40 46 44 38
 DPT  22 20 22 24 26 24 22
 SKY  20 40 60 80 40 20 10
 WDR  27 27 27 27 27 27 27
 WSP  10 10 10 10 10 10 10
"""
    res = parse_noaa_text_bulletin(raw, station=st, target_local_date=date(2026, 12, 14))
    assert res is not None
    atmo = res.metadata.get("atmo_covariates")
    assert isinstance(atmo, dict)
    assert atmo["wind_speed_mean_ms"] == pytest.approx(5.144, abs=0.02)
    assert atmo["wind_dir_sin"] == pytest.approx(-1.0, abs=1e-3)  # 270 deg -> sin=-1
    assert atmo["wind_dir_cos"] == pytest.approx(0.0, abs=1e-3)
    assert atmo["cloud_cover_mean"] > 15.0
    assert 30.0 < atmo["relative_humidity_mean"] < 90.0


def test_tsemos_ar1_shift_is_causal_clipped_and_segment_selective() -> None:
    dec_time = datetime(2026, 12, 14, 5, 0, tzinfo=timezone.utc)
    obs_prev = DailyBiasObservation(
        local_date=date(2026, 12, 13),
        forecast_extreme_c=5.0,
        observed_extreme_c=7.5,  # +2.5C raw error
        observed_at_utc=datetime(2026, 12, 14, 4, 0, tzinfo=timezone.utc),
        is_routine=True,
    )
    # LOWEST default phi=0.18, station_bias=0.5 -> debiased resid=+2.0 -> shift=+0.36
    shift_low = compute_tsemos_ar1_shift_c(
        recent_bias_obs=[obs_prev],
        station_bias_c=0.5,
        event_local_date=date(2026, 12, 14),
        decision_time=dec_time,
        segment_key="LOWEST",
        strict_temporal=True,
    )
    assert shift_low == pytest.approx(0.36, abs=1e-6)

    # US_HIGHEST default phi=0.0 -> zero shift
    shift_us = compute_tsemos_ar1_shift_c(
        recent_bias_obs=[obs_prev],
        station_bias_c=0.5,
        event_local_date=date(2026, 12, 14),
        decision_time=dec_time,
        segment_key="US_HIGHEST",
        strict_temporal=True,
    )
    assert shift_us == 0.0

    # Future observation rejected strictly
    obs_future = DailyBiasObservation(
        local_date=date(2026, 12, 13),
        forecast_extreme_c=5.0,
        observed_extreme_c=7.5,
        observed_at_utc=datetime(2026, 12, 14, 6, 0, tzinfo=timezone.utc),
        is_routine=True,
    )
    with pytest.raises(TemporalIntegrityError):
        compute_tsemos_ar1_shift_c(
            recent_bias_obs=[obs_future],
            station_bias_c=0.0,
            event_local_date=date(2026, 12, 14),
            decision_time=dec_time,
            segment_key="LOWEST",
            strict_temporal=True,
        )


def test_nbp_relative_spread_scale_is_variance_neutral_and_us_highest_only() -> None:
    def _ens(p10: float, p90: float) -> EnsembleSnapshot:
        return EnsembleSnapshot(
            event_id="e1",
            station_icao="KDEN",
            fetched_at_utc=datetime(2026, 12, 13, 20, 0, tzinfo=timezone.utc),
            ingested_at_utc=datetime(2026, 12, 13, 20, 0, tzinfo=timezone.utc),
            models=[],
            member_count=0,
            hourly_timestamps_utc=[],
            member_temps_c=[],
            metadata={"mos_anchors_by_date": {"2026-12-14": {"nbp_high_p10_c": p10, "nbp_high_p90_c": p90}}},
        )

    # At reference span 2.78C -> exact 1.0
    assert compute_nbp_relative_spread_scale(
        ensemble=_ens(10.0, 12.78), polarity=Polarity.HIGHEST, region="US", local_date=date(2026, 12, 14)
    ) == pytest.approx(1.0, abs=1e-4)

    # Wide frontal day (span 5.56C = 2x ref) -> > 1.0
    wide = compute_nbp_relative_spread_scale(
        ensemble=_ens(8.0, 13.56), polarity=Polarity.HIGHEST, region="US", local_date=date(2026, 12, 14)
    )
    assert 1.20 < wide <= 1.35

    # Calm day (span 1.39C = 0.5x ref) -> < 1.0
    calm = compute_nbp_relative_spread_scale(
        ensemble=_ens(10.0, 11.39), polarity=Polarity.HIGHEST, region="US", local_date=date(2026, 12, 14)
    )
    assert 0.75 <= calm < 0.85

    # Non-US or LOWEST -> strictly 1.0
    assert compute_nbp_relative_spread_scale(
        ensemble=_ens(8.0, 14.0), polarity=Polarity.HIGHEST, region="EU", local_date=date(2026, 12, 14)
    ) == 1.0
    assert compute_nbp_relative_spread_scale(
        ensemble=_ens(8.0, 14.0), polarity=Polarity.LOWEST, region="US", local_date=date(2026, 12, 14)
    ) == 1.0
