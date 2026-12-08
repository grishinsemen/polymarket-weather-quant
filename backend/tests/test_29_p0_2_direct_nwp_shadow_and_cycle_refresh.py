"""TDD tests for P0 #2 direct NWP shadow feed (NWS Hourly Gridpoints, NOAA S3 .idx, cycle-aware refresh)
and v4.5 conservative AI hourly_std_c floor.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import httpx
import pytest

from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import Bucket, EnsembleSnapshot, Polarity, Station, WeatherEvent
from weather_quant.feeds.direct_nwp import (
    DirectNwpShadowFeed,
    NoaaS3IdxProbeClient,
    NwsHourlyGridpointClient,
    build_hrrr_s3_url,
    build_nbm_s3_url,
    parse_grib2_idx,
    parse_nws_hourly_gridpoints,
    should_refresh_station_ensemble,
)
from weather_quant.probability.intraday_nowcast import build_intraday_prior_curve


def _make_event(station: Station, local_day: date) -> WeatherEvent:
    return WeatherEvent(
        event_id=f"ev-{station.icao}-{local_day.isoformat()}",
        slug=f"ev-{station.icao}",
        title="Test event",
        url="https://polymarket.com/event/test",
        station=station,
        local_date=local_day,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        unit="F",
        buckets=[
            Bucket(
                bucket_id="b0",
                market_id="m0",
                token_id="t0",
                no_token_id="n0",
                label="50°F or below",
                lower_bound=None,
                upper_bound=50.0,
                unit="F",
                outcome_index=0,
            ),
        ],
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
    )


def test_parse_grib2_idx_extracts_exact_tmp_2m_byte_range() -> None:
    """NOAA .idx parser must isolate exact TMP:2 m above ground byte range (skipping DPT/UGRD/etc.)."""
    sample_idx = "\n".join(
        [
            "1:0:d=2026120612:REFC:entire atmosphere:1 hour fcst:",
            "70:4123456:d=2026120612:TMP:2 m above ground:1 hour fcst:",
            "71:4201234:d=2026120612:DPT:2 m above ground:1 hour fcst:",
            "72:4280000:d=2026120612:UGRD:10 m above ground:1 hour fcst:",
        ]
    )
    entries = parse_grib2_idx(sample_idx, target_vars=("TMP:2 m above ground",))
    assert len(entries) == 1
    e = entries[0]
    assert e.record_num == 70
    assert e.start_byte == 4123456
    assert e.end_byte == 4201233
    assert e.range_header == "bytes=4123456-4201233"
    assert e.estimated_bytes == 77778


def test_s3_url_builders_for_hrrr_hourly_subh_and_nbm() -> None:
    cyc = datetime(2026, 12, 6, 14, 0, tzinfo=timezone.utc)
    assert build_hrrr_s3_url(cyc, 3, subhourly=False, idx=True) == (
        "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20261206/conus/hrrr.t14z.wrfsfcf03.grib2.idx"
    )
    assert build_hrrr_s3_url(cyc, 3, subhourly=True, idx=True) == (
        "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20261206/conus/hrrr.t14z.wrfsubhf03.grib2.idx"
    )
    assert build_nbm_s3_url(cyc, 6, idx=True) == (
        "https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.20261206/14/core/blend.t14z.core.f006.co.grib2.idx"
    )


def test_cycle_aware_refresh_us_vs_intl_and_far_premarket() -> None:
    """US stations refresh right after :50 UTC mark; INTL after synoptic marks; >24h keeps 180m TTL."""
    us_st = get_station("KATL")
    intl_st = get_station("EGLC")
    assert us_st is not None and intl_st is not None

    near_ev_us = _make_event(us_st, date(2026, 12, 6))
    far_ev_us = _make_event(us_st, date(2026, 12, 8))
    near_ev_intl = _make_event(intl_st, date(2026, 12, 6))

    # 1. US near-premarket/intraday: fetched at 14:20 UTC, now 14:52 UTC (crossed :50, elapsed 32m >= 20m) -> DUE
    assert should_refresh_station_ensemble(
        station=us_st,
        last_fetched_utc=datetime(2026, 12, 6, 14, 20, tzinfo=timezone.utc),
        now_utc=datetime(2026, 12, 6, 14, 52, tzinfo=timezone.utc),
        active_events=[near_ev_us],
    ) is True

    # 2. US near-premarket/intraday: fetched at 14:51 UTC (after :50 mark), now 15:20 UTC (elapsed 29m < 45m, before 15:50) -> NOT DUE
    assert should_refresh_station_ensemble(
        station=us_st,
        last_fetched_utc=datetime(2026, 12, 6, 14, 51, tzinfo=timezone.utc),
        now_utc=datetime(2026, 12, 6, 15, 20, tzinfo=timezone.utc),
        active_events=[near_ev_us],
    ) is False

    # 3. US far premarket (>24h): elapsed 60m < 180m -> NOT DUE
    assert should_refresh_station_ensemble(
        station=us_st,
        last_fetched_utc=datetime(2026, 12, 6, 13, 0, tzinfo=timezone.utc),
        now_utc=datetime(2026, 12, 6, 14, 0, tzinfo=timezone.utc),
        active_events=[far_ev_us],
    ) is False

    # 4. INTL near-premarket: fetched at 09:10 UTC, now 09:50 UTC (crossed 09:45 synoptic mark, elapsed 40m >= 30m) -> DUE
    assert should_refresh_station_ensemble(
        station=intl_st,
        last_fetched_utc=datetime(2026, 12, 6, 9, 10, tzinfo=timezone.utc),
        now_utc=datetime(2026, 12, 6, 9, 50, tzinfo=timezone.utc),
        active_events=[near_ev_intl],
    ) is True


@pytest.mark.asyncio
async def test_direct_nwp_shadow_feed_fetches_nws_hourly_and_s3_probes() -> None:
    """DirectNwpShadowFeed collects NWS forecastHourly + S3 .idx probes cleanly for US and skips INTL."""
    now_u = datetime(2026, 12, 6, 15, 10, tzinfo=timezone.utc)
    clock = VirtualClock(now_u)
    us_st = get_station("KATL")
    intl_st = get_station("EGLC")
    assert us_st is not None and intl_st is not None

    hourly_periods = [
        {
            "startTime": (now_u + timedelta(hours=h)).isoformat(),
            "temperature": 50 + h,
            "temperatureUnit": "F",
        }
        for h in range(12)
    ]

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.weather.gov/points/" in url:
            return httpx.Response(
                200,
                json={"properties": {"forecastHourly": "https://api.weather.gov/gridpoints/FFC/50,86/forecast/hourly"}},
            )
        if "forecast/hourly" in url:
            return httpx.Response(
                200,
                json={
                    "properties": {
                        "updateTime": (now_u - timedelta(minutes=18)).isoformat(),
                        "periods": hourly_periods,
                    }
                },
            )
        if url.endswith(".idx"):
            return httpx.Response(
                200,
                text=(
                    "1:0:d=2026120614:REFC:entire atmosphere:1 hour fcst:\n"
                    "70:100000:d=2026120614:TMP:2 m above ground:1 hour fcst:\n"
                    "71:185000:d=2026120614:DPT:2 m above ground:1 hour fcst:\n"
                ),
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        feed = DirectNwpShadowFeed(clock=clock, client=client, enabled=True)
        # Non-US returns empty shadow payload
        assert await feed.get_shadow_payload(intl_st) == {}

        # US returns NWS hourly + fleet-shared HRRR / HRRR_subh / NBM S3 cycle probes
        payload = await feed.get_shadow_payload(us_st)
        assert "nws_gridpoints_hourly" in payload
        nws_h = payload["nws_gridpoints_hourly"]
        assert len(nws_h["hourly_c"]) == 12
        assert abs(nws_h["source_latency_min"] - 18.0) < 0.2
        assert abs(nws_h["hourly_c"][0] - 10.0) < 0.01  # 50F == 10.0C

        assert "hrrr_s3_cycle" in payload
        assert "hrrr_subh_s3_cycle" in payload
        assert "nbm_s3_cycle" in payload
        assert payload["hrrr_s3_cycle"]["tmp_2m_entries"][0]["bytes"] == 85000


def test_v45_ai_hourly_std_never_narrows_below_old3_spread() -> None:
    """v4.5 AI hourly_std_c blending must use max(s, blended) so underdispersed AI spread never shrinks Old3."""
    station = get_station("KATL")
    assert station is not None
    local_day = date(2026, 12, 6)
    ingested = datetime(2026, 12, 6, 6, 0, tzinfo=timezone.utc)
    day_start = datetime(2026, 12, 6, 5, 0, tzinfo=timezone.utc)
    timestamps = [day_start + timedelta(hours=h) for h in range(24)]
    # Old3 has wide spread (~2.24C); AI has narrow underdispersed spread (0.40C)
    member_temps = [[10.0 + (i - 1.5) * 2.0 for _ in range(24)] for i in range(4)]
    ens = EnsembleSnapshot(
        event_id="ev-katl",
        station_icao="KATL",
        fetched_at_utc=ingested,
        ingested_at_utc=ingested,
        models=["ecmwf_ifs025"],
        member_count=4,
        hourly_timestamps_utc=timestamps,
        member_temps_c=member_temps,
        metadata={
            "shadow_models": {
                "fetched_at_utc": ingested.isoformat(),
                "ensemble_timestamps_utc": [ts.isoformat() for ts in timestamps],
                "ensembles": {
                    "ecmwf_aifs025": {
                        "hourly_std_c": [0.40] * 24,
                        "member_count": 51,
                    }
                },
            }
        },
    )
    prior_v44 = build_intraday_prior_curve(
        station=station,
        polarity=Polarity.HIGHEST,
        local_date_iso=local_day.isoformat(),
        day_timestamps=timestamps,
        bias_trajectories=member_temps,
        ensemble=ens,
        decision_time=ingested + timedelta(hours=1),
        bias_c=0.0,
        blend_ai_hourly_std_weight=0.0,
    )
    prior_v45 = build_intraday_prior_curve(
        station=station,
        polarity=Polarity.HIGHEST,
        local_date_iso=local_day.isoformat(),
        day_timestamps=timestamps,
        bias_trajectories=member_temps,
        ensemble=ens,
        decision_time=ingested + timedelta(hours=1),
        bias_c=0.0,
        blend_ai_hourly_std_weight=0.50,
    )
    for s44, s45 in zip(prior_v44.std_curve_c, prior_v45.std_curve_c):
        assert s45 >= s44 - 1e-9


def test_v46_aligned_calibration_restores_us_nbm_and_skips_asia_mosmix_and_aigefs() -> None:
    """v4.6 must keep US station NBM anchor, skip European MOSMIX/shrinkage in ASIA, and drop ncep_aigefs025."""
    from weather_quant.probability.engine import EnsembleProbabilityEngine
    from weather_quant.probability.student_t_emos import (
        compute_external_mos_posterior,
        extract_shadow_model_extremes_c,
    )

    local_day = date(2026, 12, 6)
    ingested = datetime(2026, 12, 6, 6, 0, tzinfo=timezone.utc)
    timestamps = [datetime(2026, 12, 6, 5, 0, tzinfo=timezone.utc) + timedelta(hours=h) for h in range(24)]
    iso_ts = [ts.isoformat() for ts in timestamps]

    ens = EnsembleSnapshot(
        event_id="ev-test",
        station_icao="KATL",
        fetched_at_utc=ingested,
        ingested_at_utc=ingested,
        models=["ecmwf_ifs025"],
        member_count=2,
        hourly_timestamps_utc=timestamps,
        member_temps_c=[[10.0] * 24, [11.0] * 24],
        metadata={
            "nbm_high_c": 14.0,
            "mosmix_high_c": 18.0,
            "shadow_models": {
                "highres_timestamps_utc": iso_ts,
                "highres": {
                    "ecmwf_aifs025_single": {"hourly_c": [12.0] * 24},
                },
                "ensemble_timestamps_utc": iso_ts,
                "ensembles": {
                    "ecmwf_aifs025": {"hourly_mean_c": [14.0] * 24},
                    "ncep_aigefs025": {"hourly_mean_c": [3.0] * 24},
                },
            },
        },
    )

    # 1. Shadow extraction: v4.6 blends 51-member AIFS (12 & 14 -> 13.0) and drops broken ncep_aigefs025
    ext_v44 = extract_shadow_model_extremes_c(ens, local_day, "America/New_York", Polarity.HIGHEST, use_v4_6_aligned_calibration=False)
    ext_v46 = extract_shadow_model_extremes_c(ens, local_day, "America/New_York", Polarity.HIGHEST, use_v4_6_aligned_calibration=True)
    assert abs(ext_v44["ecmwf_aifs025_single"] - 12.0) < 1e-6
    assert "ncep_aigfs025" in ext_v44
    assert abs(ext_v46["ecmwf_aifs025_single"] - 13.0) < 1e-6
    assert "ncep_aigfs025" not in ext_v46

    # 2. External MOS posterior: on a US station with nbm_high_c=14.0 (no mosmix),
    # v4.4 with skip_nbm_anchor=True returns 0.0, whereas v4.6 restores station nbm_high_c (> 1.0C shift)
    ens_us_only = ens.model_copy(update={"metadata": {"nbm_high_c": 14.0}})
    shift_us_v44, _ = compute_external_mos_posterior(
        ensemble=ens_us_only, polarity=Polarity.HIGHEST, emos_mean_c=10.0, emos_std_c=1.0,
        mos_anchor_weight=0.30, skip_nbm_anchor=True, use_lamp_taf_anchors=True,
        region="US", use_v4_6_aligned_calibration=False,
    )
    shift_us_v46, _ = compute_external_mos_posterior(
        ensemble=ens_us_only, polarity=Polarity.HIGHEST, emos_mean_c=10.0, emos_std_c=1.0,
        mos_anchor_weight=0.30, skip_nbm_anchor=True, use_lamp_taf_anchors=True,
        region="US", use_v4_6_aligned_calibration=True,
    )
    assert abs(shift_us_v44) < 1e-9
    assert shift_us_v46 > 1.0

    # 3. In ASIA_OTHER, v4.6 ignores mosmix_high_c=18.0 and preserves sigma_scale == 1.0
    shift_asia_v46, scale_asia_v46 = compute_external_mos_posterior(
        ensemble=ens, polarity=Polarity.HIGHEST, emos_mean_c=10.0, emos_std_c=1.0,
        mos_anchor_weight=0.30, sigma_shrink_strength=0.25, skip_nbm_anchor=False,
        use_lamp_taf_anchors=True, region="ASIA_OTHER", use_v4_6_aligned_calibration=True,
    )
    assert abs(shift_asia_v46) < 1e-9
    assert abs(scale_asia_v46 - 1.0) < 1e-9

    # 4. Regional shadow model weights load cleanly in EnsembleProbabilityEngine
    eng = EnsembleProbabilityEngine.from_model_config(
        {
            "use_v4_6_aligned_calibration": True,
            "regional_shadow_model_weights": {"EU_LOWEST": {"ncep_aigfs025": 0.08}},
        }
    )
    assert eng.use_v4_6_aligned_calibration is True
    assert eng._model_weights_for_pool("EU_LOWEST")["ncep_aigfs025"] == pytest.approx(0.08)



def test_parse_grib2_idx_excludes_nbm_std_dev_and_v47_direct_nwp_override() -> None:
    """NBM .idx parser must exclude 'ens std dev', and v4.7 direct_nwp must override stale shadow HRRR/NBM."""
    from weather_quant.probability.student_t_emos import extract_shadow_model_extremes_c

    nbm_idx = (
        "132:133246794:d=2026120707:TMP:surface:1 hour fcst:\n"
        "133:133663261:d=2026120707:TMP:2 m above ground:1 hour fcst:\n"
        "134:135717410:d=2026120707:TMP:2 m above ground:1 hour fcst:ens std dev\n"
        "135:137000000:d=2026120707:DPT:2 m above ground:1 hour fcst:\n"
    )
    entries = parse_grib2_idx(nbm_idx, target_vars=("TMP:2 m above ground",))
    assert len(entries) == 1
    assert entries[0].record_num == 133
    assert entries[0].range_header == "bytes=133663261-135717409"

    day_start = datetime(2026, 12, 6, 5, 0, tzinfo=timezone.utc)
    ts_list = [(day_start + timedelta(hours=h)).isoformat() for h in range(24)]
    ens = EnsembleSnapshot(
        event_id="ev-knyc-v47",
        station_icao="KNYC",
        fetched_at_utc=day_start,
        ingested_at_utc=day_start,
        models=["ecmwf_ifs025"],
        member_count=4,
        hourly_timestamps_utc=[day_start + timedelta(hours=h) for h in range(24)],
        member_temps_c=[[10.0] * 24 for _ in range(4)],
        metadata={
            "shadow_models": {
                "highres_timestamps_utc": ts_list,
                "highres": {
                    "gfs_hrrr": {"hourly_c": [12.0] * 24},
                    "ncep_nbm_conus": {"hourly_c": [11.5] * 24},
                },
            },
            "direct_nwp": {
                "hrrr_direct_hourly": {
                    "hourly_timestamps_utc": ts_list[10:20],
                    "hourly_c": [14.8] * 10,
                },
                "nbm_direct_hourly": {
                    "hourly_timestamps_utc": ts_list[10:20],
                    "hourly_c": [14.2] * 10,
                },
            },
        },
    )
    ext_v46 = extract_shadow_model_extremes_c(
        ens, date(2026, 12, 6), "America/New_York", Polarity.HIGHEST,
        use_v4_6_aligned_calibration=True, use_direct_nwp_override=False,
    )
    ext_v47 = extract_shadow_model_extremes_c(
        ens, date(2026, 12, 6), "America/New_York", Polarity.HIGHEST,
        use_v4_6_aligned_calibration=True, use_direct_nwp_override=True,
    )
    assert ext_v46["gfs_hrrr"] == 12.0
    assert ext_v46["ncep_nbm_conus"] == 11.5
    assert ext_v47["gfs_hrrr"] == 14.8
    assert ext_v47["ncep_nbm_conus"] == 14.2


def test_parse_nws_wfo_minmax_extracts_daily_high_and_low() -> None:
    """parse_nws_wfo_minmax must extract human-edited WFO maxTemperature/minTemperature in °C by local date."""
    from weather_quant.feeds.direct_nwp import parse_nws_wfo_minmax

    payload = {
        "properties": {
            "updateTime": "2026-12-07T15:00:00+00:00",
            "maxTemperature": {
                "uom": "wmoUnit:degC",
                "values": [
                    {"validTime": "2026-12-07T12:00:00+00:00/PT13H", "value": 17.222},
                    {"validTime": "2026-12-08T12:00:00+00:00/PT13H", "value": 8.889},
                ],
            },
            "minTemperature": {
                "uom": "wmoUnit:degC",
                "values": [
                    {"validTime": "2026-12-07T08:00:00+00:00/PT6H", "value": 10.556},
                    {"validTime": "2026-12-08T00:00:00+00:00/PT14H", "value": 4.444},
                ],
            },
        }
    }
    parsed = parse_nws_wfo_minmax(
        payload,
        station_tz="America/New_York",
        fetched_at_utc=datetime(2026, 12, 7, 15, 25, tzinfo=timezone.utc),
    )
    assert parsed is not None
    assert parsed["source_latency_min"] == 25.0
    assert parsed["max_c_by_date"]["2026-12-07"] == pytest.approx(17.222, abs=1e-3)
    assert parsed["max_c_by_date"]["2026-12-08"] == pytest.approx(8.889, abs=1e-3)
    assert parsed["min_c_by_date"]["2026-12-07"] == pytest.approx(10.556, abs=1e-3)
    assert parsed["min_c_by_date"]["2026-12-08"] == pytest.approx(4.444, abs=1e-3)

