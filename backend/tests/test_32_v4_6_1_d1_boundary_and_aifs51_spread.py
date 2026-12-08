"""TDD tests for v4.6.1 Premarket D-1 evening METAR boundary conditioning & aifs51-only AI spread."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    EnsembleSnapshot,
    MetarObservation,
    Polarity,
    WeatherEvent,
)
from weather_quant.probability.engine import EnsembleProbabilityEngine
from weather_quant.probability.student_t_emos import extract_ai_ensemble_daily_std_c


def _make_event(icao: str, local_day: date, polarity: Polarity) -> WeatherEvent:
    st = get_station(icao)
    assert st is not None
    return WeatherEvent(
        event_id=f"ev-{icao.lower()}-{polarity.value.lower()}",
        slug=f"ev-{icao.lower()}",
        title=f"{polarity.value} temp",
        url="https://polymarket.com/event/test",
        station=st,
        local_date=local_day,
        polarity=polarity,
        remark_tenths_enabled=False,
        unit="C",
        buckets=[
            Bucket(bucket_id="b0", market_id="m0", token_id="t0", label="17°C or below", lower_bound=None, upper_bound=17.0, unit="C", outcome_index=0),
            Bucket(bucket_id="b1", market_id="m1", token_id="t1", label="18°C", lower_bound=18.0, upper_bound=18.0, unit="C", outcome_index=1),
            Bucket(bucket_id="b2", market_id="m2", token_id="t2", label="19°C", lower_bound=19.0, upper_bound=19.0, unit="C", outcome_index=2),
            Bucket(bucket_id="b3", market_id="m3", token_id="t3", label="20°C", lower_bound=20.0, upper_bound=20.0, unit="C", outcome_index=3),
            Bucket(bucket_id="b4", market_id="m4", token_id="t4", label="21°C or higher", lower_bound=21.0, upper_bound=None, unit="C", outcome_index=4),
        ],
        active=True,
        discovered_at_utc=datetime(2026, 12, 5, 6, 0, tzinfo=timezone.utc),
    )


def test_premarket_d1_boundary_lifts_highest_midnight_warm_front() -> None:
    """When D-1 23:00 local METAR is 21C while NWP forecasts 18C, D-1 boundary shifts mass to >=21C."""
    ev = _make_event("RKPK", date(2026, 12, 6), Polarity.HIGHEST)
    tz = ZoneInfo(ev.station.timezone)
    # 2026-12-05 23:30 KST = 30m before midnight of 2026-12-06
    dec_time = datetime(2026, 12, 5, 23, 30, tzinfo=tz).astimezone(timezone.utc)
    obs_time = datetime(2026, 12, 5, 23, 0, tzinfo=tz).astimezone(timezone.utc)

    ens_start = datetime(2026, 12, 5, 18, 0, tzinfo=tz).astimezone(timezone.utc)
    ts_list = [ens_start + timedelta(hours=h) for h in range(36)]
    ens = EnsembleSnapshot(
        event_id=ev.event_id,
        station_icao="RKPK",
        fetched_at_utc=dec_time - timedelta(hours=2),
        ingested_at_utc=dec_time - timedelta(hours=2),
        models=["ecmwf_ifs025"],
        member_count=10,
        hourly_timestamps_utc=ts_list,
        member_temps_c=[[17.5 + 0.1 * i] * 36 for i in range(10)],
    )
    metar_d1 = MetarObservation(
        station_icao="RKPK",
        observed_at_utc=obs_time,
        ingested_at_utc=obs_time + timedelta(minutes=3),
        raw_report="METAR RKPK 051400Z 20006KT 9999 FEW040 21/15 Q1016",
        temp_c=21.0,
        whole_temp_c=21,
        is_routine=True,
        has_remark_tenths=False,
    )

    eng_base = EnsembleProbabilityEngine(distribution_mode="student_t_cdf", use_premarket_d1_boundary=False)
    eng_d1 = EnsembleProbabilityEngine(distribution_mode="student_t_cdf", use_premarket_d1_boundary=True)

    snap_base = eng_base.compute_probabilities(ev.station, ev, ens, intraday_metars=[metar_d1], clock=VirtualClock(dec_time))
    snap_d1 = eng_d1.compute_probabilities(ev.station, ev, ens, intraday_metars=[metar_d1], clock=VirtualClock(dec_time))

    p_b4_base = next(b.fair_probability for b in snap_base.buckets if b.bucket_id == "b4")
    p_b4_d1 = next(b.fair_probability for b in snap_d1.buckets if b.bucket_id == "b4")
    assert p_b4_base < 0.10
    assert p_b4_d1 > 0.70


def test_ai_spread_aifs51_only_excludes_aigefs() -> None:
    """aifs51_only=True must ignore ncep_aigefs025 spread and return pure 51-member ecmwf_aifs025 std."""
    ens = EnsembleSnapshot(
        event_id="ev-test",
        station_icao="KATL",
        fetched_at_utc=datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc),
        ingested_at_utc=datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc),
        models=["ecmwf_ifs025"],
        member_count=4,
        hourly_timestamps_utc=[datetime(2026, 12, 5, h, 0, tzinfo=timezone.utc) for h in range(24)],
        member_temps_c=[[15.0] * 24 for _ in range(4)],
        metadata={
            "shadow_models": {
                "ensembles": {
                    "ecmwf_aifs025": {"member_count": 51, "daily_max_std_c": {"2026-12-05": 0.90}},
                    "ncep_aigefs025": {"member_count": 31, "daily_max_std_c": {"2026-12-05": 2.40}},
                }
            }
        },
    )
    both = extract_ai_ensemble_daily_std_c(ens, date(2026, 12, 5), Polarity.HIGHEST, aifs51_only=False)
    only51 = extract_ai_ensemble_daily_std_c(ens, date(2026, 12, 5), Polarity.HIGHEST, aifs51_only=True)
    assert both is not None and both > 1.4
    assert only51 is not None and abs(only51 - 0.90) < 1e-6
