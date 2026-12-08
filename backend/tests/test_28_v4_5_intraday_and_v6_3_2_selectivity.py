"""TDD tests for P0 #1 (emos-phys-ai-v4.5 intraday nowcast) and P1 #3 (kelly-multi-strict-v6.3.2 selectivity)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    BucketFairProbability,
    EnsembleSnapshot,
    EventProbabilitySnapshot,
    MetarObservation,
    ModelVersionRecord,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.probability.engine import EnsembleProbabilityEngine
from weather_quant.probability.intraday_nowcast import (
    build_intraday_prior_curve,
    extract_ai_ensemble_hourly_std_curve,
    extract_intraday_metar_features,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    R_HIGH_MAE_STATION_GUARD,
    StrategyEngine,
    StrategyStore,
    v6_3_1_multi_kelly_strict_manifest,
    v6_3_2_multi_kelly_strict_manifest,
)
from weather_quant.strategy.paper_executor import PaperExecutor


def _make_highest_event(local_day: date, station: Station, *, event_id: str = "ev-katl-hi") -> WeatherEvent:
    return WeatherEvent(
        event_id=event_id,
        slug=event_id,
        title=f"Highest temperature in {station.city}?",
        url=f"https://polymarket.com/event/{event_id}",
        station=station,
        local_date=local_day,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        unit="F",
        buckets=[
            Bucket(
                bucket_id="b0",
                market_id="m0",
                token_id="tok-yes-0",
                no_token_id="tok-no-0",
                label="50°F or below",
                lower_bound=None,
                upper_bound=50.0,
                unit="F",
                outcome_index=0,
            ),
            Bucket(
                bucket_id="b1",
                market_id="m1",
                token_id="tok-yes-1",
                no_token_id="tok-no-1",
                label="51-53°F",
                lower_bound=51.0,
                upper_bound=53.0,
                unit="F",
                outcome_index=1,
            ),
            Bucket(
                bucket_id="b2",
                market_id="m2",
                token_id="tok-yes-2",
                no_token_id="tok-no-2",
                label="54°F or higher",
                lower_bound=54.0,
                upper_bound=None,
                unit="F",
                outcome_index=2,
            ),
        ],
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc),
    )


def _make_diurnal_ensemble(
    *,
    station: Station,
    event_id: str,
    local_day: date,
    ingested_at_utc: datetime,
    peak_c: float = 12.0,
    metadata: dict | None = None,
) -> EnsembleSnapshot:
    tz = ZoneInfo(station.timezone)
    day_start = datetime(local_day.year, local_day.month, local_day.day, 0, 0, tzinfo=tz)
    timestamps = [(day_start + timedelta(hours=h)).astimezone(timezone.utc) for h in range(24)]
    # Smooth diurnal curve peaking at 14:00 local time
    base_curve = [peak_c - 6.0 * abs(h - 14) / 14.0 for h in range(24)]
    member_temps = [[t + (i - 1.5) * 0.6 for t in base_curve] for i in range(4)]
    return EnsembleSnapshot(
        event_id=event_id,
        station_icao=station.icao,
        fetched_at_utc=ingested_at_utc,
        ingested_at_utc=ingested_at_utc,
        models=["ecmwf_ifs025"],
        member_count=4,
        hourly_timestamps_utc=timestamps,
        member_temps_c=member_temps,
        metadata=metadata or {},
    )


def _make_metar(station_icao: str, observed_at_utc: datetime, temp_c: float) -> MetarObservation:
    return MetarObservation(
        station_icao=station_icao,
        observed_at_utc=observed_at_utc,
        ingested_at_utc=observed_at_utc + timedelta(minutes=2),
        raw_report=f"METAR {station_icao} 031200Z 00000KT CAVOK 10/05 A3000 RMK T01000050",
        temp_c=temp_c,
        whole_temp_c=int(round(temp_c)),
        is_routine=True,
        has_remark_tenths=True,
    )


# --------------------------------------------------------------------------------------
# Block 1: P0 #1 (emos-phys-ai-v4.5 intraday nowcast upgrades)
# --------------------------------------------------------------------------------------


def test_extract_ai_hourly_std_and_blend_in_prior_curve() -> None:
    """AI hourly_std_c from shadow_models.ensembles should be extracted and blended when weight > 0."""
    station = get_station("KATL")
    assert station is not None
    local_day = date(2026, 12, 3)
    ingested = datetime(2026, 12, 3, 6, 0, tzinfo=timezone.utc)
    base_ens = _make_diurnal_ensemble(
        station=station,
        event_id="ev-katl-hi",
        local_day=local_day,
        ingested_at_utc=ingested,
    )
    iso_ts = [ts.isoformat() for ts in base_ens.hourly_timestamps_utc]
    ai_std_vals = [2.4] * 24
    ens_with_ai = base_ens.model_copy(
        update={
            "metadata": {
                "shadow_models": {
                    "fetched_at_utc": ingested.isoformat(),
                    "ensemble_timestamps_utc": iso_ts,
                    "ensembles": {
                        "ecmwf_aifs025": {
                            "hourly_std_c": ai_std_vals,
                            "member_count": 51,
                        }
                    },
                }
            }
        }
    )

    extracted = extract_ai_ensemble_hourly_std_curve(ens_with_ai, base_ens.hourly_timestamps_utc)
    assert extracted is not None
    assert len(extracted) == 24
    assert all(abs(v - 2.4) < 1e-6 for v in extracted)

    prior_v44 = build_intraday_prior_curve(
        station=station,
        polarity=Polarity.HIGHEST,
        local_date_iso=local_day.isoformat(),
        day_timestamps=base_ens.hourly_timestamps_utc,
        bias_trajectories=base_ens.member_temps_c,
        ensemble=ens_with_ai,
        decision_time=ingested + timedelta(hours=2),
        bias_c=0.0,
        blend_ai_hourly_std_weight=0.0,
    )
    prior_v45 = build_intraday_prior_curve(
        station=station,
        polarity=Polarity.HIGHEST,
        local_date_iso=local_day.isoformat(),
        day_timestamps=base_ens.hourly_timestamps_utc,
        bias_trajectories=base_ens.member_temps_c,
        ensemble=ens_with_ai,
        decision_time=ingested + timedelta(hours=2),
        bias_c=0.0,
        blend_ai_hourly_std_weight=0.50,
    )
    # Base ensemble spread is ~0.67C; blending 50% with 2.4C AI std must increase std_curve_c
    assert sum(prior_v45.std_curve_c) / 24.0 > sum(prior_v44.std_curve_c) / 24.0 + 0.5


def test_skip_legacy_lamp_shift_prevents_double_counting() -> None:
    """skip_legacy_lamp_shift=True must not apply legacy LAMP shift on top of prior curve."""
    station = get_station("KATL")
    assert station is not None
    local_day = date(2026, 12, 3)
    ingested = datetime(2026, 12, 3, 6, 0, tzinfo=timezone.utc)
    ens = _make_diurnal_ensemble(
        station=station,
        event_id="ev-katl-hi",
        local_day=local_day,
        ingested_at_utc=ingested,
        peak_c=12.0,
        metadata={
            "lamp_high_c": 16.0,
            "lamp_low_c": 6.0,
        },
    )

    prior_legacy = build_intraday_prior_curve(
        station=station,
        polarity=Polarity.HIGHEST,
        local_date_iso=local_day.isoformat(),
        day_timestamps=ens.hourly_timestamps_utc,
        bias_trajectories=ens.member_temps_c,
        ensemble=ens,
        decision_time=ingested + timedelta(hours=2),
        bias_c=0.0,
        skip_legacy_lamp_shift=False,
    )
    prior_v45 = build_intraday_prior_curve(
        station=station,
        polarity=Polarity.HIGHEST,
        local_date_iso=local_day.isoformat(),
        day_timestamps=ens.hourly_timestamps_utc,
        bias_trajectories=ens.member_temps_c,
        ensemble=ens,
        decision_time=ingested + timedelta(hours=2),
        bias_c=0.0,
        skip_legacy_lamp_shift=True,
    )
    assert prior_legacy.used_lamp is True
    assert prior_v45.used_lamp is False
    assert max(prior_legacy.mean_curve_c) > max(prior_v45.mean_curve_c) + 0.40
    assert abs(max(prior_v45.mean_curve_c) - 12.0) < 0.05


def test_damped_slope_extrapolation_reduces_overshoot() -> None:
    """v4.5 slope_residual_scale=0.35 + base_trend_decay_hours=1.8 should damp slope_residual and decay."""
    station = get_station("KATL")
    assert station is not None
    local_day = date(2026, 12, 3)
    tz = ZoneInfo(station.timezone)
    ingested = datetime(2026, 12, 3, 6, 0, tzinfo=timezone.utc)
    ens = _make_diurnal_ensemble(
        station=station,
        event_id="ev-katl-hi",
        local_day=local_day,
        ingested_at_utc=ingested,
        peak_c=12.0,
    )
    prior = build_intraday_prior_curve(
        station=station,
        polarity=Polarity.HIGHEST,
        local_date_iso=local_day.isoformat(),
        day_timestamps=ens.hourly_timestamps_utc,
        bias_trajectories=ens.member_temps_c,
        ensemble=ens,
        decision_time=ingested + timedelta(hours=6),
        bias_c=0.0,
    )

    # Rapid warming spike between 10:00 and 12:00 local time
    t10 = datetime(2026, 12, 3, 10, 0, tzinfo=tz).astimezone(timezone.utc)
    t11 = datetime(2026, 12, 3, 11, 0, tzinfo=tz).astimezone(timezone.utc)
    t12 = datetime(2026, 12, 3, 12, 0, tzinfo=tz).astimezone(timezone.utc)
    metars = [
        _make_metar("KATL", t10, 10.0),
        _make_metar("KATL", t11, 12.0),
        _make_metar("KATL", t12, 14.5),
    ]
    obs_temps = [m.temp_c for m in metars]
    feat_v44 = extract_intraday_metar_features(
        valid_obs=metars,
        obs_temps_c=obs_temps,
        day_timestamps=ens.hourly_timestamps_utc,
        prior_mean_curve_c=prior.mean_curve_c,
        station_tz=tz,
        polarity=Polarity.HIGHEST,
        ensemble=ens,
        slope_residual_scale=1.0,
        base_trend_decay_hours=2.5,
    )
    feat_v45 = extract_intraday_metar_features(
        valid_obs=metars,
        obs_temps_c=obs_temps,
        day_timestamps=ens.hourly_timestamps_utc,
        prior_mean_curve_c=prior.mean_curve_c,
        station_tz=tz,
        polarity=Polarity.HIGHEST,
        ensemble=ens,
        slope_residual_scale=0.35,
        base_trend_decay_hours=1.8,
    )
    assert feat_v44.slope_residual_c_per_h > 0.0
    assert feat_v45.slope_residual_c_per_h < feat_v44.slope_residual_c_per_h * 0.5
    assert feat_v45.trend_decay_hours < feat_v44.trend_decay_hours


def test_engine_v45_opt_in_and_post_peak_dynamic_cap() -> None:
    """from_model_config loads use_v4_5_intraday_nowcast and boosts locked post-peak confidence."""
    station = get_station("KATL")
    assert station is not None
    local_day = date(2026, 12, 3)
    tz = ZoneInfo(station.timezone)
    event = _make_highest_event(local_day, station)
    ingested = datetime(2026, 12, 3, 6, 0, tzinfo=timezone.utc)
    # Prior peaks at 11.0C (~51.8F, bucket b1: 51-53F), with uncertainty that bleeds into b2 (>=54F)
    ens = _make_diurnal_ensemble(
        station=station,
        event_id=event.event_id,
        local_day=local_day,
        ingested_at_utc=ingested,
        peak_c=11.0,
    )
    # METARs show peak 11.2C (~52.2F, b1) at 14:00, then strong cooling to 7.0C by 19:00 local (cushion > 4C)
    metars = [
        _make_metar("KATL", datetime(2026, 12, 3, 12, 0, tzinfo=tz).astimezone(timezone.utc), 10.5),
        _make_metar("KATL", datetime(2026, 12, 3, 14, 0, tzinfo=tz).astimezone(timezone.utc), 11.2),
        _make_metar("KATL", datetime(2026, 12, 3, 16, 0, tzinfo=tz).astimezone(timezone.utc), 9.5),
        _make_metar("KATL", datetime(2026, 12, 3, 18, 0, tzinfo=tz).astimezone(timezone.utc), 7.8),
        _make_metar("KATL", datetime(2026, 12, 3, 19, 0, tzinfo=tz).astimezone(timezone.utc), 7.0),
    ]
    decision_utc = datetime(2026, 12, 3, 19, 30, tzinfo=tz).astimezone(timezone.utc)

    base_cfg = {
        "distribution_mode": "student_t_cdf",
        "use_student_t_emos": True,
        "use_intraday_nowcast": True,
        "use_v4_1_censored_max": True,
        "max_pre_close_nowcast_weight": 0.94,
    }
    eng_v44 = EnsembleProbabilityEngine.from_model_config(base_cfg)
    eng_v45 = EnsembleProbabilityEngine.from_model_config(
        {
            **base_cfg,
            "use_v4_5_intraday_nowcast": True,
            "max_pre_close_nowcast_weight": 0.965,
        }
    )
    assert eng_v44.use_v4_5_intraday_nowcast is False
    assert eng_v45.use_v4_5_intraday_nowcast is True

    snap_v44 = eng_v44.compute_probabilities(
        station=station,
        event=event,
        ensemble=ens,
        intraday_metars=metars,
        clock=VirtualClock(decision_utc),
        model_version="emos-phys-ai-v4.4",
    )
    snap_v45 = eng_v45.compute_probabilities(
        station=station,
        event=event,
        ensemble=ens,
        intraday_metars=metars,
        clock=VirtualClock(decision_utc),
        model_version="emos-phys-ai-v4.5",
    )
    p_b1_v44 = next(b.fair_probability for b in snap_v44.buckets if b.bucket_id == "b1")
    p_b1_v45 = next(b.fair_probability for b in snap_v45.buckets if b.bucket_id == "b1")
    assert p_b1_v45 > p_b1_v44
    assert p_b1_v45 >= 0.96


# --------------------------------------------------------------------------------------
# Block 2: P1 #3 (kelly-multi-strict-v6.3.2 OOS station selectivity)
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_v6_3_2_station_guard_applies_only_to_listed_highest_stations() -> None:
    """v6.3.2 must enforce +4c extra edge & 0.35 shrinkage on KATL HIGHEST, but not on KATL LOWEST or KMIA HIGHEST."""
    manifest = v6_3_2_multi_kelly_strict_manifest()
    assert manifest.is_active is False
    assert manifest.strategy_version == "kelly-multi-strict-v6.3.2"
    assert "KATL" in manifest.config_json["high_mae_highest_stations"]
    assert manifest.config_json["high_mae_highest_extra_edge"] == pytest.approx(0.04)
    assert manifest.config_json["high_mae_highest_shrinkage"] == pytest.approx(0.35)

    local_day = date(2026, 12, 3)
    now = datetime(2026, 12, 3, 14, 25, tzinfo=timezone.utc)

    async def _run_single_tick(station_icao: str, polarity: Polarity, strategy_manifest) -> tuple[list, list]:
        db = Database(":memory:")
        await db.initialize()
        try:
            clock = VirtualClock(now)
            store = StrategyStore(db)
            executor = PaperExecutor(db=db, store=store, clock=clock, strict_maker_fills=True)
            engine = StrategyEngine(db=db, executor=executor, clock=clock, manifest=strategy_manifest, store=store)
            await engine.initialize()

            station = get_station(station_icao)
            assert station is not None
            ev = _make_highest_event(local_day, station, event_id=f"ev-{station_icao}-{polarity.value}")
            ev = ev.model_copy(update={"polarity": polarity})

            # v6.3.x is NO-only (enable_buy_yes=False, enable_buy_no=True, NO band [0.45, 0.70]).
            # b0 is modal (model=0.55, mkt=0.48); b2 is non-modal (model YES=0.34 -> NO=0.66,
            # mkt YES mid=0.46 -> NO mid=0.54, NO bid=0.53, NO ask=0.55).
            # Under v6.3.1 (lam=0.30): shrunk NO = 0.624 -> passive NO at 0.54 has edge 0.084 >= 0.05 (PLACED).
            # Under v6.3.2 on KATL HIGHEST (lam=0.35, req_edge=0.09): shrunk NO = 0.618 -> edge < 0.09 (GUARDED).
            probs = EventProbabilitySnapshot(
                event_id=ev.event_id,
                station_icao=station.icao,
                local_date=local_day,
                polarity=polarity,
                model_version="emos-phys-ai-v4.5",
                computed_at_utc=now - timedelta(seconds=5),
                p10_c=9.0,
                p50_c=11.0,
                p90_c=13.0,
                buckets=[
                    BucketFairProbability(
                        event_id=ev.event_id,
                        bucket_id="b0",
                        label="50°F or below",
                        raw_probability=0.56,
                        bias_corrected_probability=0.56,
                        fair_probability=0.56,
                        is_impossible=False,
                        model_version="emos-phys-ai-v4.5",
                    ),
                    BucketFairProbability(
                        event_id=ev.event_id,
                        bucket_id="b1",
                        label="51-53°F",
                        raw_probability=0.11,
                        bias_corrected_probability=0.11,
                        fair_probability=0.11,
                        is_impossible=False,
                        model_version="emos-phys-ai-v4.5",
                    ),
                    BucketFairProbability(
                        event_id=ev.event_id,
                        bucket_id="b2",
                        label="54°F or higher",
                        raw_probability=0.33,
                        bias_corrected_probability=0.33,
                        fair_probability=0.33,
                        is_impossible=False,
                        model_version="emos-phys-ai-v4.5",
                    ),
                ],
            )
            books = {
                "b0": OrderBookSnapshot(
                    event_id=ev.event_id,
                    bucket_id="b0",
                    token_id="tok-yes-0",
                    bids=[OrderLevel(price=0.48, size=100.0)],
                    asks=[OrderLevel(price=0.50, size=100.0)],
                    best_bid=0.48,
                    best_ask=0.50,
                    midpoint=0.49,
                    spread=0.02,
                    tick_size=0.01,
                    ingested_at_utc=now - timedelta(seconds=2),
                ),
                "b1": OrderBookSnapshot(
                    event_id=ev.event_id,
                    bucket_id="b1",
                    token_id="tok-yes-1",
                    bids=[OrderLevel(price=0.05, size=100.0)],
                    asks=[OrderLevel(price=0.07, size=100.0)],
                    best_bid=0.05,
                    best_ask=0.07,
                    midpoint=0.06,
                    spread=0.02,
                    tick_size=0.01,
                    ingested_at_utc=now - timedelta(seconds=2),
                ),
                "b2": OrderBookSnapshot(
                    event_id=ev.event_id,
                    bucket_id="b2",
                    token_id="tok-yes-2",
                    bids=[OrderLevel(price=0.44, size=100.0)],
                    asks=[OrderLevel(price=0.46, size=100.0)],
                    best_bid=0.44,
                    best_ask=0.46,
                    midpoint=0.45,
                    spread=0.02,
                    tick_size=0.01,
                    ingested_at_utc=now - timedelta(seconds=2),
                ),
            }
            res = await engine.tick_event(ev, probs, books)
            audits = await store.list_audit(limit=50, event_id=ev.event_id)
            return res.placed, audits
        finally:
            await db.close()

    # 1. KATL HIGHEST under v6.3.1 places the passive NO order on b2
    placed_v631_katl, audits_v631_katl = await _run_single_tick("KATL", Polarity.HIGHEST, v6_3_1_multi_kelly_strict_manifest())
    assert any(o.bucket_id == "b2" and o.outcome_side == "NO" for o in placed_v631_katl), [
        (a.bucket_id, a.decision, a.reason_codes, a.detail) for a in audits_v631_katl
    ]

    # 2. KATL HIGHEST under v6.3.2 blocks it with R_HIGH_MAE_STATION_GUARD
    placed_v632_katl, audits_v632_katl = await _run_single_tick("KATL", Polarity.HIGHEST, manifest)
    assert not any(o.bucket_id == "b2" and o.outcome_side == "NO" for o in placed_v632_katl)
    assert any(
        a.bucket_id == "b2" and R_HIGH_MAE_STATION_GUARD in a.reason_codes
        for a in audits_v632_katl
    )

    # 3. KATL LOWEST under v6.3.2 is NOT penalized -> still places NO on b2
    placed_v632_katl_low, _ = await _run_single_tick("KATL", Polarity.LOWEST, manifest)
    assert any(o.bucket_id == "b2" and o.outcome_side == "NO" for o in placed_v632_katl_low)

    # 4. KMIA HIGHEST (not in high-MAE list) under v6.3.2 is NOT penalized -> still places NO on b2
    placed_v632_kmia, _ = await _run_single_tick("KMIA", Polarity.HIGHEST, manifest)
    assert any(o.bucket_id == "b2" and o.outcome_side == "NO" for o in placed_v632_kmia)
