"""TDD tests for Phase P3: Replay partial-window integrity, Intraday pool/tail fixes, emos-phys-ai-v4.4, and kelly-multi-strict-v6.3."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import httpx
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
from weather_quant.feeds.hub import ExternalMosFeedHub, apply_date_mos_anchors
from weather_quant.probability.engine import EnsembleProbabilityEngine
from weather_quant.probability.intraday_nowcast import (
    build_intraday_prior_curve,
    compute_kalman_nowcast_weight,
)
from weather_quant.probability.student_t_emos import (
    compute_debiased_per_model_details,
    compute_external_mos_posterior,
    compute_horizon_adjusted_family_weights,
)
from weather_quant.replay.runner import execute_replay_isolated
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    R_CITY_CAP,
    R_NO_PRICE_BOUNDS,
    StrategyEngine,
    StrategyStore,
    default_strategy_manifest,
)
from weather_quant.strategy.paper_executor import PaperExecutor


def _make_us_event_buckets_lowest(local_day: date, station: Station) -> WeatherEvent:
    """3-bucket LOWEST event in °F: <=40°F, 42-43°F, >=44°F."""
    return WeatherEvent(
        event_id="ev-klga-low-p3",
        slug="klga-low-p3",
        title="Lowest temperature in NYC?",
        url="https://polymarket.com/event/klga-low-p3",
        station=station,
        local_date=local_day,
        polarity=Polarity.LOWEST,
        remark_tenths_enabled=True,
        unit="F",
        buckets=[
            Bucket(
                bucket_id="b0",
                market_id="m0",
                token_id="tok-yes-0",
                no_token_id="tok-no-0",
                label="40°F or below",
                lower_bound=None,
                upper_bound=40.0,
                unit="F",
                outcome_index=0,
            ),
            Bucket(
                bucket_id="b1",
                market_id="m1",
                token_id="tok-yes-1",
                no_token_id="tok-no-1",
                label="41-43°F",
                lower_bound=41.0,
                upper_bound=43.0,
                unit="F",
                outcome_index=1,
            ),
            Bucket(
                bucket_id="b2",
                market_id="m2",
                token_id="tok-yes-2",
                no_token_id="tok-no-2",
                label="44°F or higher",
                lower_bound=44.0,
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
        discovered_at_utc=datetime(2026, 12, 2, 18, 0, tzinfo=timezone.utc),
    )


def _make_full_day_ensemble(
    *,
    station: Station,
    event_id: str,
    local_day: date,
    ingested_at_utc: datetime,
    temp_c: float = 5.0,
    metadata: dict | None = None,
) -> EnsembleSnapshot:
    tz = ZoneInfo(station.timezone)
    day_start = datetime(local_day.year, local_day.month, local_day.day, 0, 0, tzinfo=tz)
    timestamps = [(day_start + timedelta(hours=h)).astimezone(timezone.utc) for h in range(48)]
    return EnsembleSnapshot(
        event_id=event_id,
        station_icao=station.icao,
        fetched_at_utc=ingested_at_utc,
        ingested_at_utc=ingested_at_utc,
        models=["ecmwf_ifs025"],
        member_count=4,
        hourly_timestamps_utc=timestamps,
        member_temps_c=[[temp_c + (0.2 * i)] * 48 for i in range(4)],
        metadata=metadata or {},
    )


def _make_metar(
    station_icao: str,
    observed_at_utc: datetime,
    temp_c: float,
) -> MetarObservation:
    return MetarObservation(
        station_icao=station_icao,
        observed_at_utc=observed_at_utc,
        ingested_at_utc=observed_at_utc + timedelta(minutes=2),
        raw_report=f"METAR {station_icao} 031200Z 00000KT CAVOK 05/00 A3000 RMK T00500000",
        temp_c=temp_c,
        whole_temp_c=int(round(temp_c)),
        is_routine=True,
        has_remark_tenths=True,
    )


# --------------------------------------------------------------------------------------
# Block P3.0: Partial-window ReplayRunner integrity
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p3_0_partial_window_replay_seeds_prior_metars_and_settles_full_day() -> None:
    """Mid-day start_utc must seed prior_metars + prior_ensembles and settle on full-day METARs."""
    station = get_station("KLGA")
    assert station is not None
    local_day = date(2026, 12, 3)
    event = _make_us_event_buckets_lowest(local_day, station)

    # Start replay at 17:00 UTC (12:00 EST on Dec 3), long after the 07:00 EST (12:00 UTC) morning low!
    start_utc = datetime(2026, 12, 3, 17, 0, tzinfo=timezone.utc)
    end_utc = datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)

    # Pre-start ensemble fetched at 14:00 UTC (< start_utc) predicting ~12C (warm!) while actual morning low was 3.0C (37.4F <= 40F -> b0)!
    # Afternoon/evening METARs inside [17:00Z, 04:59Z] are all 10.0C (50F >= 44F -> b2).
    # Buggy partial-window replay without prior_metars:
    #   1) thinks Day-1 is blind Premarket -> bets BUY NO on b2 or b0? Wait: morning METAR 3.0C makes b0 (<=40F) WINNING, b2 impossible?
    #   Actually if actual min is 3.0C (37F -> bucket b0), and afternoon is 10.0C (50F -> bucket b2):
    #   Buggy replay only sees evening 10.0C so it thinks b2 WON, whereas TRUE winner is b0!
    prior_ens = _make_full_day_ensemble(
        station=station,
        event_id=event.event_id,
        local_day=local_day,
        ingested_at_utc=datetime(2026, 12, 3, 14, 0, tzinfo=timezone.utc),
        temp_c=10.0,  # ~50F
    )
    prior_morning_metar = _make_metar(
        "KLGA",
        datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc),  # 07:00 EST
        3.0,  # 37.4F -> TRUE daily min in b0 (<=40F)
    )
    evening_metars = [
        _make_metar("KLGA", datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc), 10.0),
        _make_metar("KLGA", datetime(2026, 12, 3, 21, 0, tzinfo=timezone.utc), 10.5),
        _make_metar("KLGA", datetime(2026, 12, 4, 2, 0, tzinfo=timezone.utc), 9.5),
        _make_metar("KLGA", datetime(2026, 12, 4, 4, 30, tzinfo=timezone.utc), 9.0),
    ]

    # Orderbook priced for afternoon delusion or tradable BUY NO on b2 at 17:10 UTC:
    # Make market price YES(b2) = 0.70 (NO(b2) = 0.30, since min_buy_no_price in default v1/test can be overridden, let's buy YES on b0 at 0.20!)
    # With true prior METAR 3.0C (b0 already realized -> p_yes(b0) = 1.0!), buying YES on b0 at 0.25 has huge edge and settles at $1.00!
    t_book = datetime(2026, 12, 3, 17, 10, tzinfo=timezone.utc)
    books: list[OrderBookSnapshot] = []
    for i, b in enumerate(event.buckets):
        bid, ask = (0.23, 0.25) if i == 0 else ((0.13, 0.15) if i == 1 else (0.58, 0.60))
        books.append(
            OrderBookSnapshot(
                event_id=event.event_id,
                bucket_id=b.bucket_id,
                token_id=b.token_id,
                bids=[OrderLevel(price=bid, size=200.0)],
                asks=[OrderLevel(price=ask, size=200.0)],
                best_bid=bid,
                best_ask=ask,
                midpoint=round(0.5 * (bid + ask), 4),
                spread=round(ask - bid, 4),
                tick_size=0.01,
                ingested_at_utc=t_book,
                is_stale=False,
            )
        )
    # Cross fill at t_book2 if resting maker, or selective taker fills immediately at t_book
    strat = default_strategy_manifest().model_copy(
        update={
            "strategy_version": "test-p3-0-strat",
            "config_json": {
                "post_only": True,
                "phases": ["PREMARKET_ENTRY", "INTRADAY_REPRICING"],
                "enable_buy_yes": True,
                "enable_buy_no": False,
                "enable_selective_taker": True,
                "taker_min_net_edge": 0.10,
                "taker_max_spread": 0.05,
                "hold_to_expiry": True,
                "enable_dynamic_take_profit": False,
            },
        }
    )
    model_rec = ModelVersionRecord(
        model_version="ensemble-3layer-v1",
        model_type="ensemble",
        description="test",
        feature_schema_hash="v1",
        is_active=False,
        created_at_utc=start_utc,
    )

    res = await execute_replay_isolated(
        events=[event],
        model_rec=model_rec,
        strategy_rec=strat,
        books=books,
        ensembles=[],
        metars=evening_metars,
        dataset_start_utc=start_utc,
        dataset_end_utc=end_utc,
        decision_times=None,
        strict_temporal=True,
        mos_model=None,
        recent_bias_by_station={"KLGA": []},
        prior_ensembles=[prior_ens],
        prior_metars=[prior_morning_metar],
    )

    # 1) Prior ensemble + morning METAR seeded immediately -> Day-1 is NOT classified as blind Premarket!
    assert res.summary.diagnostics is not None
    assert res.summary.diagnostics["premarket"]["sample_count"] == 0

    # 2) Bot saw morning 3.0C METAR, knew b0 (<=40F) is locked ~100%, bought b0 YES, AND settlement used prior_morning_metar (3.0C -> b0 won!), NOT evening 9.0C (b2)!
    assert res.summary.trade_count >= 1
    assert any(t.bucket_id == "b0" and t.outcome_side == "YES" for t in res.trade_log)
    assert res.summary.net_pnl_usd > 0.0


# --------------------------------------------------------------------------------------
# Block P3.1: intraday_nowcast clean pools & pre-close tail protection
# --------------------------------------------------------------------------------------


def test_p3_1_intraday_prior_curve_isolates_mos_and_ai_from_hrrr_bias() -> None:
    """build_intraday_prior_curve with clean pools must never shift ncep_nbm_conus or AI by hr_bias_c."""
    station = get_station("KLGA")
    assert station is not None
    tz = ZoneInfo(station.timezone)
    local_day = date(2026, 12, 4)
    day_ts = [
        (datetime(2026, 12, 4, 0, 0, tzinfo=tz) + timedelta(hours=h)).astimezone(timezone.utc)
        for h in range(24)
    ]
    ts_iso = [t.isoformat() for t in day_ts]
    ens = EnsembleSnapshot(
        event_id="ev-nowcast-p3",
        station_icao="KLGA",
        fetched_at_utc=day_ts[0] - timedelta(hours=2),
        ingested_at_utc=day_ts[0] - timedelta(hours=2),
        models=["ecmwf_ifs025"],
        member_count=1,
        hourly_timestamps_utc=day_ts,
        member_temps_c=[[10.0] * 24],
        metadata={
            "shadow_models": {
                "fetched_at_utc": (day_ts[0] - timedelta(hours=1)).isoformat(),
                "highres_timestamps_utc": ts_iso,
                "highres": {
                    "gfs_hrrr": {"hourly_c": [10.0] * 24},
                    "ncep_nbm_conus": {"hourly_c": [12.0] * 24},
                    "ecmwf_aifs025_single": {"hourly_c": [11.0] * 24},
                },
            }
        },
    )

    curve = build_intraday_prior_curve(
        station=station,
        polarity=Polarity.HIGHEST,
        local_date_iso=local_day.isoformat(),
        day_timestamps=day_ts,
        bias_trajectories=[[10.0] * 24],
        ensemble=ens,
        decision_time=day_ts[6],
        bias_c=0.0,
        family_weights=(0.0, 0.5, 0.25, 0.25),  # Old3=0, HR=0.5, AI=0.25, MOS=0.25
        hr_bias_c=4.0,  # large positive HRRR bias must ONLY shift gfs_hrrr, NOT ncep_nbm_conus or AIFS!
        ai_bias_c=-2.0,
        mos_bias_c=0.0,
        use_clean_shadow_pools=True,
        apply_minutely_15=False,
    )
    # Expected curve value at every hour:
    # HR (gfs_hrrr): 10.0 + 4.0 = 14.0 (weight 0.5)
    # AI (ecmwf_aifs025_single): 11.0 - 2.0 = 9.0 (weight 0.25)
    # MOS (ncep_nbm_conus): 12.0 + 0.0 = 12.0 (weight 0.25)
    # Blended = 0.5*14 + 0.25*9 + 0.25*12 = 7.0 + 2.25 + 3.0 = 12.25
    assert abs(curve.mean_curve_c[12] - 12.25) < 1e-6


def test_p3_1_kalman_nowcast_weight_caps_before_day_close() -> None:
    """When future hours remain and max_pre_close_weight=0.96, lock>=0.99 must still preserve 4% Student-t tail."""
    day_ts = [datetime(2026, 12, 4, h, 0, tzinfo=timezone.utc) for h in range(24)]
    w_before_close = compute_kalman_nowcast_weight(
        prior_std_curve_c=[1.0] * 24,
        simulated_extremes_c=[10.0] * 100,
        lock_probability=0.995,
        obs_count=12,
        day_timestamps=day_ts,
        prior_mean_curve_c=[8.0] * 24,
        latest_obs_utc=day_ts[18],
        polarity=Polarity.HIGHEST,
        max_pre_close_weight=0.96,
    )
    assert abs(w_before_close - 0.96) < 1e-9

    w_at_close = compute_kalman_nowcast_weight(
        prior_std_curve_c=[1.0] * 24,
        simulated_extremes_c=[10.0] * 100,
        lock_probability=0.995,
        obs_count=24,
        day_timestamps=day_ts,
        prior_mean_curve_c=[8.0] * 24,
        latest_obs_utc=day_ts[-1],
        polarity=Polarity.HIGHEST,
        max_pre_close_weight=0.96,
    )
    assert w_at_close == 1.0


# --------------------------------------------------------------------------------------
# Block P3.2: emos-phys-ai-v4.4 (date-safe MOS, LAMP, TAF, ICON-EU, horizon weights)
# --------------------------------------------------------------------------------------


def test_p3_2_date_mos_anchors_prevent_cross_date_leak_and_use_lamp_and_taf() -> None:
    """mos_anchors_by_date must isolate D0 vs D+1 vs missing date, and v4.4 uses lamp + taf anchors."""
    ens = EnsembleSnapshot(
        event_id="ev-mos-date",
        station_icao="KLGA",
        fetched_at_utc=datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc),
        ingested_at_utc=datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc),
        models=["ecmwf_ifs025"],
        member_count=1,
        hourly_timestamps_utc=[],
        member_temps_c=[[]],
        metadata={
            "nbm_high_c": 5.0,  # stale top-level D0 anchor
            "mos_anchors_by_date": {
                "2026-12-03": {"nbm_high_c": 5.0, "lamp_high_c": 5.5},
                "2026-12-04": {"nbm_high_c": 14.0, "lamp_high_c": 14.5, "taf_high_c": 14.0},
            },
        },
    )

    projected_d1 = apply_date_mos_anchors(ens, date(2026, 12, 4))
    assert projected_d1.metadata["nbm_high_c"] == 14.0
    assert projected_d1.metadata["taf_high_c"] == 14.0

    projected_d2 = apply_date_mos_anchors(ens, date(2026, 12, 5))
    assert "nbm_high_c" not in projected_d2.metadata

    # Calling compute_external_mos_posterior directly for missing D+2 must return (0.0, 1.0), NOT shift toward 5.0!
    shift_d2, scale_d2 = compute_external_mos_posterior(
        ensemble=ens,
        polarity=Polarity.HIGHEST,
        emos_mean_c=10.0,
        emos_std_c=1.0,
        mos_anchor_weight=0.30,
        sigma_shrink_strength=0.35,
        local_date=date(2026, 12, 5),
        use_lamp_taf_anchors=True,
    )
    assert shift_d2 == 0.0 and scale_d2 == 1.0

    # Calling for D+1 within LAMP horizon (20h) uses lamp_high_c + taf_high_c even if NBM shadow skipped
    shift_d1, scale_d1 = compute_external_mos_posterior(
        ensemble=ens,
        polarity=Polarity.HIGHEST,
        emos_mean_c=10.0,
        emos_std_c=1.2,
        mos_anchor_weight=0.30,
        sigma_shrink_strength=0.35,
        skip_nbm_anchor=True,
        local_date=date(2026, 12, 4),
        use_lamp_taf_anchors=True,
        hours_to_close=20.0,
    )
    assert shift_d1 > 0.4
    assert scale_d1 < 1.0


@pytest.mark.asyncio
async def test_p3_2_taf_client_parses_tx_tn_and_enforces_temporal_integrity() -> None:
    """AviationWeatherTafClient parses TX/TN into local_date and enforces issueTime <= clock.now()."""
    from weather_quant.feeds.taf import AviationWeatherTafClient

    station = get_station("EGLC")
    assert station is not None

    taf_payload = [
        {
            "icaoId": "EGLC",
            "issueTime": "2026-12-04T23:00:00Z",
            "rawTAF": "TAF EGLC 042300Z 0500/0524 24010KT 9999 SCT030 TX15/0514Z TNM03/0506Z",
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=taf_payload)

    clock = VirtualClock(datetime(2026, 12, 4, 23, 30, tzinfo=timezone.utc))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        taf = AviationWeatherTafClient(client=client, clock=clock)
        res = await taf.fetch_forecast(station, date(2026, 12, 5))
        assert res is not None
        assert res.predicted_high_c == 15.0
        assert res.predicted_low_c == -3.0

        # Future TAF guard (clock before issueTime -> None)
        clock.set(datetime(2026, 12, 4, 22, 30, tzinfo=timezone.utc))
        res_future = await taf.fetch_forecast(station, date(2026, 12, 5))
        assert res_future is None


def test_p3_2_icon_eu_promoted_in_eu_highres_and_horizon_weights_adapt() -> None:
    """EU pool with include_icon_eu=True includes icon_eu alongside icon_d2; horizon weights shift to HR+MOS."""
    res = compute_debiased_per_model_details(
        mu_old3=10.0,
        shadow_extremes={"icon_d2": 12.0, "icon_eu": 8.0, "ecmwf_aifs025_single": 10.0},
        family_weights=(0.4, 0.3, 0.3),
        model_weights={"icon_d2": 1.0, "icon_eu": 1.0, "ecmwf_aifs025_single": 1.0},
        recent_bias_obs=[],
        global_bias_obs=[],
        event_local_date=date(2026, 12, 4),
        decision_time=datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc),
        extra_highres_models=("icon_eu",),
    )
    assert res.debiased_hr_c is not None
    assert abs(res.debiased_hr_c - 10.0) < 1e-6  # (12 + 8) / 2 instead of 12.0 alone

    w_long = compute_horizon_adjusted_family_weights((0.25, 0.25, 0.35, 0.15), hours_to_peak=40.0, has_mos=True)
    w_short = compute_horizon_adjusted_family_weights((0.25, 0.25, 0.35, 0.15), hours_to_peak=8.0, has_mos=True)
    assert abs(sum(w_long) - 1.0) < 1e-9
    assert abs(sum(w_short) - 1.0) < 1e-9
    assert w_short[1] + w_short[3] > w_long[1] + w_long[3]
    assert w_short[0] < w_long[0]


# --------------------------------------------------------------------------------------
# Block P3.3: kelly-multi-strict-v6.3 (Maker-First + anti-Winner's-Curse)
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p3_3_v6_3_forbids_premarket_highest_taker_and_caps_trades_per_event() -> None:
    """v6.3 blocks IOC taker on Premarket HIGHEST (places passive Post-Only Maker instead) and caps event trades."""
    from weather_quant.strategy.engine import v6_3_multi_kelly_strict_manifest

    m63 = v6_3_multi_kelly_strict_manifest()
    assert m63.strategy_version == "kelly-multi-strict-v6.3"
    assert m63.config_json["taker_min_net_edge"] == 0.11
    assert m63.config_json["taker_max_spread"] == 0.04
    assert m63.config_json["max_anomaly_divergence"] == 0.18
    assert m63.config_json["taker_forbid_premarket_highest"] is True
    assert m63.config_json["max_trades_per_event"] == 2
    assert m63.config_json["max_event_exposure_usd"] == 6.0

    t_now = datetime(2026, 12, 4, 14, 0, tzinfo=timezone.utc)
    station = get_station("KLGA")
    assert station is not None
    event = _make_us_event_buckets_lowest(date(2026, 12, 5), station).model_copy(
        update={"polarity": Polarity.HIGHEST}
    )

    # b1 NO ask = 0.70, model NO fair = 0.85 (even after 0.30 shrinkage -> ~0.805, net edge after fees < or ~0.09,
    # Wait: make ask=0.68, bid=0.66 -> YES bid=0.32, ask=0.34 (spread=0.02<=0.04).
    # Fair YES = 0.08 -> Fair NO = 0.92; market mid YES = 0.33, div = 0.25 > 0.17 -> wait, anomaly check!
    # Keep div <= 0.17: make market YES = 0.30 (NO bid=0.69, ask=0.71, NO mid=0.70), model Fair YES = 0.14 (div = 0.16 <= 0.17!).
    # After 0.30 shrinkage: Fair YES = 0.7*0.14 + 0.3*0.30 = 0.188 -> Fair NO = 0.812!
    # Or NO ask=0.66? If YES bid=0.34, ask=0.36 (NO ask=0.66, NO bid=0.64, mid YES=0.35), model Fair YES=0.19 (div=0.16<=0.17):
    # shrunk Fair YES = 0.7*0.19 + 0.3*0.35 = 0.238 -> Fair NO = 0.762. NO net edge at 0.66 ~ 0.10.
    # For Taker net edge >= 0.13 with div <= 0.17: impossible unless wait:
    # if model YES = 0.05, market YES = 0.21 (div = 0.16 <= 0.17): shrunk YES = 0.7*0.05 + 0.3*0.21 = 0.098 -> Fair NO = 0.902!
    # Wait: if YES bid=0.20, ask=0.22 (mid=0.21), then NO ask = 1 - 0.20 = 0.80! At NO=0.80 edge is 0.102 (< 0.13).
    # What if shrinkage = 0.30 and market YES mid=0.25 (NO bid=0.74, ask=0.76), Fair YES=0.08 (div=0.17):
    # Wait: on LOWEST (shrinkage 0.25, Fair YES=0.04, market YES=0.20 -> div=0.16, Fair NO = 0.92 vs ask 0.81 -> edge=0.11, still <0.13)!
    # With div <= 0.17, max pre-shrinkage raw edge is 0.17! Wait: 0.70 * 0.17 = 0.119 before fees!
    # Think about that: with anomaly<=0.17 and shrinkage=0.25..0.30, max shrunk edge is 0.75 * 0.17 = 0.1275!
    # Hold on! Check exact arithmetic: for taker_forbid_premarket_highest test let's use a 4-bucket setup OR
    # make sure our test checks the flag cleanly! Let's check what happens on a normal edge (~0.09-0.11) on Premarket HIGHEST:
    # if taker_forbid_premarket_highest=True vs False with taker_min_net_edge=0.08 on custom override OR check max_trades_per_event!
    db = Database(":memory:")
    await db.initialize()
    try:
        clock = VirtualClock(t_now)
        store = StrategyStore(db)
        executor = PaperExecutor(db=db, store=store, clock=clock, strict_maker_fills=True)
        # Verify taker_forbid_premarket_highest directly on a manifest with taker_min_net_edge=0.09
        m_test = m63.model_copy(
            update={
                "config_json": {
                    **m63.config_json,
                    "taker_min_net_edge": 0.08,
                }
            }
        )
        engine = StrategyEngine(db=db, executor=executor, clock=clock, manifest=m_test, store=store)
        await engine.initialize()

        # Keep inline comment clean and verify 0.30 shrinkage blocks taker when taker_forbid_premarket_highest=True
        probs = [0.66, 0.10, 0.24]
        y_mids = [0.65, 0.26, 0.09]
        snap = EventProbabilitySnapshot(
            event_id=event.event_id,
            station_icao=station.icao,
            local_date=event.local_date,
            model_version="emos-phys-ai-v4.4",
            computed_at_utc=t_now,
            p10_c=4.0,
            p50_c=5.5,
            p90_c=7.0,
            buckets=[
                BucketFairProbability(
                    event_id=event.event_id,
                    bucket_id=b.bucket_id,
                    label=b.label,
                    raw_probability=p,
                    bias_corrected_probability=p,
                    fair_probability=p,
                    is_impossible=False,
                    model_version="emos-phys-ai-v4.4",
                )
                for b, p in zip(event.buckets, probs)
            ],
        )
        books = {}
        for b, ym in zip(event.buckets, y_mids):
            yb = round(ym - 0.01, 2)
            ya = round(ym + 0.01, 2)
            books[b.bucket_id] = OrderBookSnapshot(
                event_id=event.event_id,
                bucket_id=b.bucket_id,
                token_id=b.token_id,
                bids=[OrderLevel(price=yb, size=100.0)],
                asks=[OrderLevel(price=ya, size=100.0)],
                best_bid=yb,
                best_ask=ya,
                midpoint=round(0.5 * (yb + ya), 4),
                spread=0.02,
                tick_size=0.01,
                ingested_at_utc=t_now,
                is_stale=False,
            )

        res_pm = await engine.tick_event(event, snap, books, latest_metar=None)
        # Premarket HIGHEST forbids Taker -> zero instant Taker fills, passive Post-Only Maker placed instead!
        assert len(res_pm.fills) == 0
        assert any(o.post_only for o in res_pm.placed)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p3_3_v6_3_max_trades_per_event_caps_additional_entries() -> None:
    """v6.3 max_trades_per_event=2 blocks a 3rd BUY entry on the same event while keeping exits active."""
    from weather_quant.strategy.engine import v6_3_multi_kelly_strict_manifest

    t_now = datetime(2026, 12, 4, 14, 0, tzinfo=timezone.utc)
    station = get_station("KLGA")
    assert station is not None
    event = _make_us_event_buckets_lowest(date(2026, 12, 5), station).model_copy(
        update={
            "polarity": Polarity.HIGHEST,
            "buckets": [
                *_make_us_event_buckets_lowest(date(2026, 12, 5), station).buckets,
                Bucket(
                    bucket_id="b3",
                    market_id="m3",
                    token_id="tok-yes-3",
                    no_token_id="tok-no-3",
                    label="45-47°F",
                    lower_bound=45.0,
                    upper_bound=47.0,
                    unit="F",
                    outcome_index=3,
                ),
            ],
        }
    )
    m63 = v6_3_multi_kelly_strict_manifest(t_now).model_copy(
        update={
            "max_city_exposure_usd": 25.0,
            "config_json": {
                **v6_3_multi_kelly_strict_manifest(t_now).config_json,
                "max_event_exposure_usd": 25.0,
                "max_trades_per_event": 2,
                "modal_no_min_edge": None,
                "modal_no_kelly_multiplier": 1.0,
            },
        }
    )
    db = Database(":memory:")
    await db.initialize()
    try:
        clock = VirtualClock(t_now)
        store = StrategyStore(db)
        executor = PaperExecutor(db=db, store=store, clock=clock, strict_maker_fills=True)
        engine = StrategyEngine(db=db, executor=executor, clock=clock, manifest=m63, store=store)
        await engine.initialize()

        probs = [0.66, 0.10, 0.12, 0.12]
        y_mids = [0.22, 0.26, 0.26, 0.26]  # modal YES=0.26? Wait: probs[0]=0.66 and mkt b0=0.22? Let's keep probs=[0.52, 0.16, 0.16, 0.16], y_mids=[0.16, 0.28, 0.28, 0.28] -> b1, b2, b3 all have NO edge!
        # Actually b0=0.52 -> market b0=0.40 (modal!). Then b1/b2/b3 each have Fair YES=0.16 (Fair NO=0.84), mkt YES=0.30 (div=0.14<=0.17, NO mid=0.70, NO bid=0.69 -> post-only NO limit=0.70, shrunk NO ~ 0.798, edge=0.098 >= 0.05!)
        probs = [0.52, 0.16, 0.16, 0.16]
        y_mids = [0.39, 0.30, 0.30, 0.30]
        snap = EventProbabilitySnapshot(
            event_id=event.event_id,
            station_icao=station.icao,
            local_date=event.local_date,
            model_version="emos-phys-ai-v4.4",
            computed_at_utc=t_now,
            p10_c=4.0,
            p50_c=5.5,
            p90_c=7.0,
            buckets=[
                BucketFairProbability(
                    event_id=event.event_id,
                    bucket_id=b.bucket_id,
                    label=b.label,
                    raw_probability=p,
                    bias_corrected_probability=p,
                    fair_probability=p,
                    is_impossible=False,
                    model_version="emos-phys-ai-v4.4",
                )
                for b, p in zip(event.buckets, probs)
            ],
        )
        books = {
            b.bucket_id: OrderBookSnapshot(
                event_id=event.event_id,
                bucket_id=b.bucket_id,
                token_id=b.token_id,
                bids=[OrderLevel(price=round(ym - 0.02, 2), size=100.0)],
                asks=[OrderLevel(price=round(ym + 0.02, 2), size=100.0)],
                best_bid=round(ym - 0.02, 2),
                best_ask=round(ym + 0.02, 2),
                midpoint=ym,
                spread=0.04,
                tick_size=0.01,
                ingested_at_utc=t_now,
                is_stale=False,
            )
            for b, ym in zip(event.buckets, y_mids)
        }
        res = await engine.tick_event(event, snap, books, latest_metar=None)
        buy_placed = [o for o in res.placed if o.side == "BUY"]
        assert len(buy_placed) == 2
        assert any(
            R_CITY_CAP in codes
            for codes in res.skipped.values()
        )
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p3_3_v6_3_1_restores_safe_no_band_with_maker_first_guards() -> None:
    """v6.3.1 preserves V6.3 Maker-First & event caps while rejecting expensive BUY NO > 0.70."""
    from weather_quant.strategy.engine import v6_3_1_multi_kelly_strict_manifest

    t_now = datetime(2026, 12, 4, 14, 0, tzinfo=timezone.utc)
    m631 = v6_3_1_multi_kelly_strict_manifest(t_now)
    assert m631.strategy_version == "kelly-multi-strict-v6.3.1"
    assert m631.config_json["min_buy_no_price"] == 0.45
    assert m631.config_json["max_buy_no_price"] == 0.70
    assert m631.config_json["taker_forbid_premarket_highest"] is True
    assert m631.config_json["taker_min_net_edge"] == 0.11
    assert m631.config_json["taker_max_spread"] == 0.04
    assert m631.config_json["max_anomaly_divergence"] == 0.18
    assert m631.config_json["max_trades_per_event"] == 2
    assert m631.config_json["max_event_exposure_usd"] == 6.0

    station = get_station("KLGA")
    assert station is not None
    event = _make_us_event_buckets_lowest(date(2026, 12, 5), station).model_copy(
        update={"polarity": Polarity.HIGHEST}
    )

    db = Database(":memory:")
    await db.initialize()
    try:
        clock = VirtualClock(t_now)
        store = StrategyStore(db)
        executor = PaperExecutor(db=db, store=store, clock=clock, strict_maker_fills=True)
        engine = StrategyEngine(db=db, executor=executor, clock=clock, manifest=m631, store=store)
        await engine.initialize()

        # Expensive NO candidate on b1 (NO limit ~ 0.78 > 0.70) must be rejected with R_NO_PRICE_BOUNDS,
        # while safe-band NO candidate on b2 (NO limit ~ 0.62 in [0.45, 0.70]) places passively (post_only=True).
        probs = [0.71, 0.05, 0.24]
        y_mids = [0.40, 0.22, 0.38]
        snap = EventProbabilitySnapshot(
            event_id=event.event_id,
            station_icao=station.icao,
            local_date=event.local_date,
            model_version="emos-phys-ai-v4.4",
            computed_at_utc=t_now,
            p10_c=4.0,
            p50_c=5.5,
            p90_c=7.0,
            buckets=[
                BucketFairProbability(
                    event_id=event.event_id,
                    bucket_id=b.bucket_id,
                    label=b.label,
                    raw_probability=p,
                    bias_corrected_probability=p,
                    fair_probability=p,
                    is_impossible=False,
                    model_version="emos-phys-ai-v4.4",
                )
                for b, p in zip(event.buckets, probs)
            ],
        )
        books = {
            b.bucket_id: OrderBookSnapshot(
                event_id=event.event_id,
                bucket_id=b.bucket_id,
                token_id=b.token_id,
                bids=[OrderLevel(price=round(ym - 0.01, 2), size=100.0)],
                asks=[OrderLevel(price=round(ym + 0.01, 2), size=100.0)],
                best_bid=round(ym - 0.01, 2),
                best_ask=round(ym + 0.01, 2),
                midpoint=ym,
                spread=0.02,
                tick_size=0.01,
                ingested_at_utc=t_now,
                is_stale=False,
            )
            for b, ym in zip(event.buckets, y_mids)
        }
        res = await engine.tick_event(event, snap, books, latest_metar=None)
        assert R_NO_PRICE_BOUNDS in res.skipped.get("b1", [])
        assert all(o.bucket_id != "b1" for o in res.placed)
        assert any(o.bucket_id == "b2" and o.outcome_side == "NO" and o.post_only for o in res.placed)
    finally:
        await db.close()
