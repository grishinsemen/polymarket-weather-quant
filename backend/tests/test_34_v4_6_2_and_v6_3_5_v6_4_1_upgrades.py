"""TDD tests for v4.6.2/v4.6.3 Brain upgrades and v6.3.5/v6.4.1 Strategy upgrades."""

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
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    WeatherEvent,
)
from weather_quant.probability.engine import EnsembleProbabilityEngine
from weather_quant.probability.intraday_nowcast import blend_prior_and_nowcast_probs
from weather_quant.probability.student_t_emos import compute_external_mos_posterior
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    StrategyEngine,
    StrategyStore,
    v6_3_3_multi_kelly_strict_manifest,
    v6_3_5_multi_kelly_strict_manifest,
    v6_4_1_multi_kelly_strict_manifest,
)
from weather_quant.strategy.kelly import shrink_probabilities_to_market, solve_multi_outcome_kelly
from weather_quant.strategy.paper_executor import PaperExecutor


def _make_us_event(local_day: date, polarity: Polarity = Polarity.HIGHEST) -> WeatherEvent:
    st = get_station("KLGA")
    assert st is not None
    return WeatherEvent(
        event_id="ev-test-upgrades",
        slug="ev-test-upgrades",
        title="Test Temp",
        url="https://polymarket.com/event/test",
        station=st,
        local_date=local_day,
        polarity=polarity,
        remark_tenths_enabled=True,
        unit="F",
        discovered_at_utc=datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc),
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
                label="41-42°F",
                lower_bound=41.0,
                upper_bound=42.0,
                unit="F",
                outcome_index=1,
            ),
            Bucket(
                bucket_id="b2",
                market_id="m2",
                token_id="tok-yes-2",
                no_token_id="tok-no-2",
                label="43°F or higher",
                lower_bound=43.0,
                upper_bound=None,
                unit="F",
                outcome_index=2,
            ),
        ],
    )


def _book(ev_id: str, b_id: str, tok: str, bid: float, ask: float, now: datetime) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        event_id=ev_id,
        bucket_id=b_id,
        token_id=tok,
        bids=[OrderLevel(price=bid, size=200.0)],
        asks=[OrderLevel(price=ask, size=200.0)],
        best_bid=bid,
        best_ask=ask,
        midpoint=round((bid + ask) / 2.0, 4),
        spread=round(ask - bid, 4),
        tick_size=0.01,
        ingested_at_utc=now - timedelta(seconds=1),
    )


# --------------------------------------------------------------------------------------
# Contour 1 tests (dedupe_nbm_anchor, log-opinion nowcast blend, d1_boundary_corr)
# --------------------------------------------------------------------------------------


def test_dedupe_nbm_anchor_respects_skip_nbm_under_v46_aligned() -> None:
    st = get_station("KLGA")
    assert st is not None
    ens = EnsembleSnapshot(
        event_id="ev-nbm",
        station_icao="KLGA",
        fetched_at_utc=datetime(2026, 12, 5, 6, 0, tzinfo=timezone.utc),
        ingested_at_utc=datetime(2026, 12, 5, 6, 0, tzinfo=timezone.utc),
        models=["ecmwf_ifs025"],
        member_count=1,
        hourly_timestamps_utc=[datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)],
        member_temps_c=[[5.0]],
        metadata={
            "mos_anchors_by_date": {
                "2026-12-05": {
                    "nbm_high_c": 10.0,
                    "taf_high_c": 6.0,
                }
            }
        },
    )
    shift_legacy, _ = compute_external_mos_posterior(
        ensemble=ens,
        polarity=Polarity.HIGHEST,
        emos_mean_c=6.0,
        emos_std_c=1.5,
        mos_anchor_weight=0.28,
        skip_nbm_anchor=True,
        local_date=date(2026, 12, 5),
        region="US",
        use_v4_6_aligned_calibration=True,
        dedupe_nbm_anchor=False,
    )
    shift_deduped, _ = compute_external_mos_posterior(
        ensemble=ens,
        polarity=Polarity.HIGHEST,
        emos_mean_c=6.0,
        emos_std_c=1.5,
        mos_anchor_weight=0.28,
        skip_nbm_anchor=True,
        local_date=date(2026, 12, 5),
        region="US",
        use_v4_6_aligned_calibration=True,
        dedupe_nbm_anchor=True,
    )
    assert shift_legacy > 0.5  # pulled toward nbm_high_c=10.0
    assert abs(shift_deduped) < 1e-6  # nbm skipped, taf_high_c == emos_mean_c == 6.0


def test_log_opinion_nowcast_blend_sharpens_consensus_vs_linear() -> None:
    prior = [0.10, 0.70, 0.20]
    nowcast = [0.05, 0.85, 0.10]
    lin = blend_prior_and_nowcast_probs(
        prior_probs=prior,
        nowcast_probs=nowcast,
        impossible_mask=[False, False, False],
        nowcast_weight=0.5,
        use_log_opinion_pool=False,
    )
    logp = blend_prior_and_nowcast_probs(
        prior_probs=prior,
        nowcast_probs=nowcast,
        impossible_mask=[False, False, False],
        nowcast_weight=0.5,
        use_log_opinion_pool=True,
    )
    assert abs(sum(logp) - 1.0) < 1e-9
    # Geometric mean suppresses disagreeing tails and concentrates consensus mode
    assert logp[1] > lin[1]
    assert logp[0] < lin[0]


def test_d1_boundary_corr_reduces_double_counting_on_highest() -> None:
    ev = _make_us_event(date(2026, 12, 6), Polarity.HIGHEST)
    st = ev.station
    tz = ZoneInfo(st.timezone)
    day_start = datetime(2026, 12, 6, 0, 0, tzinfo=tz)
    hours = [(day_start + timedelta(hours=h - 4)).astimezone(timezone.utc) for h in range(28)]
    # Warm evening (10C at 22:00 D-1) and daytime forecast around 10C
    ens = EnsembleSnapshot(
        event_id=ev.event_id,
        station_icao=st.icao,
        fetched_at_utc=datetime(2026, 12, 6, 1, 0, tzinfo=timezone.utc),
        ingested_at_utc=datetime(2026, 12, 6, 1, 0, tzinfo=timezone.utc),
        models=["ecmwf_ifs025"],
        member_count=4,
        hourly_timestamps_utc=hours,
        member_temps_c=[[6.0 + 0.3 * i] * len(hours) for i in range(4)],
    )
    d1_obs = MetarObservation(
        station_icao=st.icao,
        observed_at_utc=datetime(2026, 12, 6, 2, 0, tzinfo=timezone.utc),  # 21:00 EST (3h before midnight)
        ingested_at_utc=datetime(2026, 12, 6, 2, 2, tzinfo=timezone.utc),
        raw_report="METAR KLGA 060200Z 18008KT 10SM CLR 06/02 A3000 RMK T00610020",
        temp_c=6.1,
        whole_temp_c=6,
        is_routine=True,
        has_remark_tenths=True,
    )
    dec_time = datetime(2026, 12, 6, 3, 0, tzinfo=timezone.utc)
    eng_ind = EnsembleProbabilityEngine.from_model_config(
        {"distribution_mode": "student_t_cdf", "use_premarket_d1_boundary": True, "d1_boundary_corr": 0.0}
    )
    eng_corr = EnsembleProbabilityEngine.from_model_config(
        {"distribution_mode": "student_t_cdf", "use_premarket_d1_boundary": True, "d1_boundary_corr": 0.5}
    )
    p_ind = eng_ind.compute_probabilities(
        station=st, event=ev, ensemble=ens, intraday_metars=[d1_obs], clock=VirtualClock(dec_time), model_version="v461"
    )
    p_corr = eng_corr.compute_probabilities(
        station=st, event=ev, ensemble=ens, intraday_metars=[d1_obs], clock=VirtualClock(dec_time), model_version="v463"
    )
    # Correlated copula gives less extreme upward shift in max CDF (so lower tail/mode keeps more mass than independent product)
    assert p_corr.buckets[0].fair_probability > p_ind.buckets[0].fair_probability


# --------------------------------------------------------------------------------------
# Contour 2 tests (Log-Pool shrinkage, Open-inventory Multi-Kelly, Tick join, FLB v6.4.1)
# --------------------------------------------------------------------------------------


def test_shrink_probabilities_log_opinion_pool_preserves_invalid_mass() -> None:
    model_p = [0.60, 0.30, 0.10]
    mids = [0.40, 0.50, None]
    spreads = [0.02, 0.02, None]
    out = shrink_probabilities_to_market(
        model_p, mids, spreads, lambda_mkt=0.30, use_log_opinion_pool=True
    )
    assert abs(sum(out) - 1.0) < 1e-9
    assert abs(out[2] - 0.10) < 1e-9


def test_multi_outcome_kelly_accounts_for_existing_open_inventory() -> None:
    probs = [0.60, 0.25, 0.15]
    yes_px = [0.50, None, None]
    no_px = [None, 0.70, 0.80]
    y0, n0 = solve_multi_outcome_kelly(probs, yes_px, no_px, max_total_fraction=0.06)
    y1, n1 = solve_multi_outcome_kelly(
        probs,
        yes_px,
        no_px,
        max_total_fraction=0.06,
        open_yes_payouts=[0.10, 0.0, 0.0],
        open_total_cost=0.05,
    )
    # Already holding a $5 YES position on b0 should reduce additional allocation to b0
    assert y1[0] < y0[0]


@pytest.mark.asyncio
async def test_v6_3_5_joins_max_buy_no_price_instead_of_tick_overshoot() -> None:
    """When NO best_bid == max_buy_no_price (0.70), v6.3.3 overshoots to 0.71 and rejects; v6.3.5 joins 0.70."""
    ev = _make_us_event(date(2026, 12, 5), Polarity.HIGHEST)
    now = datetime(2026, 12, 5, 3, 20, tzinfo=timezone.utc)
    probs = EventProbabilitySnapshot(
        event_id=ev.event_id,
        station_icao="KLGA",
        local_date=date(2026, 12, 5),
        polarity=Polarity.HIGHEST,
        model_version="emos-phys-ai-v4.6.2",
        computed_at_utc=now - timedelta(seconds=2),
        p10_c=4.0,
        p50_c=5.0,
        p90_c=6.0,
        buckets=[
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b0", label="40°F or below",
                raw_probability=0.75, bias_corrected_probability=0.75, fair_probability=0.75,
                is_impossible=False, model_version="emos-phys-ai-v4.6.2",
            ),
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b1", label="41-42°F",
                raw_probability=0.10, bias_corrected_probability=0.10, fair_probability=0.10,
                is_impossible=False, model_version="emos-phys-ai-v4.6.2",
            ),
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b2", label="43°F or higher",
                raw_probability=0.15, bias_corrected_probability=0.15, fair_probability=0.15,
                is_impossible=False, model_version="emos-phys-ai-v4.6.2",
            ),
        ],
    )
    # b2 YES bid=0.28, ask=0.30 -> NO best_bid = 0.70 (exact max_buy_no_price!), NO best_ask = 0.72
    books = {
        "b0": _book(ev.event_id, "b0", "tok-yes-0", 0.61, 0.63, now),
        "b1": _book(ev.event_id, "b1", "tok-yes-1", 0.08, 0.10, now),
        "b2": _book(ev.event_id, "b2", "tok-yes-2", 0.28, 0.30, now),
    }

    async def _run(manifest):
        db = Database(":memory:")
        await db.initialize()
        try:
            clock = VirtualClock(now)
            store = StrategyStore(db)
            ex = PaperExecutor(db=db, store=store, clock=clock, strict_maker_fills=True)
            eng = StrategyEngine(db=db, executor=ex, clock=clock, manifest=manifest, store=store)
            await eng.initialize()
            ex.register_event(ev)
            res = await eng.tick_event(ev, probs, books)
            return res.placed
        finally:
            await db.close()

    placed_633 = await _run(v6_3_3_multi_kelly_strict_manifest(now))
    assert not any(o.bucket_id == "b2" for o in placed_633)

    placed_635 = await _run(v6_3_5_multi_kelly_strict_manifest(now))
    assert any(o.bucket_id == "b2" and o.outcome_side == "NO" and abs(o.limit_price - 0.70) < 1e-6 for o in placed_635)


@pytest.mark.asyncio
async def test_v6_4_1_shoulder_buy_yes_and_flb_no_band() -> None:
    """v6.4.1 buys passive YES on shoulder adjacent to >=0.50 mode in 3-10h pre-peak window, and buys NO in [0.20, 0.45]."""
    kmia = get_station("KMIA")
    assert kmia is not None
    ev = _make_us_event(date(2026, 12, 5), Polarity.HIGHEST).model_copy(update={"station": kmia})
    # KMIA local peak=15:00 EST (=20:00 UTC). At 14:15 UTC (09:15 EST, outside :49-:01 blackout), hours_to_peak = 5.75h
    now = datetime(2026, 12, 5, 14, 15, tzinfo=timezone.utc)

    async def _run(probs_list: list[BucketFairProbability], books_dict: dict[str, OrderBookSnapshot]):
        probs = EventProbabilitySnapshot(
            event_id=ev.event_id,
            station_icao="KMIA",
            local_date=date(2026, 12, 5),
            polarity=Polarity.HIGHEST,
            model_version="emos-phys-ai-v4.6.2",
            computed_at_utc=now - timedelta(seconds=2),
            p10_c=20.0,
            p50_c=22.0,
            p90_c=24.0,
            buckets=probs_list,
        )
        db = Database(":memory:")
        await db.initialize()
        try:
            clock = VirtualClock(now)
            store = StrategyStore(db)
            ex = PaperExecutor(db=db, store=store, clock=clock, strict_maker_fills=True)
            eng = StrategyEngine(db=db, executor=ex, clock=clock, manifest=v6_4_1_multi_kelly_strict_manifest(now), store=store)
            await eng.initialize()
            ex.register_event(ev)
            res = await eng.tick_event(ev, probs, books_dict)
            return res.placed
        finally:
            await db.close()

    # Case A: 3-10h pre-peak shoulder BUY YES adjacent to >=0.50 crowd mode
    placed_a = await _run(
        [
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b0", label="40°F or below",
                raw_probability=0.57, bias_corrected_probability=0.57, fair_probability=0.57,
                is_impossible=False, model_version="emos-phys-ai-v4.6.2",
            ),
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b1", label="41-42°F",
                raw_probability=0.38, bias_corrected_probability=0.38, fair_probability=0.38,
                is_impossible=False, model_version="emos-phys-ai-v4.6.2",
            ),
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b2", label="43°F or higher",
                raw_probability=0.05, bias_corrected_probability=0.05, fair_probability=0.05,
                is_impossible=False, model_version="emos-phys-ai-v4.6.2",
            ),
        ],
        {
            "b0": _book(ev.event_id, "b0", "tok-yes-0", 0.73, 0.75, now),
            "b1": _book(ev.event_id, "b1", "tok-yes-1", 0.19, 0.21, now),
            "b2": _book(ev.event_id, "b2", "tok-yes-2", 0.05, 0.07, now),
        },
    )
    assert any(o.bucket_id == "b1" and o.outcome_side == "YES" and o.post_only for o in placed_a)

    # Case B: FLB BUY NO in [0.20, 0.45] against an overconfident crowd favorite (b0 mid 0.62 -> NO 0.38)
    # at 2h before peak (18:15 UTC = 13:15 EST, outside 3-10h shoulder window)
    now_b = datetime(2026, 12, 5, 18, 15, tzinfo=timezone.utc)
    probs_b = EventProbabilitySnapshot(
        event_id=ev.event_id,
        station_icao="KMIA",
        local_date=date(2026, 12, 5),
        polarity=Polarity.HIGHEST,
        model_version="emos-phys-ai-v4.6.2",
        computed_at_utc=now_b - timedelta(seconds=2),
        p10_c=20.0,
        p50_c=22.0,
        p90_c=24.0,
        buckets=[
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b0", label="40°F or below",
                raw_probability=0.46, bias_corrected_probability=0.46, fair_probability=0.46,
                is_impossible=False, model_version="emos-phys-ai-v4.6.2",
            ),
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b1", label="41-42°F",
                raw_probability=0.27, bias_corrected_probability=0.27, fair_probability=0.27,
                is_impossible=False, model_version="emos-phys-ai-v4.6.2",
            ),
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b2", label="43°F or higher",
                raw_probability=0.27, bias_corrected_probability=0.27, fair_probability=0.27,
                is_impossible=False, model_version="emos-phys-ai-v4.6.2",
            ),
        ],
    )
    books_b = {
        "b0": _book(ev.event_id, "b0", "tok-yes-0", 0.61, 0.63, now_b),
        "b1": _book(ev.event_id, "b1", "tok-yes-1", 0.18, 0.20, now_b),
        "b2": _book(ev.event_id, "b2", "tok-yes-2", 0.18, 0.20, now_b),
    }
    db_b = Database(":memory:")
    await db_b.initialize()
    try:
        clock_b = VirtualClock(now_b)
        store_b = StrategyStore(db_b)
        ex_b = PaperExecutor(db=db_b, store=store_b, clock=clock_b, strict_maker_fills=True)
        eng_b = StrategyEngine(db=db_b, executor=ex_b, clock=clock_b, manifest=v6_4_1_multi_kelly_strict_manifest(now_b), store=store_b)
        await eng_b.initialize()
        ex_b.register_event(ev)
        placed_b = (await eng_b.tick_event(ev, probs_b, books_b)).placed
    finally:
        await db_b.close()
    assert any(o.bucket_id == "b0" and o.outcome_side == "NO" and 0.20 <= o.limit_price <= 0.45 for o in placed_b)
