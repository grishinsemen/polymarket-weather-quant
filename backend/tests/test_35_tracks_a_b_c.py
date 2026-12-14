"""TDD unit tests for Track A (TempScale + SHASH), Track B (Synoptic Cap + Compounding + v6.3.7/v6.3.8), and Track C (Bilinear GRIB2, HRRR subh, ECMWF AIFS, DWD ICON-D2)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import httpx
import numpy as np
import pytest

from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    BucketFairProbability,
    EnsembleSnapshot,
    EventProbabilitySnapshot,
    MakerOrder,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    PositionRecord,
    Station,
    WeatherEvent,
)
from weather_quant.feeds.direct_nwp import (
    DirectNwpShadowFeed,
    build_dwd_icon_d2_url,
    build_ecmwf_aifs_url,
    compute_bilinear_grid_stencil,
    parse_ecmwf_aifs_index,
    parse_subh_offset_minutes,
)
from weather_quant.probability.engine import EnsembleProbabilityEngine
from weather_quant.probability.student_t_emos import (
    apply_bucket_temperature_scale,
    map_shash_cdf_to_probabilities,
    map_student_t_cdf_to_probabilities,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    R_CLUSTER_CAP,
    StrategyEngine,
    StrategyStore,
    v6_3_4_multi_kelly_strict_manifest,
    v6_3_7_multi_kelly_strict_manifest,
    v6_3_8_multi_kelly_strict_manifest,
)
from weather_quant.strategy.paper_executor import PaperExecutor


# ---------------------------------------------------------------------------
# Track A tests: Discrete Bucket Temperature Scaling & SHASH CDF
# ---------------------------------------------------------------------------


def test_bucket_temperature_scale_identity_sharpening_flattening() -> None:
    probs = [0.10, 0.60, 0.20, 0.10]
    imp = [False, False, True, False]

    p_id = apply_bucket_temperature_scale(probs, imp, 1.0)
    assert p_id == pytest.approx(probs, abs=1e-9)

    p_flat = apply_bucket_temperature_scale(probs, imp, 1.5)
    assert p_flat[2] == 0.0
    assert abs(sum(p_flat) - 1.0) < 1e-9
    assert p_flat[1] < probs[1] / (0.10 + 0.60 + 0.10)  # normalized modal prob shrinks when T>1

    p_sharp = apply_bucket_temperature_scale(probs, imp, 0.7)
    assert p_sharp[2] == 0.0
    assert abs(sum(p_sharp) - 1.0) < 1e-9
    assert p_sharp[1] > probs[1] / (0.10 + 0.60 + 0.10)  # normalized modal prob grows when T<1


def test_shash_cdf_simplex_skew_and_tail_behavior() -> None:
    bounds = [
        (float("-inf"), 18.5, False),
        (18.5, 19.5, False),
        (19.5, 20.5, False),
        (20.5, 21.5, False),
        (21.5, float("inf"), False),
    ]
    imp = [False, False, False, False, False]

    sym = map_shash_cdf_to_probabilities(
        mu_c=20.0, sigma_c=1.0, skew=0.0, tail=1.0, bounds_c=bounds, impossible_mask=imp
    )
    assert abs(sum(sym) - 1.0) < 1e-9
    assert sym[1] == pytest.approx(sym[3], abs=1e-6)

    right_skew = map_shash_cdf_to_probabilities(
        mu_c=20.0, sigma_c=1.0, skew=0.35, tail=1.0, bounds_c=bounds, impossible_mask=imp
    )
    assert right_skew[4] > sym[4]
    assert right_skew[0] < sym[0]

    heavy_tail = map_shash_cdf_to_probabilities(
        mu_c=20.0, sigma_c=1.0, skew=0.0, tail=0.60, bounds_c=bounds, impossible_mask=imp
    )
    assert heavy_tail[0] + heavy_tail[4] > sym[0] + sym[4]


def test_probability_engine_track_a_defaults_preserve_v462() -> None:
    st = get_station("EGLC")
    assert st is not None
    day = date(2026, 12, 4)
    start = datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc)
    ts = [start + timedelta(hours=h) for h in range(24)]
    ev = WeatherEvent(
        event_id="ev-eglc-a",
        slug="eglc-highest-temp",
        title="EGLC Highest Temp",
        url="https://polymarket.com/event/eglc",
        station=st,
        local_date=day,
        polarity=Polarity.HIGHEST,
        unit="C",
        discovered_at_utc=start - timedelta(hours=6),
        buckets=[
            Bucket(bucket_id="b0", market_id="m0", label="<=10C", token_id="t0", lower_bound=None, upper_bound=10.5, unit="C", outcome_index=0),
            Bucket(bucket_id="b1", market_id="m1", label="11C", token_id="t1", lower_bound=10.5, upper_bound=11.5, unit="C", outcome_index=1),
            Bucket(bucket_id="b2", market_id="m2", label=">=12C", token_id="t2", lower_bound=11.5, upper_bound=None, unit="C", outcome_index=2),
        ],
    )
    ens = EnsembleSnapshot(
        event_id="ev-eglc-a",
        station_icao="EGLC",
        fetched_at_utc=start - timedelta(hours=3),
        ingested_at_utc=start - timedelta(hours=3),
        models=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        member_count=3,
        hourly_timestamps_utc=ts,
        member_temps_c=[[11.0] * 24, [10.4] * 24, [11.6] * 24],
    )
    dec = start - timedelta(hours=1)
    e_base = EnsembleProbabilityEngine(distribution_mode="student_t_cdf")
    e_default = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        bucket_temperature_scale=1.0,
        use_shash_cdf=False,
    )
    p_base = e_base.compute_probabilities(st, ev, ens, clock=VirtualClock(dec))
    p_def = e_default.compute_probabilities(st, ev, ens, clock=VirtualClock(dec))
    assert [b.fair_probability for b in p_base.buckets] == pytest.approx(
        [b.fair_probability for b in p_def.buckets], abs=1e-12
    )

    e_shash = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        use_shash_cdf=True,
        shash_params_by_polarity={"HIGHEST": [0.35, 0.70, 1.0]},
    )
    p_sh = e_shash.compute_probabilities(st, ev, ens, clock=VirtualClock(dec))
    assert abs(p_sh.probability_sum - 1.0) < 1e-6
    assert p_sh.buckets[2].fair_probability != pytest.approx(p_base.buckets[2].fair_probability, abs=1e-4)


# ---------------------------------------------------------------------------
# Track B tests: Synoptic Cluster Cap, Compounding, Premarket FLB manifests
# ---------------------------------------------------------------------------


def test_v637_v638_preserve_forbid_intraday_buy_no() -> None:
    m34 = v6_3_4_multi_kelly_strict_manifest()
    m37 = v6_3_7_multi_kelly_strict_manifest()
    m38 = v6_3_8_multi_kelly_strict_manifest()
    assert m34.config_json["forbid_intraday_buy_no"] is True
    assert m37.config_json["forbid_intraday_buy_no"] is True
    assert m38.config_json["forbid_intraday_buy_no"] is True
    assert m37.config_json["enable_synoptic_cluster_cap"] is True
    assert m37.config_json["enable_bankroll_compounding"] is True
    assert m38.config_json["enable_synoptic_cluster_cap"] is True
    assert m38.config_json["enable_bankroll_compounding"] is True


@pytest.mark.asyncio
async def test_synoptic_cluster_cap_and_bankroll_compounding(tmp_path) -> None:
    db = Database(str(tmp_path / "track_b.db"))
    await db.initialize()
    try:
        st_katl = get_station("KATL")
        st_klga = get_station("KLGA")
        assert st_katl is not None and st_klga is not None
        now = datetime(2026, 12, 4, 2, 0, tzinfo=timezone.utc)

        manifest = v6_3_8_multi_kelly_strict_manifest(now).model_copy(
            update={
                "max_bucket_usd": 8.0,
                "config_json": {
                    **v6_3_8_multi_kelly_strict_manifest(now).config_json,
                    "max_station_exposure_usd": 8.0,
                    "max_cluster_exposure_usd": 10.0,
                    "max_event_exposure_usd": 8.0,
                    "enable_bankroll_compounding": True,
                },
            }
        )
        store = StrategyStore(db)
        await store.ensure_schema()
        await store.register_strategy_version(manifest)
        await store.ensure_model_version("emos-phys-ai-v4.6.2", now)

        # Pre-seed an open $9.00 position at KLGA (US_EAST cluster) with +$50 realized PnL
        await store.upsert_position(
            PositionRecord(
                position_id="pos-klga-1",
                event_id="ev-klga",
                station_icao="KLGA",
                bucket_id="b1",
                bucket_label="10C",
                outcome_side="NO",
                shares=18.0,
                avg_entry_price=0.50,
                cost_basis_usd=9.0,
                mark_price=0.50,
                realized_pnl_usd=50.0,
                status="OPEN",
                model_version="emos-phys-ai-v4.6.2",
                strategy_version=manifest.strategy_version,
                opened_at_utc=now - timedelta(hours=2),
                updated_at_utc=now - timedelta(hours=2),
            )
        )
        # Resting order on KATL (same US_EAST cluster) adds $0.50 -> cluster total $9.50
        await store.insert_order(
            MakerOrder(
                order_id="ord-katl-prev",
                event_id="ev-katl-d0",
                station_icao="KATL",
                bucket_id="b0",
                token_id="t0:NO",
                side="BUY",
                outcome_side="NO",
                limit_price=0.50,
                size_shares=1.0,
                size_usd=0.50,
                post_only=True,
                phase="PREMARKET_ENTRY",
                status="OPEN",
                model_version="emos-phys-ai-v4.6.2",
                strategy_version=manifest.strategy_version,
                created_at_utc=now - timedelta(minutes=10),
                updated_at_utc=now - timedelta(minutes=10),
            )
        )
        by_st = await store.commitments_by_station(
            model_version="emos-phys-ai-v4.6.2",
            strategy_version=manifest.strategy_version,
        )
        assert by_st["KLGA"] == pytest.approx(9.0)
        assert by_st["KATL"] == pytest.approx(0.5)

        ev_katl = WeatherEvent(
            event_id="ev-katl-d1",
            slug="katl-highest-temp",
            title="KATL Highest Temp",
            url="https://polymarket.com/event/katl",
            station=st_katl,
            local_date=date(2026, 12, 5),
            polarity=Polarity.HIGHEST,
            unit="F",
            discovered_at_utc=now - timedelta(hours=6),
            buckets=[
                Bucket(bucket_id="b0", market_id="m0", label="50F", token_id="t0", unit="F", outcome_index=0),
                Bucket(bucket_id="b1", market_id="m1", label="52F", token_id="t1", unit="F", outcome_index=1),
            ],
        )
        probs = EventProbabilitySnapshot(
            event_id="ev-katl-d1",
            station_icao="KATL",
            model_version="emos-phys-ai-v4.6.2",
            computed_at_utc=now,
            buckets=[
                BucketFairProbability(
                    event_id="ev-katl-d1", bucket_id="b0", label="50F",
                    fair_probability=0.25, raw_ensemble_probability=0.25,
                    bias_adjusted_probability=0.25, intraday_adjusted_probability=0.25,
                    model_version="emos-phys-ai-v4.6.2",
                ),
                BucketFairProbability(
                    event_id="ev-katl-d1", bucket_id="b1", label="52F",
                    fair_probability=0.75, raw_ensemble_probability=0.75,
                    bias_adjusted_probability=0.75, intraday_adjusted_probability=0.75,
                    model_version="emos-phys-ai-v4.6.2",
                ),
            ],
            probability_sum=1.0,
        )
        books = {
            "b0": OrderBookSnapshot(
                event_id="ev-katl-d1",
                bucket_id="b0",
                token_id="t0",
                bids=[OrderLevel(price=0.35, size=100.0)],
                asks=[OrderLevel(price=0.42, size=100.0)],
                best_bid=0.35,
                best_ask=0.42,
                midpoint=0.385,
                spread=0.07,
                tick_size=0.01,
                ingested_at_utc=now,
            ),
            "b1": OrderBookSnapshot(
                event_id="ev-katl-d1",
                bucket_id="b1",
                token_id="t1",
                bids=[OrderLevel(price=0.60, size=100.0)],
                asks=[OrderLevel(price=0.65, size=100.0)],
                best_bid=0.60,
                best_ask=0.65,
                midpoint=0.625,
                spread=0.05,
                tick_size=0.01,
                ingested_at_utc=now,
            ),
        }
        clock = VirtualClock(now)
        engine = StrategyEngine(
            db=db,
            executor=PaperExecutor(db=db, clock=clock, store=store),
            clock=clock,
            manifest=manifest,
            store=store,
        )
        res = await engine.tick_event(ev_katl, probs, books)
        # Cluster cap has only $0.50 remaining ($10.0 - $9.5), below min_order_usd/min_shares -> blocked with SYNOPTIC_CLUSTER_CAP
        assert not res.placed
        assert any(R_CLUSTER_CAP in codes for codes in res.skipped.values()), f"skipped={res.skipped}"

        # Compounding scales Kelly size upward when cluster cap allows it (EDDM is in EU_WEST)
        st_eddm = get_station("EDDM")
        assert st_eddm is not None
        ev_eddm = WeatherEvent(
            event_id="ev-eddm-d1",
            slug="eddm-highest-temp",
            title="EDDM Highest Temp",
            url="https://polymarket.com/event/eddm",
            station=st_eddm,
            local_date=date(2026, 12, 5),
            polarity=Polarity.HIGHEST,
            unit="C",
            discovered_at_utc=now - timedelta(hours=6),
            buckets=[
                Bucket(bucket_id="b0", market_id="m0", label="10C", token_id="t0", unit="C", outcome_index=0),
                Bucket(bucket_id="b1", market_id="m1", label="11C", token_id="t1", unit="C", outcome_index=1),
            ],
        )
        probs_eddm = EventProbabilitySnapshot(
            event_id="ev-eddm-d1",
            station_icao="EDDM",
            model_version="emos-phys-ai-v4.6.2",
            computed_at_utc=now,
            buckets=[
                BucketFairProbability(
                    event_id="ev-eddm-d1", bucket_id="b0", label="10C",
                    fair_probability=0.25, raw_ensemble_probability=0.25,
                    bias_adjusted_probability=0.25, intraday_adjusted_probability=0.25,
                    model_version="emos-phys-ai-v4.6.2",
                ),
                BucketFairProbability(
                    event_id="ev-eddm-d1", bucket_id="b1", label="11C",
                    fair_probability=0.75, raw_ensemble_probability=0.75,
                    bias_adjusted_probability=0.75, intraday_adjusted_probability=0.75,
                    model_version="emos-phys-ai-v4.6.2",
                ),
            ],
            probability_sum=1.0,
        )
        books_eddm = {k: v.model_copy(update={"event_id": "ev-eddm-d1"}) for k, v in books.items()}
        res_comp = await engine.tick_event(ev_eddm, probs_eddm, books_eddm)
        assert len(res_comp.placed) == 1
        comp_usd = res_comp.placed[0].size_usd

        # Compare against same setup with compounding disabled (uses reference_bankroll=$100 instead of $150)
        manifest_nocomp = manifest.model_copy(
            update={
                "strategy_version": "kelly-test-nocomp",
                "config_json": {**manifest.config_json, "enable_bankroll_compounding": False},
            }
        )
        await store.register_strategy_version(manifest_nocomp)
        engine_nocomp = StrategyEngine(
            db=db,
            executor=PaperExecutor(db=db, clock=clock, store=store),
            clock=clock,
            manifest=manifest_nocomp,
            store=store,
        )
        res_nocomp = await engine_nocomp.tick_event(ev_eddm, probs_eddm, books_eddm)
        assert len(res_nocomp.placed) == 1
        assert comp_usd > res_nocomp.placed[0].size_usd
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Track C tests: Bilinear GRIB2, HRRR subh offset, ECMWF AIFS & DWD ICON-D2
# ---------------------------------------------------------------------------


def test_bilinear_grid_stencil_interpolates_linear_field_exactly() -> None:
    # 3x3 regular grid: lat in [40.0, 41.0, 42.0], lon in [2.0, 3.0, 4.0]
    ni, nj = 3, 3
    lats_g = []
    lons_g = []
    vals_g = []
    for j in range(nj):
        for i in range(ni):
            lat = 40.0 + j * 1.0
            lon = 2.0 + i * 1.0
            lats_g.append(lat)
            lons_g.append(lon)
            # Linear field T(lat, lon) = 10.0 + 2.0 * (lat - 40) + 3.0 * (lon - 2)
            vals_g.append(10.0 + 2.0 * (lat - 40.0) + 3.0 * (lon - 2.0))

    target_lat, target_lon = 40.35, 2.75
    expected_t = 10.0 + 2.0 * 0.35 + 3.0 * 0.75
    stencil = compute_bilinear_grid_stencil(
        np.asarray(lats_g, dtype=np.float64),
        np.asarray(lons_g, dtype=np.float64),
        ni,
        nj,
        target_lat,
        target_lon,
        interpolate="bilinear",
    )
    assert len(stencil) == 4
    interp_val = sum(vals_g[idx] * wt for idx, wt in stencil)
    assert interp_val == pytest.approx(expected_t, abs=1e-6)


def test_track_c_url_builders_and_parsers() -> None:
    cyc = datetime(2026, 12, 6, 6, 0, tzinfo=timezone.utc)
    assert (
        build_ecmwf_aifs_url(cyc, 12, idx=True)
        == "https://data.ecmwf.int/forecasts/20261206/06z/aifs-single/0p25/oper/20261206060000-12h-oper-fc.index"
    )
    assert (
        build_dwd_icon_d2_url(cyc, 3)
        == "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p/T_2M/r/2026-12-06T06%3A00/s/PT003H00M.grib2"
    )
    assert (
        build_dwd_icon_d2_url(cyc, 12, param="TMAX_2M")
        == "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p/TMAX_2M/r/2026-12-06T06%3A00/s/PT012H00M.grib2"
    )
    assert (
        build_dwd_icon_d2_url(cyc, 6, param="TMIN_2M")
        == "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p/TMIN_2M/r/2026-12-06T06%3A00/s/PT006H00M.grib2"
    )
    assert parse_subh_offset_minutes("15 min fcst") == 15
    assert parse_subh_offset_minutes("1 hour fcst") == 60
    assert parse_subh_offset_minutes("anl") == 0

    idx_jsonl = "\n".join([
        '{"param":"msl","levtype":"sfc","step":"12","_offset":0,"_length":1000}',
        '{"param":"2t","levtype":"sfc","step":"12","_offset":1000,"_length":55000}',
    ])
    parsed = parse_ecmwf_aifs_index(idx_jsonl)
    assert len(parsed) == 1
    assert parsed[0].range_header == "bytes=1000-55999"
    assert parsed[0].estimated_bytes == 55000


@pytest.mark.asyncio
async def test_direct_nwp_shadow_feed_intl_ecmwf_and_dwd() -> None:
    now_u = datetime(2026, 12, 6, 12, 30, tzinfo=timezone.utc)
    clock = VirtualClock(now_u)
    eddm = get_station("EDDM")
    assert eddm is not None

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "data.ecmwf.int" in url and url.endswith(".index"):
            return httpx.Response(
                200,
                text='{"param":"2t","levtype":"sfc","step":"6","_offset":100,"_length":4000}\n',
            )
        if "opendata.dwd.de" in url and request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": "123456"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        feed = DirectNwpShadowFeed(clock=clock, client=client, enabled=True, enable_grib2_decode=False)
        payload = await feed.get_shadow_payload(eddm)
        assert "ecmwf_aifs_direct_cycle" in payload
        assert payload["ecmwf_aifs_direct_cycle"]["entries"][0]["bytes"] == 4000
        assert "dwd_icon_d2_cycle" in payload
        assert payload["dwd_icon_d2_cycle"]["content_length"] == 123456
