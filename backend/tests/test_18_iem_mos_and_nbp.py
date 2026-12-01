"""Offline tests for Stage 3: IEM MOS API (NBS/NBE/LAV), AWS S3 NBP quantiles, and Hub wiring."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

import httpx
import pytest

from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.feeds.hub import ExternalMosFeedHub, apply_date_mos_anchors
from weather_quant.feeds.iem_mos import IemMosClient, parse_iem_mos_payload
from weather_quant.feeds.noaa_text import NoaaTextMosClient, parse_nbm_nbp_bulletin, parse_noaa_text_bulletin


def _sample_iem_nbs_payload() -> dict[str, Any]:
    # Runtime 2026-12-01 18:00Z -> available at 19:15Z
    return {
        "data": [
            {
                "station": "KLGA",
                "model": "NBS",
                "runtime_utc": "2026-12-01T18:00:00.000",
                "ftime_utc": "2026-12-02T06:00:00.000",
                "tmp": 41,
                "tsd": 1,
                "txn": None,
                "xnd": None,
            },
            {
                "station": "KLGA",
                "model": "NBS",
                "runtime_utc": "2026-12-01T18:00:00.000",
                "ftime_utc": "2026-12-02T12:00:00.000",
                "tmp": 39,
                "tsd": 1,
                "txn": 39.0,  # 12Z MIN for 2026-12-02 (3.889C)
                "xnd": 1.0,   # std delta = 0.556C
            },
            {
                "station": "KLGA",
                "model": "NBS",
                "runtime_utc": "2026-12-01T18:00:00.000",
                "ftime_utc": "2026-12-02T18:00:00.000",
                "tmp": 48,
                "tsd": 2,
                "txn": None,
                "xnd": None,
            },
            {
                "station": "KLGA",
                "model": "NBS",
                "runtime_utc": "2026-12-01T18:00:00.000",
                "ftime_utc": "2026-12-03T00:00:00.000",
                "tmp": 45,
                "tsd": 2,
                "txn": 50.0,  # 00Z MAX for local 2026-12-02 (10.0C)
                "xnd": 1.8,   # std delta = 1.8 * 5/9 = 1.0C (NOT (1.8-32)*5/9!)
            },
        ]
    }


def _sample_iem_lav_payload() -> dict[str, Any]:
    return {
        "data": [
            {
                "station": "KLGA",
                "model": "LAV",
                "runtime_utc": "2026-12-02T13:00:00.000",
                "ftime_utc": "2026-12-02T14:00:00.000",
                "tmp": 44,
            },
            {
                "station": "KLGA",
                "model": "LAV",
                "runtime_utc": "2026-12-02T13:00:00.000",
                "ftime_utc": "2026-12-02T19:00:00.000",
                "tmp": 51,
            },
            {
                "station": "KLGA",
                "model": "LAV",
                "runtime_utc": "2026-12-02T13:00:00.000",
                "ftime_utc": "2026-12-03T02:00:00.000",
                "tmp": 47,
            },
        ]
    }


def test_parse_iem_mos_nbs_and_lav_payloads() -> None:
    klga = get_station("KLGA")
    assert klga is not None

    nbs = parse_iem_mos_payload(
        _sample_iem_nbs_payload(),
        station=klga,
        target_local_date=date(2026, 12, 2),
        model="NBS",
    )
    assert nbs is not None
    assert nbs.source == "noaa_nbm_nbs"
    assert nbs.predicted_high_c == pytest.approx(10.0, abs=1e-3)
    assert nbs.predicted_low_c == pytest.approx(3.889, abs=1e-3)
    assert nbs.uncertainty_c == pytest.approx(1.0, abs=1e-3)
    assert nbs.available_at_utc == datetime(2026, 12, 1, 19, 15, tzinfo=timezone.utc)
    assert nbs.metadata["xnd_high_c"] == pytest.approx(1.0, abs=1e-3)
    assert nbs.metadata["xnd_low_c"] == pytest.approx(0.556, abs=1e-3)
    assert len(nbs.hourly_temps_c) == 4

    # When xnd is missing, uncertainty_c falls back to tsd delta mean (not offset -32!)
    no_xnd = _sample_iem_nbs_payload()
    for row in no_xnd["data"]:
        row["xnd"] = None
    nbs_tsd = parse_iem_mos_payload(no_xnd, station=klga, target_local_date=date(2026, 12, 2), model="NBS")
    assert nbs_tsd is not None
    # TSD values on 2026-12-02 local (4 rows: 1, 1, 2, 2 -> avg 1.5F = 0.833C)
    assert nbs_tsd.uncertainty_c == pytest.approx(0.833, abs=1e-2)

    lav = parse_iem_mos_payload(
        _sample_iem_lav_payload(),
        station=klga,
        target_local_date=date(2026, 12, 2),
        model="LAV",
    )
    assert lav is not None
    assert lav.source == "noaa_lamp_lav"
    assert lav.predicted_high_c == pytest.approx((51.0 - 32.0) * 5.0 / 9.0, abs=1e-2)
    assert lav.predicted_low_c == pytest.approx((44.0 - 32.0) * 5.0 / 9.0, abs=1e-2)
    assert lav.available_at_utc == datetime(2026, 12, 2, 13, 55, tzinfo=timezone.utc)


@pytest.mark.asyncio
async def test_iem_client_live_cache_nbe_fallback_and_historical_cutoff() -> None:
    klga = get_station("KLGA")
    assert klga is not None

    seen_calls: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = request.url.params.get("model", "")
        runtime = request.url.params.get("runtime")
        seen_calls.append((model, runtime))
        if runtime is not None:
            # Historical request pinned before premarket cutoff
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "station": "KLGA",
                            "model": model,
                            "runtime_utc": "2026-11-14T18:00:00.000",
                            "ftime_utc": "2026-11-15T12:00:00.000",
                            "tmp": 42,
                            "txn": 42.0,
                            "xnd": 1.8,
                        },
                        {
                            "station": "KLGA",
                            "model": model,
                            "runtime_utc": "2026-11-14T18:00:00.000",
                            "ftime_utc": "2026-11-16T00:00:00.000",
                            "tmp": 52,
                            "txn": 55.0,
                            "xnd": 2.0,
                        },
                    ]
                },
            )
        if model == "NBS":
            # Covers Dec 2 only -> Dec 3 triggers NBE fallback
            return httpx.Response(200, json=_sample_iem_nbs_payload())
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "station": "KLGA",
                        "model": "NBE",
                        "runtime_utc": "2026-12-01T18:00:00.000",
                        "ftime_utc": "2026-12-04T00:00:00.000",
                        "tmp": 50,
                        "txn": 59.0,
                        "xnd": 3.0,
                    }
                ]
            },
        )

    clock = VirtualClock(datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        iem = IemMosClient(client=client, clock=clock, cache_minutes=30)
        d2 = await iem.fetch_nbm_nbs(klga, date(2026, 12, 2))
        d2_again = await iem.fetch_nbm_nbs(klga, date(2026, 12, 2))
        d3 = await iem.fetch_nbm_nbs(klga, date(2026, 12, 3))

        assert d2 is not None and d2_again is not None
        assert seen_calls.count(("NBS", None)) == 1  # live cache reused
        assert d3 is not None
        assert d3.metadata["iem_model"] == "NBE"
        assert d3.predicted_high_c == pytest.approx(15.0, abs=1e-2)

        hist = await iem.fetch_historical_daily_mos(klga, [date(2026, 11, 15)], model="NBS")
        assert date(2026, 11, 15) in hist
        res_15 = hist[date(2026, 11, 15)]
        # Cutoff for KLGA Nov 15: Nov 15 00:00 EST (05:00Z) - 6h = Nov 14 23:00Z
        cutoff = datetime(2026, 11, 14, 23, 0, tzinfo=timezone.utc)
        assert res_15.available_at_utc < cutoff
        assert res_15.predicted_high_c == pytest.approx((55.0 - 32.0) * 5.0 / 9.0, abs=1e-2)


def test_parse_nbm_nbp_and_nbs_txn_bulletins() -> None:
    klga = get_station("KLGA")
    assert klga is not None

    nbp_text = """
 KLGA   NBM  NBP GUIDANCE    12/01/2026  1200 UTC
    WED 02| THU 03|
 UTC    12| 00  12| 00
 FHR    24| 36  48| 60
 TXNMN  41| 49  39| 51
 TXNSD   1|  2   1|  2
 TXNP1  39| 46  37| 48
 TXNP2  40| 48  38| 50
 TXNP5  41| 49  39| 51
 TXNP7  42| 50  40| 52
 TXNP9  43| 52  41| 54
"""
    nbp = parse_nbm_nbp_bulletin(nbp_text, station=klga, target_local_date=date(2026, 12, 2))
    assert nbp is not None
    assert nbp.source == "noaa_nbm_nbp"
    assert nbp.predicted_high_c == pytest.approx((49.0 - 32.0) * 5.0 / 9.0, abs=1e-2)
    assert nbp.predicted_low_c == pytest.approx((41.0 - 32.0) * 5.0 / 9.0, abs=1e-2)
    assert nbp.uncertainty_c == pytest.approx(2.0 * 5.0 / 9.0, abs=1e-2)
    q_hi = nbp.metadata["nbp_high_quantiles_c"]
    assert q_hi["p10"] <= q_hi["p25"] <= q_hi["p50"] <= q_hi["p75"] <= q_hi["p90"]
    assert q_hi["p10"] == pytest.approx((46.0 - 32.0) * 5.0 / 9.0, abs=1e-2)
    assert q_hi["p90"] == pytest.approx((52.0 - 32.0) * 5.0 / 9.0, abs=1e-2)

    nbs_text = """
 KLGA   NBM V5.0 NBS GUIDANCE   12/01/2026  1200 UTC
 UTC  18  00  06  12  18  21  00
 TMP  46  43  40  39  48  49  45
 TSD   1   1   1   1   2   2   2
 TXN              39          50
 XND               1           2
"""
    nbs = parse_noaa_text_bulletin(nbs_text, station=klga, target_local_date=date(2026, 12, 2))
    assert nbs is not None
    assert nbs.predicted_high_c == pytest.approx(10.0, abs=1e-2)
    assert nbs.predicted_low_c == pytest.approx(3.889, abs=1e-2)
    assert nbs.uncertainty_c == pytest.approx(2.0 * 5.0 / 9.0, abs=1e-2)


@pytest.mark.asyncio
async def test_external_mos_hub_us_uses_iem_and_falls_back_to_s3() -> None:
    klga = get_station("KLGA")
    assert klga is not None
    clock = VirtualClock(datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc))

    # 1. Primary path: IEM NBS + LAV succeed
    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.weather.gov":
            return httpx.Response(404)
        if request.url.host == "mesonet.agron.iastate.edu":
            model = request.url.params.get("model")
            if model == "NBS":
                return httpx.Response(200, json=_sample_iem_nbs_payload())
            if model == "LAV":
                return httpx.Response(200, json=_sample_iem_lav_payload())
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as client:
        hub = ExternalMosFeedHub(clock=clock, client=client, refresh_minutes=60, enabled=True)
        anchors = await hub.get_anchors(klga, date(2026, 12, 2))
        assert anchors["nbm_high_c"] == pytest.approx(10.0, abs=1e-2)
        assert anchors["nbm_low_c"] == pytest.approx(3.889, abs=1e-2)
        assert anchors["nbm_uncertainty_c"] == pytest.approx(1.0, abs=1e-2)
        assert anchors["lamp_high_c"] == pytest.approx((51.0 - 32.0) * 5.0 / 9.0, abs=1e-2)

    # 2. Fallback path: IEM returns 503 -> falls back cleanly to S3 NOAA NBS bulletin
    s3_nbs = """
 KLGA   NBM V5.0 NBS GUIDANCE   12/01/2026  1800 UTC
 UTC  00  06  12  18  21  00
 TMP  43  40  39  48  49  45
 TXN          39          50
 XND           1           2
"""

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "mesonet.agron.iastate.edu":
            return httpx.Response(503)
        if request.url.host == "noaa-nbm-grib2-pds.s3.amazonaws.com":
            return httpx.Response(200, text=s3_nbs)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fallback_handler)) as client:
        hub_fb = ExternalMosFeedHub(clock=clock, client=client, refresh_minutes=60, enabled=True)
        anchors_fb = await hub_fb.get_anchors(klga, date(2026, 12, 2))
        assert anchors_fb["nbm_high_c"] == pytest.approx(10.0, abs=1e-2)
        assert anchors_fb["nbm_uncertainty_c"] == pytest.approx(1.111, abs=1e-2)

        # Ensure apply_date_mos_anchors clears lamp_/nbp_ prefixes too
        from weather_quant.domain.models import EnsembleSnapshot

        snap = EnsembleSnapshot(
            event_id="evt",
            station_icao="KLGA",
            fetched_at_utc=clock.now(),
            ingested_at_utc=clock.now(),
            models=["ecmwf_ifs025"],
            member_count=1,
            hourly_timestamps_utc=[clock.now()],
            member_temps_c=[[10.0]],
            metadata={
                "lamp_high_c": 99.0,
                "nbp_high_c": 88.0,
                "mos_anchors_by_date": {"2026-12-03": {"nbm_high_c": 12.0}},
            },
        )
        projected = apply_date_mos_anchors(snap, date(2026, 12, 3))
        assert "lamp_high_c" not in projected.metadata
        assert "nbp_high_c" not in projected.metadata
        assert projected.metadata["nbm_high_c"] == pytest.approx(12.0)
