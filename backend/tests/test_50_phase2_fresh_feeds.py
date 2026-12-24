"""Tests for Phase 2 Block C $0 fresh shadow feeds (C3.1 CYYZ IEM NBS, C1 MOSMIX_S, C2 S3 Byte-Range, C3.2-C3.4)."""

from __future__ import annotations

import io
import zipfile
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest

from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import Bucket, EnsembleSnapshot, Polarity, WeatherEvent
from weather_quant.feeds.hub import ExternalMosFeedHub, apply_date_mos_anchors
from weather_quant.feeds.mosmix import (
    DWD_MOSMIX_S_GLOBAL_URL,
    DwdMosmixSClient,
    parse_mosmix_kml,
    parse_mosmix_s_kmz_bytes,
)
from weather_quant.probability.engine import EnsembleProbabilityEngine
from weather_quant.probability.manifests import V4_6_2B_CANONICAL_CONFIG, v4_6_3a_model_manifest


def _make_global_mosmix_s_kmz(*, include_eddm: bool = True, include_lfpb: bool = True) -> bytes:
    placemarks: list[str] = []
    # Noise station (must be skipped by streaming filter)
    placemarks.append(
        """    <kml:Placemark>
      <kml:name>99999</kml:name>
      <kml:ExtendedData>
        <dwd:Forecast dwd:elementName="TTT"><dwd:value>250.15 251.15 252.15</dwd:value></dwd:Forecast>
      </kml:ExtendedData>
    </kml:Placemark>"""
    )
    if include_eddm:
        placemarks.append(
            """    <kml:Placemark>
      <kml:name>10870</kml:name>
      <kml:ExtendedData>
        <dwd:Forecast dwd:elementName="TTT"><dwd:value>280.15 289.15 283.15</dwd:value></dwd:Forecast>
        <dwd:Forecast dwd:elementName="E_TTT"><dwd:value>1.0 1.2 1.1</dwd:value></dwd:Forecast>
      </kml:ExtendedData>
    </kml:Placemark>"""
        )
    if include_lfpb:
        placemarks.append(
            """    <kml:Placemark>
      <kml:name>07150</kml:name>
      <kml:ExtendedData>
        <dwd:Forecast dwd:elementName="TTT"><dwd:value>278.15 286.65 281.15</dwd:value></dwd:Forecast>
        <dwd:Forecast dwd:elementName="E_TTT"><dwd:value>0.9 1.1 1.0</dwd:value></dwd:Forecast>
      </kml:ExtendedData>
    </kml:Placemark>"""
        )
    kml = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml:kml xmlns:kml="http://www.opengis.net/kml/2.2" xmlns:dwd="https://opendata.dwd.de/weather/lib/pointforecast_dwd_extension_V1_0.xsd">
  <kml:Document>
    <kml:ExtendedData>
      <dwd:ProductDefinition>
        <dwd:IssueTime>2026-12-22T09:00:00.000Z</dwd:IssueTime>
        <dwd:ForecastTimeSteps>
          <dwd:TimeStep>2026-12-23T06:00:00.000Z</dwd:TimeStep>
          <dwd:TimeStep>2026-12-23T14:00:00.000Z</dwd:TimeStep>
          <dwd:TimeStep>2026-12-23T20:00:00.000Z</dwd:TimeStep>
        </dwd:ForecastTimeSteps>
      </dwd:ProductDefinition>
    </kml:ExtendedData>
{chr(10).join(placemarks)}
  </kml:Document>
</kml:kml>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("MOSMIX_S_2026122209_240.kml", kml.encode("utf-8"))
    return buf.getvalue()


def _make_single_mosmix_l_kmz(temp_high_k: float = 287.15) -> bytes:
    kml = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml:kml xmlns:kml="http://www.opengis.net/kml/2.2" xmlns:dwd="https://opendata.dwd.de/weather/lib/pointforecast_dwd_extension_V1_0.xsd">
  <kml:Document>
    <kml:ExtendedData>
      <dwd:ProductDefinition>
        <dwd:IssueTime>2026-12-22T03:00:00.000Z</dwd:IssueTime>
        <dwd:ForecastTimeSteps>
          <dwd:TimeStep>2026-12-23T06:00:00.000Z</dwd:TimeStep>
          <dwd:TimeStep>2026-12-23T14:00:00.000Z</dwd:TimeStep>
          <dwd:TimeStep>2026-12-23T20:00:00.000Z</dwd:TimeStep>
        </dwd:ForecastTimeSteps>
      </dwd:ProductDefinition>
    </kml:ExtendedData>
    <kml:Placemark>
      <kml:name>10870</kml:name>
      <kml:ExtendedData>
        <dwd:Forecast dwd:elementName="TTT"><dwd:value>279.15 {temp_high_k:.2f} 282.15</dwd:value></dwd:Forecast>
        <dwd:Forecast dwd:elementName="E_TTT"><dwd:value>1.2 1.4 1.3</dwd:value></dwd:Forecast>
      </kml:ExtendedData>
    </kml:Placemark>
  </kml:Document>
</kml:kml>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("MOSMIX_L_LATEST_10870.kml", kml.encode("utf-8"))
    return buf.getvalue()


def _make_synthetic_event_and_ensemble(icao: str, target_date: date, extra_meta: dict | None = None):
    station = get_station(icao)
    assert station is not None
    event = WeatherEvent(
        event_id=f"evt-{icao}-{target_date.isoformat()}",
        slug=f"highest-temp-{icao.lower()}-{target_date.isoformat()}",
        title=f"Highest temperature in {station.city}",
        url=f"https://polymarket.com/event/{icao.lower()}",
        station=station,
        local_date=target_date,
        polarity=Polarity.HIGHEST,
        discovered_at_utc=datetime(target_date.year, target_date.month, target_date.day, 0, 0, tzinfo=timezone.utc)
        - timedelta(days=1),
        buckets=[
            Bucket(
                bucket_id="b1",
                market_id="m1",
                token_id="t1",
                label="<= 10C",
                lower_bound=None,
                upper_bound=10.5,
                unit="C",
                outcome_index=0,
            ),
            Bucket(
                bucket_id="b2",
                market_id="m2",
                token_id="t2",
                label="11-15C",
                lower_bound=10.5,
                upper_bound=15.5,
                unit="C",
                outcome_index=1,
            ),
            Bucket(
                bucket_id="b3",
                market_id="m3",
                token_id="t3",
                label=">= 16C",
                lower_bound=15.5,
                upper_bound=None,
                unit="C",
                outcome_index=2,
            ),
        ],
    )
    ts_list = [
        datetime(target_date.year, target_date.month, target_date.day, h, 0, tzinfo=timezone.utc)
        for h in range(24)
    ]
    members = [[8.0 + (6.0 if h == 14 else 0.0) + (m - 5) * 0.25 for h in range(24)] for m in range(11)]
    meta = {
        "mosmix_high_c": 14.0,
        "mosmix_low_c": 6.0,
        "mosmix_uncertainty_c": 1.2,
        "mos_anchors_by_date": {
            target_date.isoformat(): {
                "mosmix_high_c": 14.0,
                "mosmix_low_c": 6.0,
                "mosmix_uncertainty_c": 1.2,
            }
        },
    }
    if extra_meta:
        meta.update(extra_meta)
        meta["mos_anchors_by_date"][target_date.isoformat()].update(extra_meta)
    ens = EnsembleSnapshot(
        event_id=event.event_id,
        station_icao=icao,
        fetched_at_utc=datetime(target_date.year, target_date.month, target_date.day, 0, 0, tzinfo=timezone.utc)
        - timedelta(hours=6),
        ingested_at_utc=datetime(target_date.year, target_date.month, target_date.day, 0, 0, tzinfo=timezone.utc)
        - timedelta(hours=5),
        models=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        member_count=11,
        hourly_timestamps_utc=ts_list,
        member_temps_c=members,
        metadata=meta,
    )
    return event, ens


@pytest.mark.asyncio
async def test_c31_hub_fetches_iem_nbs_for_cyyz_with_live_zero_diff() -> None:
    cyyz = get_station("CYYZ")
    assert cyyz is not None
    target_date = date(2026, 12, 23)
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if "mesonet.agron.iastate.edu/api/1/mos.json" in url:
            assert request.url.params.get("station") == "CYYZ"
            assert request.url.params.get("model") == "NBS"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "runtime_utc": "2026-12-22T06:00:00Z",
                            "ftime_utc": "2026-12-23T18:00:00Z",
                            "tmp": 44.0,
                            "txn": 44.0,
                            "xnd": 2.0,
                        },
                        {
                            "runtime_utc": "2026-12-22T06:00:00Z",
                            "ftime_utc": "2026-12-23T12:00:00Z",
                            "tmp": 28.0,
                            "txn": 28.0,
                            "xnd": 2.0,
                        },
                    ]
                },
            )
        if "opendata.dwd.de" in url:
            return httpx.Response(200, content=_make_single_mosmix_l_kmz())
        return httpx.Response(404)

    clock = VirtualClock(datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        hub = ExternalMosFeedHub(clock=clock, client=client, enabled=True, enable_mosmix_s_shadow=False)
        anchors = await hub.get_anchors(cyyz, target_date)

    assert any("mesonet.agron.iastate.edu" in u for u in seen_urls)
    assert anchors["nbm_high_c"] == pytest.approx((44.0 - 32.0) * 5.0 / 9.0, abs=0.05)
    assert anchors["nbm_low_c"] == pytest.approx((28.0 - 32.0) * 5.0 / 9.0, abs=0.05)
    assert "mosmix_high_c" in anchors

    # Verify bitwise 0-diff in LIVE v4.6.2b and v4.6.3a when nbm_* is present on CYYZ
    decision_time = datetime(2026, 12, 22, 23, 0, tzinfo=timezone.utc)
    configs = {
        "emos-phys-ai-v4.6.2b": V4_6_2B_CANONICAL_CONFIG,
        "emos-phys-ai-v4.6.3a": v4_6_3a_model_manifest().config_json,
    }
    for cfg in configs.values():
        ev, ens_base = _make_synthetic_event_and_ensemble("CYYZ", target_date)
        _, ens_with_nbm = _make_synthetic_event_and_ensemble(
            "CYYZ",
            target_date,
            extra_meta={"nbm_high_c": 9.5, "nbm_low_c": -3.0, "nbm_uncertainty_c": 0.9},
        )
        eng = EnsembleProbabilityEngine.from_model_config(cfg)
        p_base = eng.compute_probabilities(
            station=ev.station, event=ev, ensemble=ens_base, clock=VirtualClock(decision_time)
        )
        p_nbm = eng.compute_probabilities(
            station=ev.station, event=ev, ensemble=ens_with_nbm, clock=VirtualClock(decision_time)
        )
        assert [b.fair_probability for b in p_base.buckets] == [b.fair_probability for b in p_nbm.buckets]


def test_c1_streaming_mosmix_s_filters_only_target_ids_and_matches_values() -> None:
    kmz = _make_global_mosmix_s_kmz(include_eddm=True, include_lfpb=True)
    issue, timestamps, stations = parse_mosmix_s_kmz_bytes(kmz, target_dwd_ids=("10870", "07150"), chunk_size=128)
    assert issue == datetime(2026, 12, 22, 9, 0, tzinfo=timezone.utc)
    assert len(timestamps) == 3
    assert set(stations.keys()) == {"10870", "07150"}
    assert "99999" not in stations
    assert stations["10870"]["TTT"][1] == pytest.approx(289.15)


@pytest.mark.asyncio
async def test_c1_mosmix_s_client_caches_globally_falls_back_to_l_and_respects_cooldown() -> None:
    eddm = get_station("EDDM")
    lfpb = get_station("LFPB")
    assert eddm is not None and lfpb is not None
    target_date = date(2026, 12, 23)
    calls = {"s": 0, "l": 0}
    fail_s = False

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "MOSMIX_S_LATEST_240.kmz" in url:
            calls["s"] += 1
            if fail_s:
                return httpx.Response(503)
            # Include EDDM (10870), omit LFPB (07150) to test per-station fallback
            return httpx.Response(200, content=_make_global_mosmix_s_kmz(include_eddm=True, include_lfpb=False))
        if "MOSMIX_L_LATEST_" in url:
            calls["l"] += 1
            return httpx.Response(200, content=_make_single_mosmix_l_kmz(temp_high_k=287.15))
        return httpx.Response(404)

    clock = VirtualClock(datetime(2026, 12, 22, 9, 50, tzinfo=timezone.utc))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        s_client = DwdMosmixSClient(
            client=client,
            clock=clock,
            target_dwd_ids=("10870", "07150"),
            failure_cooldown_minutes=20,
        )
        res_eddm = await s_client.fetch_forecast(eddm, target_date)
        res_eddm_2 = await s_client.fetch_forecast(eddm, target_date)
        res_lfpb = await s_client.fetch_forecast(lfpb, target_date, fallback_to_mosmix_l=True)

    assert calls["s"] == 1  # single global download reused
    assert calls["l"] == 1  # fallback triggered only for missing LFPB
    assert res_eddm is not None and res_eddm_2 is not None
    assert res_eddm.predicted_high_c == pytest.approx(16.0, abs=1e-2)
    assert res_eddm.metadata.get("mosmix_tier") == "mosmix_s"
    assert res_lfpb is not None
    assert res_lfpb.predicted_high_c == pytest.approx(14.0, abs=1e-2)
    assert res_lfpb.metadata.get("mosmix_tier") == "mosmix_l_fallback"

    # Negative-TTL cooldown: after failure, second call within 20m must NOT retry MOSMIX_S
    fail_s = True
    calls["s"] = 0
    calls["l"] = 0
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        s_client2 = DwdMosmixSClient(
            client=client,
            clock=clock,
            target_dwd_ids=("10870",),
            failure_cooldown_minutes=20,
        )
        r1 = await s_client2.fetch_forecast(eddm, target_date, fallback_to_mosmix_l=False)
        r2 = await s_client2.fetch_forecast(eddm, target_date, fallback_to_mosmix_l=False)
    assert r1 is None and r2 is None
    assert calls["s"] == 1  # second call skipped due to 20m negative-TTL cooldown


@pytest.mark.asyncio
async def test_c1_hub_mosmix_s_shadow_has_zero_diff_in_live_models() -> None:
    eddm = get_station("EDDM")
    assert eddm is not None
    target_date = date(2026, 12, 23)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "MOSMIX_S_LATEST_240.kmz" in url:
            return httpx.Response(200, content=_make_global_mosmix_s_kmz(include_eddm=True, include_lfpb=True))
        if "MOSMIX_L_LATEST_" in url:
            return httpx.Response(200, content=_make_single_mosmix_l_kmz(temp_high_k=287.15))
        return httpx.Response(404)

    clock = VirtualClock(datetime(2026, 12, 22, 9, 50, tzinfo=timezone.utc))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        hub = ExternalMosFeedHub(clock=clock, client=client, enabled=True, enable_mosmix_s_shadow=True)
        anchors = await hub.get_anchors(eddm, target_date)

    # LIVE mosmix_* comes from MOSMIX_L (14.0C), shadow mosmix_s_* comes from MOSMIX_S (16.0C)
    assert anchors["mosmix_high_c"] == pytest.approx(14.0, abs=1e-2)
    assert anchors["mosmix_s_high_c"] == pytest.approx(16.0, abs=1e-2)

    # Verify bitwise 0-diff in LIVE v4.6.2b, v4.6.2c, v4.6.3a when mosmix_s_* is present
    decision_time = datetime(2026, 12, 22, 23, 0, tzinfo=timezone.utc)
    configs = {
        "emos-phys-ai-v4.6.2b": V4_6_2B_CANONICAL_CONFIG,
        "emos-phys-ai-v4.6.2c": {**V4_6_2B_CANONICAL_CONFIG, "enable_asia_new3_models": True},
        "emos-phys-ai-v4.6.3a": v4_6_3a_model_manifest().config_json,
    }
    for cfg in configs.values():
        ev, ens_base = _make_synthetic_event_and_ensemble("EDDM", target_date)
        _, ens_with_s = _make_synthetic_event_and_ensemble(
            "EDDM",
            target_date,
            extra_meta={
                "mosmix_s_high_c": 18.5,
                "mosmix_s_low_c": 9.0,
                "mosmix_s_uncertainty_c": 0.7,
                "mosmix_s_extreme_c": 18.5,
            },
        )
        eng = EnsembleProbabilityEngine.from_model_config(cfg)
        p_base = eng.compute_probabilities(
            station=ev.station, event=ev, ensemble=ens_base, clock=VirtualClock(decision_time)
        )
        p_s = eng.compute_probabilities(
            station=ev.station, event=ev, ensemble=ens_with_s, clock=VirtualClock(decision_time)
        )
        assert [b.fair_probability for b in p_base.buckets] == [b.fair_probability for b in p_s.buckets]

    # apply_date_mos_anchors cleanly projects mosmix_s_* without cross-date leak
    _, ens_dated = _make_synthetic_event_and_ensemble(
        "EDDM", target_date, extra_meta={"mosmix_s_high_c": 16.0}
    )
    proj = apply_date_mos_anchors(ens_dated, target_date + timedelta(days=1))
    assert "mosmix_s_high_c" not in (proj.metadata or {})


def test_c2_url_builders_and_live_zero_diff() -> None:
    from weather_quant.feeds.c2_extremes import build_ecmwf_ifs_url, build_rrfs_s3_url
    from weather_quant.probability.student_t_emos import extract_clean_direct_nwp_slots_c
    from zoneinfo import ZoneInfo

    c06 = datetime(2026, 12, 22, 6, 0, tzinfo=timezone.utc)
    c00 = datetime(2026, 12, 22, 0, 0, tzinfo=timezone.utc)
    assert build_rrfs_s3_url(c06, 6, idx=True).endswith(
        "/rrfs.20261222/06/rrfs.t06z.2dfld.3km.f006.conus.grib2.idx"
    )
    assert build_ecmwf_ifs_url(c00, 12, idx=True).endswith(
        "/20261222/00z/ifs/0p25/oper/20261222000000-12h-oper-fc.index"
    )
    assert build_ecmwf_ifs_url(c06, 12, idx=False).endswith(
        "/20261222/06z/ifs/0p25/scda/20261222060000-12h-scda-fc.grib2"
    )

    # Verify C2 shadow keys in metadata["direct_nwp"] do NOT alter existing dnwp_* slots or LIVE probabilities
    target_date = date(2026, 12, 23)
    decision_time = datetime(2026, 12, 22, 23, 0, tzinfo=timezone.utc)
    ts_list = [datetime(2026, 12, 23, h, 0, tzinfo=timezone.utc).isoformat() for h in range(24)]
    c2_dnwp = {
        "rrfs_direct_tmax_hourly": {
            "source": "noaa_rrfs_v1_s3",
            "hourly_timestamps_utc": ts_list,
            "hourly_c": [25.0] * 24,
        },
        "rrfs_direct_tmin_hourly": {
            "source": "noaa_rrfs_v1_s3",
            "hourly_timestamps_utc": ts_list,
            "hourly_c": [-5.0] * 24,
        },
        "nbm_v51_minmax": {
            "source": "noaa_nbm_v51_s3",
            "max_c_by_date": {target_date.isoformat(): 26.0},
            "min_c_by_date": {target_date.isoformat(): -6.0},
        },
        "ecmwf_ifs_direct_mx2t3": {
            "source": "ecmwf_ifs_opendata_mx2t3",
            "hourly_timestamps_utc": ts_list,
            "hourly_c": [24.0] * 24,
        },
        "ecmwf_ifs_direct_mn2t3": {
            "source": "ecmwf_ifs_opendata_mn2t3",
            "hourly_timestamps_utc": ts_list,
            "hourly_c": [-4.0] * 24,
        },
    }
    for icao in ("KLGA", "EDDM"):
        ev, ens_base = _make_synthetic_event_and_ensemble(icao, target_date)
        ens_c2 = ens_base.model_copy(
            update={"metadata": {**(ens_base.metadata or {}), "direct_nwp": c2_dnwp}}
        )
        assert extract_clean_direct_nwp_slots_c(ens_c2, target_date, ZoneInfo(ev.station.timezone), Polarity.HIGHEST) == {}
        for cfg in (V4_6_2B_CANONICAL_CONFIG, v4_6_3a_model_manifest().config_json):
            eng = EnsembleProbabilityEngine.from_model_config(cfg)
            p_base = eng.compute_probabilities(
                station=ev.station, event=ev, ensemble=ens_base, clock=VirtualClock(decision_time)
            )
            p_c2 = eng.compute_probabilities(
                station=ev.station, event=ev, ensemble=ens_c2, clock=VirtualClock(decision_time)
            )
            assert [b.fair_probability for b in p_base.buckets] == [b.fair_probability for b in p_c2.buckets]


@pytest.mark.asyncio
async def test_c2_clients_probe_and_decode_with_mock_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    from weather_quant.feeds import c2_extremes as c2_mod

    klga = get_station("KLGA")
    eddm = get_station("EDDM")
    assert klga is not None and eddm is not None

    monkeypatch.setattr(
        c2_mod,
        "decode_grib2_2m_temp_for_stations",
        lambda raw, stations: {s.icao: 11.25 if b"MAX" in raw else 3.5 for s in stations},
    )

    rrfs_idx = (
        "79:100:d=2026122206:TMAX:2 m above ground:5-6 hour max fcst:\n"
        "80:200:d=2026122206:TMIN:2 m above ground:5-6 hour min fcst:\n"
        "81:300:d=2026122206:TMP:2 m above ground:6 hour fcst:\n"
    )
    nbm_idx_max = (
        "69:100:d=2026122209:TMAX:2 m above ground:3-15 hour max fcst:\n"
        "70:200:d=2026122209:TMAX:2 m above ground:3-15 hour max fcst:ens std dev\n"
    )
    nbm_idx_min = (
        "69:100:d=2026122209:TMIN:2 m above ground:15-27 hour min fcst:\n"
        "70:200:d=2026122209:TMIN:2 m above ground:15-27 hour min fcst:ens std dev\n"
    )
    ecmwf_idx = (
        '{"param": "mx2t3", "levtype": "sfc", "step": "12", "_offset": 100, "_length": 50}\n'
        '{"param": "mn2t3", "levtype": "sfc", "step": "12", "_offset": 200, "_length": 50}\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        rng = request.headers.get("Range", "")
        if "noaa-rrfs-ops-pds" in url:
            if url.endswith(".idx"):
                return httpx.Response(200, text=rrfs_idx)
            return httpx.Response(206, content=b"MAX" if rng.startswith("bytes=100-") else b"MIN")
        if "noaa-nbm-grib2-pds" in url:
            if url.endswith(".idx"):
                return httpx.Response(200, text=nbm_idx_max if "f015" in url else nbm_idx_min)
            return httpx.Response(206, content=b"MAX" if "f015" in url else b"MIN")
        if "data.ecmwf.int/forecasts" in url:
            if url.endswith(".index"):
                return httpx.Response(200, text=ecmwf_idx)
            return httpx.Response(206, content=b"MAX" if rng.startswith("bytes=100-") else b"MIN")
        return httpx.Response(404)

    clock = VirtualClock(datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rrfs = c2_mod.NoaaRrfsV1Client(client=client, clock=clock)
        probe_r = await rrfs.probe_latest_cycle()
        assert probe_r is not None and probe_r["model"] == "noaa_rrfs_v1"
        r_data = await rrfs.fetch_cycle_extremes(datetime(2026, 12, 22, 6, 0, tzinfo=timezone.utc), [6], [klga])
        assert r_data["KLGA"]["rrfs_direct_tmax_hourly"]["hourly_c"] == [11.25]
        assert r_data["KLGA"]["rrfs_direct_tmin_hourly"]["hourly_c"] == [3.5]

        nbm = c2_mod.NoaaNbmV51MinMaxClient(client=client, clock=clock)
        n_data = await nbm.fetch_cycle_minmax(
            datetime(2026, 12, 22, 9, 0, tzinfo=timezone.utc), [klga], max_horizon_hours=30
        )
        assert n_data["KLGA"]["max_c_by_date"]["2026-12-22"] == pytest.approx(11.25)
        assert n_data["KLGA"]["min_c_by_date"]["2026-12-23"] == pytest.approx(3.5)

        ifs = c2_mod.EcmwfIfsExtremesClient(client=client, clock=clock)
        probe_i = await ifs.probe_latest_cycle()
        assert probe_i is not None and probe_i["param_max"] == "mx2t3"
        i_data = await ifs.fetch_cycle_extremes(datetime(2026, 12, 22, 0, 0, tzinfo=timezone.utc), [12], [eddm])
        assert i_data["EDDM"]["ecmwf_ifs_direct_mx2t3"]["hourly_c"] == [11.25]
        assert i_data["EDDM"]["ecmwf_ifs_direct_mn2t3"]["hourly_c"] == [3.5]
        # 12Z valid end of 3h mx2t3 window [09Z..12Z] -> midpoint 10:30Z
        assert i_data["EDDM"]["ecmwf_ifs_direct_mx2t3"]["hourly_timestamps_utc"] == ["2026-12-22T10:30:00+00:00"]
        assert i_data["EDDM"]["ecmwf_ifs_direct_mx2t3"]["window_span_hours"] == 3
        assert i_data["EDDM"]["ecmwf_ifs_direct_mx2t3"]["timestamp_anchor"] == "window_midpoint"


@pytest.mark.asyncio
async def test_c3_regional_and_intraday_leads_with_live_zero_diff(monkeypatch: pytest.MonkeyPatch) -> None:
    from weather_quant.feeds import c3_regional as c3_mod

    monkeypatch.setattr(
        c3_mod,
        "decode_icon_ch1_grib2_for_cells",
        lambda raw, cell_indices=c3_mod.ICON_CH1_EPS_CELL_INDICES: {k: 4.5 for k in cell_indices},
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "data.geo.admin.ch/api/stac/v1/search" in url:
            import json as _json

            req_body = _json.loads(request.content.decode("utf-8"))
            hor = req_body.get("forecast:horizon", "P0DT00H00M00S")
            return httpx.Response(
                200,
                json={
                    "features": [
                        {
                            "properties": {"forecast:horizon": hor},
                            "assets": {"t2m": {"href": f"https://rgw.cscs.ch/icon-ch1-{hor}.grib2"}},
                        }
                    ]
                },
            )
        if "rgw.cscs.ch" in url:
            return httpx.Response(200, content=b"FAKEGRIB")
        if "api.met.no/weatherapi/locationforecast/2.0/compact" in url:
            ts = [
                {
                    "time": f"2026-12-23T{h:02d}:00:00Z",
                    "data": {"instant": {"details": {"air_temperature": 2.0 + h * 0.1}}},
                }
                for h in range(18)
            ]
            return httpx.Response(
                200,
                json={"properties": {"meta": {"updated_at": "2026-12-22T09:30:00Z"}, "timeseries": ts}},
            )
        if "jma.go.jp/bosai/amedas/data/latest_time.txt" in url:
            return httpx.Response(200, text="2026-12-22T18:50:00+09:00\n")
        if "jma.go.jp/bosai/amedas/data/map/20261222185000.json" in url:
            return httpx.Response(200, json={"44166": {"temp": [9.3, 0]}})
        if "api-open.data.gov.sg/v2/real-time/api/air-temperature" in url:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "readings": [
                            {
                                "timestamp": "2026-12-22T17:59:00+08:00",
                                "data": [{"stationId": "S24", "value": 27.9}],
                            }
                        ]
                    }
                },
            )
        return httpx.Response(404)

    clock = VirtualClock(datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc))
    efhk = get_station("EFHK")
    rjtt = get_station("RJTT")
    wsss = get_station("WSSS")
    assert efhk is not None and rjtt is not None and wsss is not None

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ch1 = c3_mod.MeteoSwissIconCh1Client(client=client, clock=clock)
        ch1_res = await ch1.fetch_latest_cycle_hourly()
        assert ch1_res is not None
        _, ch1_map = ch1_res
        assert set(ch1_map.keys()) == set(c3_mod.ICON_CH1_EPS_STATIONS)
        assert len(ch1_map["LSZH"]["hourly_c"]) == 12
        assert all(v == 4.5 for v in ch1_map["LSZH"]["hourly_c"])

        metno = c3_mod.MetNorwayLocationforecastClient(client=client, clock=clock)
        mn_res = await metno.fetch_hourly(efhk)
        assert mn_res is not None and mn_res["source"] == "metno_locationforecast_2_0"
        assert mn_res["source_latency_min"] == pytest.approx(30.0)

        lead = c3_mod.IntradaySubDegreeLeadClient(client=client, clock=clock)
        rjtt_lead = await lead.fetch_lead(rjtt)
        wsss_lead = await lead.fetch_lead(wsss)
        assert rjtt_lead is not None and rjtt_lead["temp_c"] == pytest.approx(9.3)
        assert wsss_lead is not None and wsss_lead["temp_c"] == pytest.approx(27.9)

    # Verify bitwise 0-diff in LIVE v4.6.2b and v4.6.3a when C3 shadow keys are in metadata["direct_nwp"]
    target_date = date(2026, 12, 23)
    decision_time = datetime(2026, 12, 22, 23, 0, tzinfo=timezone.utc)
    c3_dnwp = {
        "meteoswiss_icon_ch1_hourly": ch1_map["LSZH"],
        "metno_locationforecast_hourly": mn_res,
        "intraday_lead_0p1c": rjtt_lead,
    }
    for icao in ("LSZH", "EFHK", "RJTT"):
        ev, ens_base = _make_synthetic_event_and_ensemble(icao, target_date)
        ens_c3 = ens_base.model_copy(
            update={"metadata": {**(ens_base.metadata or {}), "direct_nwp": c3_dnwp}}
        )
        for cfg in (V4_6_2B_CANONICAL_CONFIG, v4_6_3a_model_manifest().config_json):
            eng = EnsembleProbabilityEngine.from_model_config(cfg)
            p_base = eng.compute_probabilities(
                station=ev.station, event=ev, ensemble=ens_base, clock=VirtualClock(decision_time)
            )
            p_c3 = eng.compute_probabilities(
                station=ev.station, event=ev, ensemble=ens_c3, clock=VirtualClock(decision_time)
            )
            assert [b.fair_probability for b in p_base.buckets] == [b.fair_probability for b in p_c3.buckets]


@pytest.mark.asyncio
async def test_c5_ecmwf_midpoint_prevents_midnight_leak_and_supports_6h_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zoneinfo import ZoneInfo
    from weather_quant.feeds import c2_extremes as c2_mod

    eddm = get_station("EDDM")  # Europe/Berlin (UTC+1 in Dec)
    assert eddm is not None
    monkeypatch.setattr(
        c2_mod,
        "decode_grib2_2m_temp_for_stations",
        lambda raw, stations: {s.icao: 9.5 if b"MAX" in raw else 1.5 for s in stations},
    )

    idx_3h = (
        '{"param": "mx2t3", "levtype": "sfc", "step": "23", "_offset": 100, "_length": 50}\n'
        '{"param": "mn2t3", "levtype": "sfc", "step": "23", "_offset": 200, "_length": 50}\n'
    )
    idx_6h = (
        '{"param": "mx2t6", "levtype": "sfc", "step": "90", "_offset": 100, "_length": 50}\n'
        '{"param": "mn2t6", "levtype": "sfc", "step": "90", "_offset": 200, "_length": 50}\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        rng = request.headers.get("Range", "")
        if url.endswith(".index"):
            return httpx.Response(200, text=idx_6h if "-90h-" in url else idx_3h)
        return httpx.Response(206, content=b"MAX" if rng.startswith("bytes=100-") else b"MIN")

    clock = VirtualClock(datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ifs = c2_mod.EcmwfIfsExtremesClient(client=client, clock=clock)
        data = await ifs.fetch_cycle_extremes(
            datetime(2026, 12, 22, 0, 0, tzinfo=timezone.utc),
            [23, 90],
            [eddm],
        )

    mx = data["EDDM"]["ecmwf_ifs_direct_mx2t3"]
    assert mx["window_span_hours"] == [3, 6]
    # Step +23h ends 2026-12-22 23:00Z (= 2026-12-23 00:00 CET, covering 21:00..00:00 CET on Dec 22).
    # Midpoint 21:30Z -> 22:30 CET on Dec 22 (zero leakage into Dec 23!).
    dt0 = datetime.fromisoformat(mx["hourly_timestamps_utc"][0]).astimezone(ZoneInfo("Europe/Berlin"))
    assert dt0.date() == date(2026, 12, 22)
    assert (dt0.hour, dt0.minute) == (22, 30)
    # Step +90h (mx2t6 fallback) ends 2026-12-25 18:00Z -> midpoint shifted -3h to 15:00Z
    assert mx["hourly_timestamps_utc"][1] == "2026-12-25T15:00:00+00:00"


@pytest.mark.asyncio
async def test_c5_meteoswiss_rejects_under_8_points_and_triggers_direct_nwp_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from weather_quant.feeds import c3_regional as c3_mod
    from weather_quant.feeds.direct_nwp import DirectNwpShadowFeed

    lszh = get_station("LSZH")
    assert lszh is not None
    monkeypatch.setattr(
        c3_mod,
        "decode_icon_ch1_grib2_for_cells",
        lambda raw, cell_indices=c3_mod.ICON_CH1_EPS_CELL_INDICES: {k: 3.2 for k in cell_indices},
    )

    stac_calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "data.geo.admin.ch/api/stac/v1/search" in url:
            import json as _json

            stac_calls["count"] += 1
            req_body = _json.loads(request.content.decode("utf-8"))
            hor = req_body.get("forecast:horizon")
            # Simulate early partial STAC publication with only 1 horizon (P0DT00H00M00S)
            if hor in (None, "P0DT00H00M00S"):
                return httpx.Response(
                    200,
                    json={
                        "features": [
                            {
                                "properties": {
                                    "forecast:reference_datetime": "2026-12-22T09:00:00Z",
                                    "forecast:horizon": "P0DT00H00M00S",
                                },
                                "assets": {"t2m": {"href": "https://rgw.cscs.ch/icon-ch1-0.grib2"}},
                            }
                        ]
                    },
                )
            return httpx.Response(200, json={"features": []})
        if "rgw.cscs.ch" in url:
            return httpx.Response(200, content=b"FAKEGRIB")
        return httpx.Response(404)

    clock = VirtualClock(datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ch1 = c3_mod.MeteoSwissIconCh1Client(client=client, clock=clock)
        assert await ch1.fetch_latest_cycle_hourly() is None

        feed = DirectNwpShadowFeed(
            clock=clock,
            client=client,
            enabled=True,
            enable_grib2_decode=True,
            enable_c2_extremes_shadow=False,
            enable_c3_regional_shadow=True,
        )
        p1 = await feed.get_shadow_payload(lszh)
        calls_after_first = stac_calls["count"]
        assert "meteoswiss_icon_ch1_hourly" not in p1
        assert feed._meteoswiss_ch1_cache is None
        assert feed._in_failure_cooldown("meteoswiss_ch1", clock.now())

        # Second call within cooldown must NOT hit STAC again
        p2 = await feed.get_shadow_payload(lszh)
        assert "meteoswiss_icon_ch1_hourly" not in p2
        assert stac_calls["count"] == calls_after_first


@pytest.mark.asyncio
async def test_c6_runtime_queued_shadow_archiving_cycle_dedupe_and_parquet_roundtrip(tmp_path) -> None:
    from fastapi import FastAPI
    from weather_quant.api.runtime import AutonomousRuntime
    from weather_quant.archive.parquet_store import ParquetArchiveStore
    from weather_quant.feeds.weathernext import WN3_GEE_COLLECTION_0P05DEG

    app = FastAPI()
    rt = AutonomousRuntime(app, intraday_lead_archive_min_interval_seconds=900.0)
    archive = ParquetArchiveStore(tmp_path / "archive")
    target_date = date(2026, 12, 23)
    ev, base_ens = _make_synthetic_event_and_ensemble("EDDM", target_date)

    # Seed base snapshot at 00:15 UTC (= 01:15 CET <= 02:00 local premarket cutoff!)
    t_fetch = datetime(2026, 12, 23, 0, 10, tzinfo=timezone.utc)
    t_ing0 = datetime(2026, 12, 23, 0, 15, tzinfo=timezone.utc)
    base_ens = base_ens.model_copy(update={"fetched_at_utc": t_fetch, "ingested_at_utc": t_ing0})
    archive.write_ensemble_snapshots([base_ens])
    rt._ensemble_cache["EDDM"] = base_ens
    rt._archived_ensemble_keys.add(("EDDM", t_fetch.isoformat()))

    class _UnusedFetcher:
        async def fetch_ensemble(self, *_args, **_kwargs):
            raise AssertionError("Must not call Open-Meteo when allow_network_fetch=False")

    state = {
        "ifs_cycle": "2026-12-22T18:00:00+00:00",
        "wn3_ing": "2026-12-23T01:05:00+00:00",
        "fetched_stamp": "2026-12-23T01:20:00+00:00",
    }

    class _FakeDirectNwp:
        async def get_shadow_payload(self, _station, **_kwargs):
            return {
                "ecmwf_ifs_direct_mx2t3": {
                    "source": "ecmwf_ifs_opendata_mx2t3",
                    "cycle_init_utc": state["ifs_cycle"],
                    "fetched_at_utc": state["fetched_stamp"],
                    "hourly_timestamps_utc": ["2026-12-23T10:30:00+00:00"],
                    "hourly_c": [14.5],
                }
            }

    class _FakeWn3Feed:
        enabled = True

        async def get_shadow_payload(self, _station):
            return {
                "source": "google_weathernext3_gee",
                "collection_id": WN3_GEE_COLLECTION_0P05DEG,
                "init_time_utc": "2026-12-22T18:00:00+00:00",
                "ingestion_time_utc": state["wn3_ing"],
                "fetched_at_utc": state["fetched_stamp"],
                "hourly_temp_c": {"2026-12-23T12:00:00+00:00": {"mean": 14.2}},
            }

    # 1) At 01:20 UTC (= 02:20 CET > 02:00 local!), enrich via queued branch (allow_network_fetch=False)
    t1 = datetime(2026, 12, 23, 1, 20, tzinfo=timezone.utc)
    out1 = await rt._ensure_event_ensemble(
        ev,
        _UnusedFetcher(),  # type: ignore[arg-type]
        archive,
        t1,
        direct_nwp_feed=_FakeDirectNwp(),  # type: ignore[arg-type]
        wn3_gee_feed=_FakeWn3Feed(),  # type: ignore[arg-type]
        allow_network_fetch=False,
        allow_enrichment=True,
    )
    assert out1 is not None
    # fetched_at_utc and in-memory cached.ingested_at_utc MUST stay untouched!
    assert rt._ensemble_cache["EDDM"].fetched_at_utc == t_fetch
    assert rt._ensemble_cache["EDDM"].ingested_at_utc == t_ing0
    assert "weathernext3_gee" in (rt._ensemble_cache["EDDM"].metadata or {})
    assert "direct_nwp" in (rt._ensemble_cache["EDDM"].metadata or {})

    # 2) At 01:40 UTC, fetched_at_utc inside shadow payloads changes, but cycle/ingestion is identical -> NO duplicate Parquet row!
    state["fetched_stamp"] = "2026-12-23T01:40:00+00:00"
    t2 = datetime(2026, 12, 23, 1, 40, tzinfo=timezone.utc)
    await rt._ensure_event_ensemble(
        ev,
        _UnusedFetcher(),  # type: ignore[arg-type]
        archive,
        t2,
        direct_nwp_feed=_FakeDirectNwp(),  # type: ignore[arg-type]
        wn3_gee_feed=_FakeWn3Feed(),  # type: ignore[arg-type]
        allow_network_fetch=False,
        allow_enrichment=True,
    )

    deduped = archive.read_ensemble_snapshots(dedupe_by_station_fetch=True)
    assert len(deduped) == 2  # initial 00:15Z row + enriched 01:20Z row both preserved on read!
    assert deduped[0].ingested_at_utc == t_ing0
    assert deduped[1].ingested_at_utc == t1
    assert "weathernext3_gee" in (deduped[1].metadata or {})

    # 3) read_latest_ensemble_snapshots(dedupe_by="station_day", keep="latest") MUST preserve the <= 02:00 CET (00:15Z) snapshot!
    latest_day = archive.read_latest_ensemble_snapshots(dedupe_by="station_day", keep="latest")
    ing_set = {s.ingested_at_utc for s in latest_day}
    assert t_ing0 in ing_set
    assert t1 in ing_set


@pytest.mark.asyncio
async def test_c6_intraday_lead_0p1c_throttles_5m_parquet_flood(tmp_path) -> None:
    from fastapi import FastAPI
    from weather_quant.api.runtime import AutonomousRuntime
    from weather_quant.archive.parquet_store import ParquetArchiveStore

    app = FastAPI()
    rt = AutonomousRuntime(app, intraday_lead_archive_min_interval_seconds=900.0)
    archive = ParquetArchiveStore(tmp_path / "archive")
    ev, base_ens = _make_synthetic_event_and_ensemble("RJTT", date(2026, 12, 23))
    t0 = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)
    full_jst_hours = [datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc) + timedelta(hours=h) for h in range(48)]
    full_members = [[10.0] * 48 for _ in range(base_ens.member_count)]
    init_meta = {
        **(base_ens.metadata or {}),
        "direct_nwp": {"intraday_lead_0p1c": {"temp_c": 9.3, "observed_at_utc": t0.isoformat()}},
    }
    snap0 = base_ens.model_copy(
        update={
            "fetched_at_utc": t0,
            "ingested_at_utc": t0,
            "hourly_timestamps_utc": full_jst_hours,
            "member_temps_c": full_members,
            "metadata": init_meta,
        }
    )
    archive.write_ensemble_snapshots([snap0])
    rt._ensemble_cache["RJTT"] = snap0
    rt._archived_ensemble_keys.add(("RJTT", t0.isoformat()))
    rt._last_intraday_lead_archived["RJTT"] = (9.3, t0)

    lead_state = {"temp_c": 9.3, "obs_ts": t0.isoformat()}

    class _FakeLeadFeed:
        async def get_shadow_payload(self, _station, **_kwargs):
            return {"intraday_lead_0p1c": {"temp_c": lead_state["temp_c"], "observed_at_utc": lead_state["obs_ts"]}}

    class _UnusedFetcher:
        async def fetch_ensemble(self, *_args, **_kwargs):
            raise AssertionError("Should use cache")

    # +5m: temp shifted to 9.6C, but < 15m throttle -> RAM updated, 0 new Parquet rows
    t5 = t0 + timedelta(minutes=5)
    lead_state = {"temp_c": 9.6, "obs_ts": t5.isoformat()}
    await rt._ensure_event_ensemble(ev, _UnusedFetcher(), archive, t5, direct_nwp_feed=_FakeLeadFeed())  # type: ignore[arg-type]
    assert rt._ensemble_cache["RJTT"].metadata["direct_nwp"]["intraday_lead_0p1c"]["temp_c"] == 9.6
    assert len(archive.read_ensemble_snapshots(dedupe_by_station_fetch=False)) == 1

    # +20m with unchanged 9.3C -> 0 new Parquet rows
    t20_same = t0 + timedelta(minutes=20)
    lead_state = {"temp_c": 9.3, "obs_ts": t20_same.isoformat()}
    await rt._ensure_event_ensemble(ev, _UnusedFetcher(), archive, t20_same, direct_nwp_feed=_FakeLeadFeed())  # type: ignore[arg-type]
    assert len(archive.read_ensemble_snapshots(dedupe_by_station_fetch=False)) == 1

    # +20m with genuine temperature shift 9.7C -> 1 single-station Parquet row written
    t20_new = t0 + timedelta(minutes=20)
    lead_state = {"temp_c": 9.7, "obs_ts": t20_new.isoformat()}
    await rt._ensure_event_ensemble(ev, _UnusedFetcher(), archive, t20_new, direct_nwp_feed=_FakeLeadFeed())  # type: ignore[arg-type]
    rows = archive.read_ensemble_snapshots(dedupe_by_station_fetch=True)
    assert len(rows) == 2
    assert rows[1].metadata["direct_nwp"]["intraday_lead_0p1c"]["temp_c"] == 9.7


def test_c6_wn3_env_flag_respects_pytest_isolation_and_h5_cache_eviction(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import FastAPI
    from weather_quant.api.runtime import AutonomousRuntime
    from weather_quant.storage.database import Database
    from weather_quant.strategy.engine import StrategyEngine
    from weather_quant.strategy.paper_executor import PaperExecutor

    # 1) Under PYTEST_CURRENT_TEST, even a file-backed DB + WEATHER_QUANT_WN3_GEE_ENABLED=1 stays offline
    monkeypatch.setenv("WEATHER_QUANT_WN3_GEE_ENABLED", "1")
    app = FastAPI()
    app.state.db = Database(str(tmp_path / "test_file.db"))
    app.state.clock = VirtualClock(datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc))
    rt = AutonomousRuntime(app)
    feed_under_pytest = rt._get_weathernext_gee_feed(enable_overlay=False)
    assert feed_under_pytest.enabled is False

    # 2) Outside pytest (simulating LIVE process with active v4.6.2b where enable_overlay=False), env flag enables shadow collection
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    app_live = FastAPI()
    app_live.state.db = Database(str(tmp_path / "live_sim.db"))
    app_live.state.clock = VirtualClock(datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc))
    rt_live = AutonomousRuntime(app_live)
    feed_live_shadow = rt_live._get_weathernext_gee_feed(enable_overlay=False)
    assert feed_live_shadow.enabled is True

    # 3) H-5 daily cache eviction prunes expired entries across runtime, ExternalMosFeedHub, and StrategyEngine
    now_u = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
    old_ens_ts = (now_u - timedelta(days=5)).isoformat()
    fresh_ens_ts = (now_u - timedelta(hours=2)).isoformat()
    rt._archived_ensemble_keys = {("KLGA", old_ens_ts), ("KLGA", fresh_ens_ts)}
    rt._archived_enrichment_sigs = {("KLGA", old_ens_ts): (None, None, (), ()), ("KLGA", fresh_ens_ts): (None, None, (), ())}
    rt._archived_metar_keys = {("KLGA", (now_u - timedelta(days=10)).isoformat()), ("KLGA", fresh_ens_ts)}
    rt._last_saved_prob_sig = {
        ("ev-old", "m1"): ((("b1", 0.5, False),), now_u - timedelta(days=4)),
        ("ev-active", "m1"): ((("b1", 0.5, False),), now_u - timedelta(days=4)),
    }
    rt._last_book_top = {"tok-old": (0.4, 0.5, False), "tok-active": (0.4, 0.5, False)}
    rt._last_ws_reaction_utc = {"ev-old": now_u - timedelta(days=3), "ev-active": now_u - timedelta(days=3)}

    mos_hub = ExternalMosFeedHub(clock=app.state.clock, enabled=True)
    mos_hub._cache[("EDDM", date(2026, 12, 18))] = (now_u - timedelta(days=4), {"mosmix_high_c": 10.0})
    mos_hub._cache[("EDDM", date(2026, 12, 22))] = (now_u, {"mosmix_high_c": 12.0})

    mem_db = Database(":memory:")
    strat = StrategyEngine(db=mem_db, executor=PaperExecutor(db=mem_db, clock=app.state.clock), clock=app.state.clock)
    strat._last_skip[("ev-old", "b1")] = ("LOW_EDGE",)
    strat._last_skip[("ev-active", "b1")] = ("LOW_EDGE",)

    stats = rt.prune_ephemeral_caches(
        now_utc=now_u,
        active_or_open_event_ids={"ev-active"},
        active_token_ids={"tok-active"},
        mos_hub=mos_hub,
        strategy_engine=strat,
    )
    assert stats["archived_ensemble_keys"] == 1
    assert stats["archived_metar_keys"] == 1
    assert stats["last_saved_prob_sig"] == 1
    assert stats["last_book_top"] == 1
    assert stats["last_ws_reaction_utc"] == 1
    assert stats["mos_hub_cache"] == 1
    assert stats["strategy_last_skip"] == 1
    assert ("KLGA", fresh_ens_ts) in rt._archived_ensemble_keys
    assert ("EDDM", date(2026, 12, 22)) in mos_hub._cache
    assert ("ev-active", "b1") in strat._last_skip


@pytest.mark.asyncio
async def test_direct_nwp_archive_throttle_prevents_10m_spam_while_preserving_immediate_wn3(
    tmp_path: Path,
) -> None:
    """Frequent direct_nwp cycle changes are throttled to 60m in Parquet while WN3 updates still archive immediately."""
    from fastapi import FastAPI
    from weather_quant.api.runtime import AutonomousRuntime
    from weather_quant.archive.parquet_store import ParquetArchiveStore

    app = FastAPI()
    rt = AutonomousRuntime(app, direct_nwp_archive_min_interval_seconds=3600.0)
    archive = ParquetArchiveStore(tmp_path / "archive")
    ev, base_ens = _make_synthetic_event_and_ensemble("KATL", date(2026, 12, 24))
    t0 = datetime(2026, 12, 24, 0, 15, tzinfo=timezone.utc)
    base_ens = base_ens.model_copy(update={"fetched_at_utc": t0, "ingested_at_utc": t0})
    await archive.awrite_ensemble_snapshots([base_ens])
    rt._ensemble_cache["KATL"] = base_ens
    rt._archived_ensemble_keys.add(("KATL", t0.isoformat()))

    state: dict[str, Any] = {"cycle": "2026-12-24T00:00:00+00:00", "wn3_init": None}

    class _UnusedFetcher:
        async def fetch_ensemble(self, *a, **kw):
            raise AssertionError("network fetch must not run")

    class _FakeDirectNwp:
        async def get_shadow_payload(self, station, active_events=()):
            return {"hrrr_s3_cycle": state["cycle"], "nws_gridpoints_hourly": {"cycle_init_utc": state["cycle"]}}

    class _FakeWn3:
        enabled = True

        async def get_shadow_payload(self, station):
            if state["wn3_init"] is None:
                return None
            return {
                "collection_id": "projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p05deg",
                "init_time_utc": state["wn3_init"],
                "ingestion_time_utc": "2026-12-24T06:30:00+00:00",
                "hourly_temp_c": {"2026-12-24T18:00:00+00:00": {"mean": 17.2}},
            }

    # 1) First direct_nwp arrival at +10m -> archives immediately (2nd Parquet row)
    t1 = t0 + timedelta(minutes=10)
    await rt._ensure_event_ensemble(
        ev, _UnusedFetcher(), archive, t1, direct_nwp_feed=_FakeDirectNwp(), wn3_gee_feed=_FakeWn3(), allow_network_fetch=False  # type: ignore[arg-type]
    )
    assert len(archive.read_ensemble_snapshots(dedupe_by_station_fetch=False)) == 2

    # 2) New direct_nwp cycle only +15m later -> updates in-memory cache, throttled in Parquet (still 2 rows)
    state["cycle"] = "2026-12-24T00:15:00+00:00"
    t2 = t1 + timedelta(minutes=15)
    await rt._ensure_event_ensemble(
        ev, _UnusedFetcher(), archive, t2, direct_nwp_feed=_FakeDirectNwp(), wn3_gee_feed=_FakeWn3(), allow_network_fetch=False  # type: ignore[arg-type]
    )
    assert rt._ensemble_cache["KATL"].metadata["direct_nwp"]["hrrr_s3_cycle"] == "2026-12-24T00:15:00+00:00"
    assert len(archive.read_ensemble_snapshots(dedupe_by_station_fetch=False)) == 2

    # 3) New WN3 cycle +5m later -> archives IMMEDIATELY (3rd row, never blocked by direct_nwp throttle)
    state["wn3_init"] = "2026-12-24T00:00:00+00:00"
    t3 = t2 + timedelta(minutes=5)
    await rt._ensure_event_ensemble(
        ev, _UnusedFetcher(), archive, t3, direct_nwp_feed=_FakeDirectNwp(), wn3_gee_feed=_FakeWn3(), allow_network_fetch=False  # type: ignore[arg-type]
    )
    assert len(archive.read_ensemble_snapshots(dedupe_by_station_fetch=False)) == 3

    # 4) New direct_nwp cycle +65m after last archive -> due again, archives 4th row
    state["cycle"] = "2026-12-24T01:30:00+00:00"
    t4 = t3 + timedelta(minutes=65)
    await rt._ensure_event_ensemble(
        ev, _UnusedFetcher(), archive, t4, direct_nwp_feed=_FakeDirectNwp(), wn3_gee_feed=_FakeWn3(), allow_network_fetch=False  # type: ignore[arg-type]
    )
    assert len(archive.read_ensemble_snapshots(dedupe_by_station_fetch=False)) == 4

    # 5) Stale _last_direct_nwp_archived entries are evicted by prune_ephemeral_caches
    rt._last_direct_nwp_archived["OLD1"] = t4 - timedelta(days=5)
    rt.prune_ephemeral_caches(now_utc=t4, active_or_open_event_ids={ev.event_id}, active_token_ids=set())
    assert "OLD1" not in rt._last_direct_nwp_archived
    assert "KATL" in rt._last_direct_nwp_archived




