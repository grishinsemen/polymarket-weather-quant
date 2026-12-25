"""Offline unit tests for WeatherNextGeeShadowFeed (Earth Engine shadow client)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.feeds.weathernext import (
    WN3_GEE_COLLECTION_0P05DEG,
    WeatherNextGeeShadowFeed,
)


class _FakeEE:
    """Minimal in-memory mock of the ``ee`` module for deterministic offline tests."""

    def __init__(self, *, init_ms: int, features: list[dict[str, Any]], fail_on_get_info: bool = False) -> None:
        self.init_ms = init_ms
        self.features = features
        self.fail_on_get_info = fail_on_get_info
        self.init_calls = 0
        self.get_info_calls = 0
        self.sample_regions_calls: list[dict[str, Any]] = []

    def Image(self, img: Any) -> Any:
        return img

    def Initialize(self, project: str | None = None) -> None:
        self.init_calls += 1
        self.project = project

    class Filter:
        @staticmethod
        def gte(field: str, val: Any) -> tuple[str, str, Any]:
            return ("gte", field, val)

        @staticmethod
        def lte(field: str, val: Any) -> tuple[str, str, Any]:
            return ("lte", field, val)

        @staticmethod
        def eq(field: str, val: Any) -> tuple[str, str, Any]:
            return ("eq", field, val)

    class Geometry:
        @staticmethod
        def Point(coords: list[float]) -> dict[str, Any]:
            return {"type": "Point", "coordinates": coords}

    @staticmethod
    def Feature(geom: Any, props: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"geometry": geom, "properties": props or {}}

    @staticmethod
    def FeatureCollection(features: list[dict[str, Any]]) -> dict[str, Any]:
        return {"features": features}

    def ImageCollection(self, cid: str) -> "_FakeCol":
        return _FakeCol(self, cid)


class _FakeSampledFC:
    def __init__(self, ee: _FakeEE) -> None:
        self.ee = ee

    def map(self, _fn: Any) -> "_FakeSampledFC":
        return self

    def getInfo(self) -> dict[str, Any]:
        self.ee.get_info_calls += 1
        return {"features": self.ee.features}


class _FakeCol:
    def __init__(self, ee: _FakeEE, cid: str) -> None:
        self.ee = ee
        self.cid = cid

    def filter(self, _flt: Any) -> "_FakeCol":
        return self

    def filterDate(self, _start: str, _end: str) -> "_FakeCol":
        return self

    def limit(self, _n: int) -> "_FakeCol":
        return self

    def sort(self, _prop: str, _asc: bool = True) -> "_FakeCol":
        return self

    def first(self) -> "_FakeImg":
        return _FakeImg(self.ee)

    def map(self, fn: Any) -> "_FakeCol":
        # Invoke the mapped sampling function on a fake image so tests can assert exact sampleRegions kwargs.
        fn(_FakeImg(self.ee))
        return self

    def flatten(self) -> "_FakeFlat":
        return _FakeFlat(self.ee)


class _FakeImg:
    def __init__(self, ee: _FakeEE) -> None:
        self.ee = ee
        self._proj_token = {"type": "Projection", "crs": "EPSG:4326", "transform": [0.05, 0, -180.025, 0, -0.05, 90.025]}

    def toDictionary(self, _keys: list[str]) -> dict[str, Any]:
        return {"start_time": self.ee.init_ms}

    def select(self, _bands: list[str]) -> "_FakeImg":
        return self

    def projection(self) -> dict[str, Any]:
        return self._proj_token

    def sampleRegions(self, **kwargs: Any) -> _FakeSampledFC:
        self.ee.sample_regions_calls.append(dict(kwargs))
        return _FakeSampledFC(self.ee)

    def getInfo(self) -> dict[str, Any]:
        self.ee.get_info_calls += 1
        if self.ee.fail_on_get_info:
            raise RuntimeError("GEE RPC timeout")
        return {
            "id": "wn3_img_0",
            "properties": {"start_time": self.ee.init_ms, "system:time_start": self.ee.init_ms},
            "bands": [
                {"id": "temperature_2m_mean"},
                {"id": "temperature_2m_p10"},
                {"id": "temperature_2m_p90"},
            ],
        }


class _FakeFlat:
    def __init__(self, ee: _FakeEE) -> None:
        self.ee = ee

    def getInfo(self) -> dict[str, Any]:
        self.ee.get_info_calls += 1
        if self.ee.fail_on_get_info:
            raise RuntimeError("GEE RPC timeout")
        return {"features": self.ee.features}


@pytest.mark.asyncio
async def test_weathernext_shadow_disabled_is_noop() -> None:
    st = get_station("KLGA")
    assert st is not None
    fake_ee = _FakeEE(init_ms=0, features=[])
    feed = WeatherNextGeeShadowFeed(enabled=False, ee_module=fake_ee)
    assert await feed.get_shadow_payload(st) == {}
    assert fake_ee.init_calls == 0


@pytest.mark.asyncio
async def test_weathernext_shadow_batch_caches_and_converts_kelvin() -> None:
    t0 = datetime(2026, 12, 21, 6, 0, tzinfo=timezone.utc)
    init_utc = datetime(2026, 12, 21, 0, 0, tzinfo=timezone.utc)
    valid_utc = datetime(2026, 12, 21, 18, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    klga = get_station("KLGA")
    eddm = get_station("EDDM")
    assert klga is not None and eddm is not None

    fake_ee = _FakeEE(
        init_ms=int(init_utc.timestamp() * 1000),
        features=[
            {
                "properties": {
                    "icao": "KLGA",
                    "forecast_time": int(valid_utc.timestamp() * 1000),
                    "temperature_2m_mean": 278.15,  # 5.0 C in Kelvin
                    "temperature_2m_p10": 276.15,   # 3.0 C
                    "temperature_2m_p90": 280.15,   # 7.0 C
                }
            },
            {
                "properties": {
                    "icao": "EDDM",
                    "forecast_time": int(valid_utc.timestamp() * 1000),
                    "temperature_2m_mean": 2.5,     # already Celsius
                    "temperature_2m_p10": 1.0,
                    "temperature_2m_p90": 4.0,
                }
            },
        ],
    )
    feed = WeatherNextGeeShadowFeed(
        clock=clock,
        project_id="demo-project",
        collection_id=WN3_GEE_COLLECTION_0P05DEG,
        enabled=True,
        cache_ttl_minutes=60,
        ee_module=fake_ee,
    )

    p1 = await feed.get_shadow_payload(klga, stations_batch=[klga, eddm])
    assert p1["source"] == "google_weathernext3_gee"
    assert p1["init_time_utc"] == init_utc.isoformat()
    hr_klga = p1["hourly_temp_c"][valid_utc.isoformat()]
    assert hr_klga["mean"] == pytest.approx(5.0)
    assert hr_klga["p10"] == pytest.approx(3.0)
    assert hr_klga["p90"] == pytest.approx(7.0)
    calls_after_first = fake_ee.get_info_calls

    # Second call for EDDM within TTL hits batch cache -> zero extra GEE RPCs!
    clock.advance(timedelta(minutes=10))
    p2 = await feed.get_shadow_payload(eddm, stations_batch=[klga, eddm])
    assert p2["hourly_temp_c"][valid_utc.isoformat()]["mean"] == pytest.approx(2.5)
    assert fake_ee.get_info_calls == calls_after_first


@pytest.mark.asyncio
async def test_weathernext_shadow_negative_ttl_cooldown_on_error() -> None:
    t0 = datetime(2026, 12, 21, 6, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    klga = get_station("KLGA")
    assert klga is not None

    fake_ee = _FakeEE(init_ms=int(t0.timestamp() * 1000), features=[], fail_on_get_info=True)
    feed = WeatherNextGeeShadowFeed(
        clock=clock,
        enabled=True,
        failure_cooldown_minutes=20,
        ee_module=fake_ee,
    )

    assert await feed.get_shadow_payload(klga, stations_batch=[klga]) == {}
    first_calls = fake_ee.get_info_calls
    assert first_calls == 1

    # Within 20m cooldown -> zero retries
    clock.advance(timedelta(minutes=5))
    assert await feed.get_shadow_payload(klga, stations_batch=[klga]) == {}
    assert fake_ee.get_info_calls == first_calls

    # After 20m cooldown expires -> retry happens
    clock.advance(timedelta(minutes=16))
    assert await feed.get_shadow_payload(klga, stations_batch=[klga]) == {}
    assert fake_ee.get_info_calls == first_calls + 1


def test_weathernext_strict_pub_latency_rejects_unreleased_cycle() -> None:
    """When strict_pub_latency=True, cycles whose init + default_pub_latency > cutoff are rejected."""
    cutoff = datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc)
    init_utc = datetime(2026, 12, 21, 2, 0, tzinfo=timezone.utc)  # only 3h before cutoff (< 6h pub_latency)
    klga = get_station("KLGA")
    assert klga is not None

    fake_ee = _FakeEE(
        init_ms=int(init_utc.timestamp() * 1000),
        features=[
            {
                "properties": {
                    "icao": "KLGA",
                    "forecast_time": int((init_utc + timedelta(hours=12)).timestamp() * 1000),
                    "temperature_2m_mean": 280.15,
                }
            }
        ],
    )
    feed = WeatherNextGeeShadowFeed(enabled=True, ee_module=fake_ee)
    # Without strict_pub_latency -> accepted; with strict_pub_latency -> rejected (3h < 6h).
    assert "KLGA" in feed.fetch_batch_sync([klga], as_of_utc=cutoff, strict_pub_latency=False)
    assert feed.fetch_batch_sync([klga], as_of_utc=cutoff, strict_pub_latency=True) == {}


def test_weathernext_uses_native_projection_without_scale_override() -> None:
    """Both fetch_batch_sync and probe_collection_sync must pass projection=img.projection() with NO scale= arg."""
    init_utc = datetime(2026, 12, 21, 0, 0, tzinfo=timezone.utc)
    valid_utc = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    ksfo = get_station("KSFO")
    assert ksfo is not None

    fake_ee = _FakeEE(
        init_ms=int(init_utc.timestamp() * 1000),
        features=[
            {
                "properties": {
                    "icao": "KSFO",
                    "forecast_time": int(valid_utc.timestamp() * 1000),
                    "temperature_2m_mean": 285.15,
                    "temperature_2m_p10": 283.15,
                    "temperature_2m_p90": 287.15,
                }
            }
        ],
    )
    feed = WeatherNextGeeShadowFeed(enabled=True, ee_module=fake_ee)

    batch = feed.fetch_batch_sync([ksfo], as_of_utc=datetime(2026, 12, 21, 6, 0, tzinfo=timezone.utc))
    assert "KSFO" in batch
    assert len(fake_ee.sample_regions_calls) == 1
    call_batch = fake_ee.sample_regions_calls[0]
    assert "scale" not in call_batch
    assert call_batch.get("projection") == {
        "type": "Projection",
        "crs": "EPSG:4326",
        "transform": [0.05, 0, -180.025, 0, -0.05, 90.025],
    }

    probe = feed.probe_collection_sync(sample_station=ksfo)
    assert probe["accessible"] is True
    assert probe["sample_temp_c"]["mean"] == pytest.approx(12.0)
    assert len(fake_ee.sample_regions_calls) == 2
    call_probe = fake_ee.sample_regions_calls[1]
    assert "scale" not in call_probe
    assert call_probe.get("projection") == call_batch["projection"]
