"""Tests for Point 1: 15 verified Non-US ICAO station expansion + DWD ICON-D2 v1 URL + expanded national local NWP."""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import httpx
import pytest

from weather_quant.discovery.stations import STATION_CATALOG, get_station, list_stations
from weather_quant.domain.clock import VirtualClock
from weather_quant.feeds.direct_nwp import (
    DWD_ICON_D2_BASE,
    NATIONAL_LOCAL_MODEL_BY_STATION,
    DirectNwpShadowFeed,
    build_dwd_icon_d2_url,
)
from weather_quant.feeds.mosmix import ICAO_TO_DWD_STATION_ID
from weather_quant.feeds.shadow_models import select_shadow_models_for_station
from weather_quant.probability.student_t_emos import region_of_station


NEW_NON_US_ICAOS = (
    "FACT",
    "MPMG",
    "OEJN",
    "OPKC",
    "RCSS",
    "RPLL",
    "WMKK",
    "ZBAA",
    "ZGGG",
    "ZGSZ",
    "ZHHH",
    "ZSPD",
    "ZSQD",
    "ZUCK",
    "ZUUU",
)


def test_15_new_non_us_stations_verified_catalog_and_mosmix() -> None:
    assert len(list_stations()) >= 56
    for icao in NEW_NON_US_ICAOS:
        st = get_station(icao)
        assert st is not None, f"{icao} missing from STATION_CATALOG"
        assert st.icao == icao
        assert st.country.upper() != "US"
        # Valid IANA timezone and coordinates
        tz = ZoneInfo(st.timezone)
        assert tz is not None
        assert -90.0 <= st.lat <= 90.0
        assert -180.0 <= st.lon <= 180.0
        assert st.elevation_m >= 0.0
        # Verified DWD MOSMIX_L station ID present
        assert icao in ICAO_TO_DWD_STATION_ID, f"{icao} missing DWD MOSMIX_L ID"
        # Maps cleanly into ASIA_OTHER EMOS calibration pool
        assert region_of_station(st) == "ASIA_OTHER"
        # Shadow model selector produces valid ensemble + high-res sets
        ens_m, hr_m, _ = select_shadow_models_for_station(st)
        assert ens_m == ("ecmwf_aifs025", "ncep_aigefs025")
        assert len(hr_m) >= 4


def test_dwd_icon_d2_v1_url_and_expanded_national_local_models() -> None:
    assert DWD_ICON_D2_BASE == "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p"
    cyc = datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc)
    assert (
        build_dwd_icon_d2_url(cyc, 1)
        == "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p/T_2M/r/2026-12-13T18%3A00/s/PT001H00M.grib2"
    )
    assert (
        build_dwd_icon_d2_url(cyc, 24, param="TMAX_2M")
        == "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p/TMAX_2M/r/2026-12-13T18%3A00/s/PT024H00M.grib2"
    )
    assert (
        build_dwd_icon_d2_url(cyc, 12, param="TMIN_2M")
        == "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p/TMIN_2M/r/2026-12-13T18%3A00/s/PT012H00M.grib2"
    )

    for icao in ("LFPG", "EGLL", "LOWW", "EPWA", "EFHK", "LIRF", "RKSI", "RKPK", "ZSPD", "ZBAA"):
        assert icao in NATIONAL_LOCAL_MODEL_BY_STATION
        assert icao in STATION_CATALOG


@pytest.mark.asyncio
async def test_dwd_icon_d2_probe_emits_tmax_and_tmin_urls() -> None:
    now_u = datetime(2026, 12, 13, 20, 0, tzinfo=timezone.utc)
    clock = VirtualClock(now_u)
    eddm = get_station("EDDM")
    assert eddm is not None

    seen_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if "opendata.dwd.de/weather/nwp/v1/m/icon-d2/p/T_2M/r/" in url and request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": "793550"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        feed = DirectNwpShadowFeed(clock=clock, client=client, enabled=True, enable_grib2_decode=False)
        payload = await feed.get_shadow_payload(eddm)
        dwd = payload.get("dwd_icon_d2_cycle")
        assert isinstance(dwd, dict)
        assert dwd["content_length"] == 793550
        assert "/p/T_2M/r/" in dwd["probe_url"]
        assert "/p/TMAX_2M/r/" in dwd["tmax_probe_url"]
        assert "/p/TMIN_2M/r/" in dwd["tmin_probe_url"]
