"""DWD MOSMIX_S/L KMZ/KML parser and async client (opendata.dwd.de, CC-BY-4.0)."""

from __future__ import annotations

import io
import math
import zipfile
from datetime import date, datetime, timedelta, timezone
from typing import Any
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo

import httpx

from weather_quant.domain.clock import Clock, SystemClock
from weather_quant.domain.models import Station
from weather_quant.feeds.models import ExternalMosForecast

DWD_MOSMIX_S_URL_TEMPLATE = (
    "https://opendata.dwd.de/weather/local_forecasts/mos/MOSMIX_L/single_stations/"
    "{dwd_station_id}/kml/MOSMIX_L_LATEST_{dwd_station_id}.kmz"
)
# Verified DWD MOSMIX_L 5-digit WMO station IDs for cataloged non-US ICAO airports.
ICAO_TO_DWD_STATION_ID: dict[str, str] = {
    "EDDM": "10870",
    "EGLL": "03772",
    "EGLC": "P0478",
    "LFPB": "07150",
    "LFPG": "07157",
    "EHAM": "06240",
    "RKSI": "47113",
    "RKPK": "47153",
    "RJTT": "47671",
    "LEMD": "08221",
    "LIRF": "16242",
    "LOWW": "11036",
    "LSZH": "06670",
    "UUEE": "27613",
    "WSSS": "48698",
    "VILK": "42369",
    "VIDP": "42181",
    "MMMX": "76679",
    "SBGR": "83779",
    "SAEZ": "87576",
    "CYYZ": "71624",
    "LTAC": "17128",
    "NZWN": "93436",
    "EFHK": "02974",
    "LIMC": "16066",
    "EPWA": "12375",
    "UUWW": "P0567",
    "LTFM": "F9731",
    "LLBG": "40180",
    # Verified Non-US expansion (HTTP 200 on DWD MOSMIX_L_LATEST_{id}.kmz)
    "FACT": "68816",
    "MPMG": "78792",
    "OEJN": "41024",
    "OPKC": "41780",
    "RCSS": "58968",
    "RPLL": "98429",
    "WMKK": "48647",
    "ZBAA": "54511",
    "ZGGG": "59287",
    "ZGSZ": "59493",
    "ZHHH": "57494",
    "ZSPD": "58362",
    "ZSQD": "54857",
    "ZUCK": "57516",
    "ZUUU": "56187",
}
# P95 publication latency for DWD MOSMIX_S/L (~60 min after issue time)
MOSMIX_PUB_LATENCY_MINUTES = 60


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_iso_utc(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _parse_float_series(text: str | None) -> list[float | None]:
    if not text:
        return []
    out: list[float | None] = []
    for tok in text.split():
        if tok in {"-", "NaN", "nan", "None"}:
            out.append(None)
        else:
            try:
                out.append(float(tok))
            except ValueError:
                out.append(None)
    return out


def parse_mosmix_kml(
    raw_bytes: bytes,
    *,
    station: Station,
    target_local_date: date,
    ingested_at_utc: datetime | None = None,
) -> ExternalMosForecast | None:
    """Parse a DWD MOSMIX KMZ or KML payload into a normalized ExternalMosForecast.

    Extracts 2m temperature ``TTT`` (Kelvin -> °C) and forecast error ``E_TTT`` (K -> °C)
    for ``target_local_date`` in ``station.timezone``.
    """
    xml_bytes = raw_bytes
    if raw_bytes[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            kml_names = [n for n in zf.namelist() if n.lower().endswith(".kml")]
            if not kml_names:
                return None
            xml_bytes = zf.read(kml_names[0])

    root = ET.fromstring(xml_bytes)
    issue_time: datetime | None = None
    timestamps: list[datetime] = []
    series_by_name: dict[str, list[float | None]] = {}

    for elem in root.iter():
        name = _strip_ns(elem.tag)
        if name == "IssueTime" and elem.text:
            issue_time = _parse_iso_utc(elem.text)
        elif name == "TimeStep" and elem.text:
            timestamps.append(_parse_iso_utc(elem.text))
        elif name == "Forecast":
            el_name = None
            for k, v in elem.attrib.items():
                if _strip_ns(k) == "elementName":
                    el_name = v
                    break
            if el_name in {"TTT", "E_TTT", "TX", "TN", "FF", "DD", "Td", "PPPP", "N", "Neff", "Rad1h"}:
                for child in elem:
                    if _strip_ns(child.tag) == "value":
                        series_by_name[el_name] = _parse_float_series(child.text)

    ttt = series_by_name.get("TTT") or []
    if not timestamps or not ttt:
        return None

    station_tz = ZoneInfo(station.timezone)
    day_temps_c: list[float] = []
    day_errs_c: list[float] = []
    day_tx_c: list[float] = []
    day_tn_c: list[float] = []
    hourly_map: dict[str, float] = {}
    e_ttt = series_by_name.get("E_TTT") or []
    tx = series_by_name.get("TX") or []
    tn = series_by_name.get("TN") or []
    ff = series_by_name.get("FF") or []
    dd = series_by_name.get("DD") or []
    td = series_by_name.get("Td") or []
    pppp = series_by_name.get("PPPP") or []
    cloud_s = series_by_name.get("Neff") or series_by_name.get("N") or []
    rad1h = series_by_name.get("Rad1h") or []

    prev_local_date = target_local_date - timedelta(days=1)
    day_wind_ms: list[float] = []
    day_wdir_sin: list[float] = []
    day_wdir_cos: list[float] = []
    day_td_c: list[float] = []
    day_rh_pct: list[float] = []
    day_cloud_pct: list[float] = []
    day_pres_hpa: list[float] = []
    prev_pres_hpa: list[float] = []
    day_rad_vals: list[float] = []

    for idx, ts in enumerate(timestamps):
        local_dt = ts.astimezone(station_tz)
        if local_dt.date() == prev_local_date and idx < len(pppp) and pppp[idx] is not None:
            prev_pres_hpa.append(float(pppp[idx]) / 100.0)  # type: ignore[arg-type]
        if idx < len(tx) and tx[idx] is not None:
            if (
                (ts - timedelta(hours=6)).astimezone(station_tz).date() == target_local_date
                and (ts - timedelta(hours=1)).astimezone(station_tz).date() == target_local_date
            ):
                day_tx_c.append(round(float(tx[idx]) - 273.15, 3))  # type: ignore[arg-type]
        if idx < len(tn) and tn[idx] is not None:
            shifted_tn = (ts - timedelta(hours=1)).astimezone(station_tz)
            if (
                local_dt.date() == target_local_date
                and shifted_tn.date() == target_local_date
                and shifted_tn.hour <= 13
            ):
                day_tn_c.append(round(float(tn[idx]) - 273.15, 3))  # type: ignore[arg-type]

        if idx >= len(ttt) or ttt[idx] is None:
            continue
        if local_dt.date() != target_local_date:
            continue
        temp_c = round(float(ttt[idx]) - 273.15, 3)  # type: ignore[arg-type]
        day_temps_c.append(temp_c)
        hourly_map[ts.isoformat()] = temp_c
        if idx < len(e_ttt) and e_ttt[idx] is not None:
            day_errs_c.append(float(e_ttt[idx]))  # type: ignore[arg-type]
        if idx < len(ff) and ff[idx] is not None and float(ff[idx]) >= 0.0:  # type: ignore[arg-type]
            day_wind_ms.append(float(ff[idx]))  # type: ignore[arg-type]
        if idx < len(dd) and dd[idx] is not None:
            rad_ang = math.radians(float(dd[idx]))  # type: ignore[arg-type]
            day_wdir_sin.append(math.sin(rad_ang))
            day_wdir_cos.append(math.cos(rad_ang))
        if idx < len(td) and td[idx] is not None:
            td_c = float(td[idx]) - 273.15  # type: ignore[arg-type]
            day_td_c.append(td_c)
            # Magnus relative humidity (%)
            rh = 100.0 * math.exp((17.625 * td_c) / (243.04 + td_c) - (17.625 * temp_c) / (243.04 + temp_c))
            day_rh_pct.append(max(0.0, min(100.0, rh)))
        if idx < len(cloud_s) and cloud_s[idx] is not None:
            day_cloud_pct.append(max(0.0, min(100.0, float(cloud_s[idx]))))  # type: ignore[arg-type]
        if idx < len(pppp) and pppp[idx] is not None:
            day_pres_hpa.append(float(pppp[idx]) / 100.0)  # type: ignore[arg-type]
        if idx < len(rad1h) and rad1h[idx] is not None and float(rad1h[idx]) >= 0.0:  # type: ignore[arg-type]
            day_rad_vals.append(float(rad1h[idx]))  # type: ignore[arg-type]

    if not day_temps_c:
        return None

    ttt_high = max(day_temps_c)
    ttt_low = min(day_temps_c)
    valid_tx = [v for v in day_tx_c if ttt_high - 0.5 <= v <= ttt_high + 2.5]
    valid_tn = [v for v in day_tn_c if ttt_low - 2.5 <= v <= ttt_low + 0.5]
    predicted_high_c = max([ttt_high, *valid_tx])
    predicted_low_c = min([ttt_low, *valid_tn])

    issued = issue_time or ingested_at_utc or datetime.now(timezone.utc)
    available = issued + timedelta(minutes=MOSMIX_PUB_LATENCY_MINUTES)
    if ingested_at_utc is not None and ingested_at_utc > available:
        available = ingested_at_utc

    meta: dict[str, Any] = {"n_hours": len(day_temps_c)}
    if valid_tx:
        meta["tx_c"] = max(valid_tx)
    if valid_tn:
        meta["tn_c"] = min(valid_tn)
    atmo: dict[str, float] = {}
    if day_wind_ms:
        atmo["wind_speed_mean_ms"] = round(sum(day_wind_ms) / len(day_wind_ms), 3)
    if day_wdir_sin and day_wdir_cos:
        atmo["wind_dir_sin"] = round(sum(day_wdir_sin) / len(day_wdir_sin), 4)
        atmo["wind_dir_cos"] = round(sum(day_wdir_cos) / len(day_wdir_cos), 4)
    if day_td_c:
        atmo["dewpoint_mean_c"] = round(sum(day_td_c) / len(day_td_c), 3)
    if day_rh_pct:
        atmo["relative_humidity_mean"] = round(sum(day_rh_pct) / len(day_rh_pct), 2)
    if day_cloud_pct:
        atmo["cloud_cover_mean"] = round(sum(day_cloud_pct) / len(day_cloud_pct), 2)
    if day_pres_hpa:
        p_mean = sum(day_pres_hpa) / len(day_pres_hpa)
        atmo["pressure_msl_mean_hpa"] = round(p_mean, 2)
        if prev_pres_hpa:
            atmo["pressure_msl_tendency_24h"] = round(p_mean - (sum(prev_pres_hpa) / len(prev_pres_hpa)), 2)
    if day_rad_vals:
        atmo["shortwave_rad_sum_kj_m2"] = round(sum(day_rad_vals), 1)
    if atmo:
        meta["atmo_covariates"] = atmo

    return ExternalMosForecast(
        source="dwd_mosmix",
        station_icao=station.icao.upper(),
        local_date=target_local_date,
        issued_at_utc=issued,
        available_at_utc=available,
        predicted_high_c=predicted_high_c,
        predicted_low_c=predicted_low_c,
        uncertainty_c=round(sum(day_errs_c) / len(day_errs_c), 3) if day_errs_c else None,
        hourly_temps_c=hourly_map,
        metadata=meta,
    )


class DwdMosmixClient:
    """Async client fetching DWD MOSMIX_L single-station KMZ bulletins."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._external_client = client
        self._clock: Clock = clock or SystemClock()
        self._timeout_seconds = timeout_seconds

    async def fetch_forecast(
        self,
        station: Station,
        target_local_date: date,
        *,
        dwd_station_id: str | None = None,
    ) -> ExternalMosForecast | None:
        icao_upper = station.icao.strip().upper()
        sid = (dwd_station_id or ICAO_TO_DWD_STATION_ID.get(icao_upper) or icao_upper).strip().upper()
        url = DWD_MOSMIX_S_URL_TEMPLATE.format(dwd_station_id=sid)
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        try:
            resp = await client.get(url)
            resp.raise_for_status()
            now_utc = self._clock.now()
            return parse_mosmix_kml(
                resp.content,
                station=station,
                target_local_date=target_local_date,
                ingested_at_utc=now_utc,
            )
        finally:
            if owns:
                await client.aclose()
