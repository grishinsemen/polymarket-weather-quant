"""NOAA NBM v5.0 (NBS/NBP) and LAMP (LAV) ASCII station bulletin parser & async client."""

from __future__ import annotations

import logging
import math
import re
from datetime import date, datetime, timedelta, timezone
from typing import Sequence
from zoneinfo import ZoneInfo

import httpx

from weather_quant.domain.clock import Clock, SystemClock, ensure_utc
from weather_quant.domain.models import Station
from weather_quant.feeds.models import ExternalMosForecast, MosFeedSource

logger = logging.getLogger(__name__)

NOAA_NBM_NBS_S3_URL = "https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.{ymd}/{cycle:02d}/text/blend_nbstx.t{cycle:02d}z"
NOAA_NBM_NBP_S3_URL = "https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.{ymd}/{cycle:02d}/text/blend_nbptx.t{cycle:02d}z"
NOAA_NBM_NBS_URL = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/blend/prod/blend.{ymd}/{cycle:02d}/text/blend_nbstx.t{cycle:02d}z"
NOAA_LAMP_LAV_URL = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/lmp/prod/lav.{ymd}/lav_{cycle:02d}z.txt"

_HEADER_RE = re.compile(
    r"^\s*([A-Z0-9]{4,6})\s+(?:NBM|NBS|NBP|LAMP|LAV).*?(\d{1,2})/(\d{1,2})/(\d{4})\s+(\d{2})(\d{2})\s+UTC",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

_NBP_QUANTILE_ROWS: dict[str, str] = {
    "TXNP1": "p10",
    "TXNP2": "p25",
    "TXNP5": "p50",
    "TXNP7": "p75",
    "TXNP9": "p90",
}


def _f_to_c(temp_f: float) -> float:
    return round((temp_f - 32.0) * 5.0 / 9.0, 3)


def _f_delta_to_c(delta_f: float) -> float:
    """Convert a temperature spread/std-dev from °F to °C without offset."""
    return round(delta_f * 5.0 / 9.0, 3)


def _find_station_block(raw_text: str, target_icao: str) -> tuple[datetime, list[str]] | None:
    lines = raw_text.splitlines()
    for idx, line in enumerate(lines):
        m = _HEADER_RE.match(line)
        if m and m.group(1).upper() == target_icao:
            month, day, year = int(m.group(2)), int(m.group(3)), int(m.group(4))
            hour, minute = int(m.group(5)), int(m.group(6))
            issued_at = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
            body: list[str] = []
            for follow in lines[idx + 1 : idx + 35]:
                if _HEADER_RE.match(follow):
                    break
                if not follow.strip() and body:
                    break
                if follow.strip():
                    body.append(follow)
            return issued_at, body
    return None


def _extract_aligned_row(
    line: str,
    header_cols: Sequence[int],
    n_cols: int,
) -> list[float | None]:
    """Extract numeric tokens aligned either densely by index or by column position."""
    cleaned = line.replace("|", " ")
    tokens = cleaned.strip().split()
    data_tokens = tokens[1:] if len(tokens) > 1 else []
    if len(data_tokens) == n_cols:
        dense: list[float | None] = []
        for tok in data_tokens:
            try:
                dense.append(float(tok))
            except ValueError:
                dense.append(None)
        return dense

    # Sparse row (e.g., TXN/XND only populated under 00Z and 12Z): align by column end index
    aligned: list[float | None] = [None] * n_cols
    first_tok_end = len(cleaned) - len(cleaned.lstrip()) + len(tokens[0]) if tokens else 0
    for m in _NUMBER_RE.finditer(cleaned[first_tok_end:]):
        col_pos = first_tok_end + m.end() - 1
        best_idx = min(range(len(header_cols)), key=lambda i: abs(header_cols[i] - col_pos))
        aligned[best_idx] = float(m.group(0))
    return aligned


def _step_timestamps(
    issued_at: datetime,
    hours_row: Sequence[int],
    fhrs_row: Sequence[int] | None = None,
) -> list[datetime]:
    if fhrs_row and len(fhrs_row) == len(hours_row):
        return [issued_at + timedelta(hours=int(fhr)) for fhr in fhrs_row]
    dts: list[datetime] = []
    cur_dt = issued_at
    for idx, hr in enumerate(hours_row):
        delta_h = (hr - cur_dt.hour) % 24
        if delta_h == 0 and idx > 0:
            delta_h = 24
        cur_dt = cur_dt + timedelta(hours=delta_h)
        dts.append(cur_dt)
    return dts


def _parse_header_columns(body: Sequence[str], target_labels: set[str]) -> tuple[list[int], list[int]]:
    for line in body:
        cleaned = line.replace("|", " ")
        tokens = cleaned.strip().split()
        if tokens and tokens[0].upper() in target_labels:
            first_end = len(cleaned) - len(cleaned.lstrip()) + len(tokens[0])
            hours: list[int] = []
            cols: list[int] = []
            for m in _NUMBER_RE.finditer(cleaned[first_end:]):
                val = int(float(m.group(0)))
                hours.append(val)
                cols.append(first_end + m.end() - 1)
            if hours:
                return hours, cols
    return [], []


def parse_noaa_text_bulletin(
    raw_text: str,
    *,
    station: Station,
    target_local_date: date,
    source: MosFeedSource = "noaa_nbm_nbs",
    ingested_at_utc: datetime | None = None,
) -> ExternalMosForecast | None:
    """Parse a NOAA NBS (NBM v5.0) or LAV (LAMP) ASCII station bulletin block.

    Extracts hourly ``TMP`` (°F -> °C) plus optional ``TSD``, ``TXN``, ``XND`` aligned
    to ``UTC``/``HR`` columns and maps them onto ``target_local_date`` in ``station.timezone``.
    """
    target_icao = station.icao.strip().upper()
    found = _find_station_block(raw_text, target_icao)
    if found is None:
        return None
    issued_at, body = found

    hours_row, hour_cols = _parse_header_columns(body, {"UTC", "HR"})
    fhrs_row, fhr_cols = _parse_header_columns(body, {"FHR"})
    if not hours_row:
        hours_row, hour_cols = fhrs_row, fhr_cols
    if not hours_row:
        return None

    rows_by_label: dict[str, list[float | None]] = {}
    for line in body:
        tokens = line.replace("|", " ").strip().split()
        if not tokens:
            continue
        label = tokens[0].upper()
        if label in {"TMP", "TSD", "TXN", "XND", "DPT", "SKY", "WDR", "WSP"} and label not in rows_by_label:
            rows_by_label[label] = _extract_aligned_row(line, hour_cols, len(hours_row))

    tmp_row = rows_by_label.get("TMP")
    txn_row = rows_by_label.get("TXN")
    xnd_row = rows_by_label.get("XND")
    tsd_row = rows_by_label.get("TSD")
    dpt_row = rows_by_label.get("DPT")
    sky_row = rows_by_label.get("SKY")
    wdr_row = rows_by_label.get("WDR")
    wsp_row = rows_by_label.get("WSP")
    if not tmp_row and not txn_row:
        return None

    timestamps = _step_timestamps(
        issued_at, hours_row, fhrs_row if len(fhrs_row) == len(hours_row) else None
    )
    station_tz = ZoneInfo(station.timezone)
    day_temps_c: list[float] = []
    hourly_map: dict[str, float] = {}
    tsd_vals_c: list[float] = []
    day_wind_ms: list[float] = []
    day_wdir_sin: list[float] = []
    day_wdir_cos: list[float] = []
    day_dpt_c: list[float] = []
    day_rh_pct: list[float] = []
    day_sky_pct: list[float] = []
    txn_high_c: float | None = None
    txn_low_c: float | None = None
    xnd_high_c: float | None = None
    xnd_low_c: float | None = None

    for idx, cur_dt in enumerate(timestamps):
        if tmp_row and idx < len(tmp_row) and tmp_row[idx] is not None:
            if cur_dt.astimezone(station_tz).date() == target_local_date:
                temp_c = _f_to_c(float(tmp_row[idx]))
                day_temps_c.append(temp_c)
                hourly_map[cur_dt.isoformat()] = temp_c
                if tsd_row and idx < len(tsd_row) and tsd_row[idx] is not None and tsd_row[idx] > 0:
                    tsd_vals_c.append(_f_delta_to_c(float(tsd_row[idx])))
                if dpt_row and idx < len(dpt_row) and dpt_row[idx] is not None:
                    td_c = _f_to_c(float(dpt_row[idx]))
                    day_dpt_c.append(td_c)
                    rh = 100.0 * math.exp((17.625 * td_c) / (243.04 + td_c) - (17.625 * temp_c) / (243.04 + temp_c))
                    day_rh_pct.append(max(0.0, min(100.0, rh)))
                if sky_row and idx < len(sky_row) and sky_row[idx] is not None:
                    day_sky_pct.append(max(0.0, min(100.0, float(sky_row[idx]))))
                if wsp_row and idx < len(wsp_row) and wsp_row[idx] is not None and float(wsp_row[idx]) >= 0.0:
                    day_wind_ms.append(float(wsp_row[idx]) * 0.514444)
                if wdr_row and idx < len(wdr_row) and wdr_row[idx] is not None:
                    # NOAA NBS/LAV encodes WDR in tens of degrees (01..36 -> 10..360 deg)
                    wdr_raw = float(wdr_row[idx])
                    deg = wdr_raw * 10.0 if wdr_raw <= 36.0 else wdr_raw
                    rad_ang = math.radians(deg)
                    day_wdir_sin.append(math.sin(rad_ang))
                    day_wdir_cos.append(math.cos(rad_ang))

        if txn_row and idx < len(txn_row) and txn_row[idx] is not None:
            xnd_val = float(xnd_row[idx]) if (xnd_row and idx < len(xnd_row) and xnd_row[idx] is not None) else None
            if cur_dt.hour == 0:
                if (cur_dt - timedelta(hours=1)).astimezone(station_tz).date() == target_local_date:
                    txn_high_c = _f_to_c(float(txn_row[idx]))
                    if xnd_val is not None and xnd_val > 0:
                        xnd_high_c = _f_delta_to_c(xnd_val)
            elif cur_dt.hour == 12:
                if cur_dt.astimezone(station_tz).date() == target_local_date:
                    txn_low_c = _f_to_c(float(txn_row[idx]))
                    if xnd_val is not None and xnd_val > 0:
                        xnd_low_c = _f_delta_to_c(xnd_val)

    predicted_high_c = txn_high_c if txn_high_c is not None else (max(day_temps_c) if day_temps_c else None)
    predicted_low_c = txn_low_c if txn_low_c is not None else (min(day_temps_c) if day_temps_c else None)
    if predicted_high_c is None and predicted_low_c is None:
        return None

    tsd_mean_c = round(sum(tsd_vals_c) / len(tsd_vals_c), 3) if tsd_vals_c else None
    uncertainty_c = (
        xnd_high_c
        if xnd_high_c is not None
        else (xnd_low_c if xnd_low_c is not None else tsd_mean_c)
    )

    latency_min = 75 if source == "noaa_nbm_nbs" else 55
    available = issued_at + timedelta(minutes=latency_min)
    if ingested_at_utc is not None:
        ing_utc = ensure_utc(ingested_at_utc)
        if ing_utc > available:
            available = ing_utc

    meta: dict[str, object] = {"n_hours": len(day_temps_c)}
    if xnd_high_c is not None:
        meta["xnd_high_c"] = xnd_high_c
    if xnd_low_c is not None:
        meta["xnd_low_c"] = xnd_low_c
    if tsd_mean_c is not None:
        meta["tsd_mean_c"] = tsd_mean_c
    atmo: dict[str, float] = {}
    if day_wind_ms:
        atmo["wind_speed_mean_ms"] = round(sum(day_wind_ms) / len(day_wind_ms), 3)
    if day_wdir_sin and day_wdir_cos:
        atmo["wind_dir_sin"] = round(sum(day_wdir_sin) / len(day_wdir_sin), 4)
        atmo["wind_dir_cos"] = round(sum(day_wdir_cos) / len(day_wdir_cos), 4)
    if day_dpt_c:
        atmo["dewpoint_mean_c"] = round(sum(day_dpt_c) / len(day_dpt_c), 3)
    if day_rh_pct:
        atmo["relative_humidity_mean"] = round(sum(day_rh_pct) / len(day_rh_pct), 2)
    if day_sky_pct:
        atmo["cloud_cover_mean"] = round(sum(day_sky_pct) / len(day_sky_pct), 2)
    if atmo:
        meta["atmo_covariates"] = atmo

    return ExternalMosForecast(
        source=source,
        station_icao=target_icao,
        local_date=target_local_date,
        issued_at_utc=issued_at,
        available_at_utc=available,
        predicted_high_c=predicted_high_c,
        predicted_low_c=predicted_low_c,
        uncertainty_c=uncertainty_c,
        hourly_temps_c=hourly_map,
        metadata=meta,
    )


def parse_nbm_nbp_bulletin(
    raw_text: str,
    *,
    station: Station,
    target_local_date: date,
    ingested_at_utc: datetime | None = None,
) -> ExternalMosForecast | None:
    """Parse NOAA NBP probabilistic ASCII bulletin (``TXNMN``, ``TXNSD``, ``TXNP1..9``)."""
    target_icao = station.icao.strip().upper()
    found = _find_station_block(raw_text, target_icao)
    if found is None:
        return None
    issued_at, body = found

    hours_row, hour_cols = _parse_header_columns(body, {"UTC"})
    fhrs_row, fhr_cols = _parse_header_columns(body, {"FHR"})
    if not hours_row:
        return None
    col_positions = hour_cols if len(hour_cols) == len(hours_row) else fhr_cols

    rows_by_label: dict[str, list[float | None]] = {}
    wanted = {"TXNMN", "TXNSD", *_NBP_QUANTILE_ROWS.keys()}
    for line in body:
        tokens = line.replace("|", " ").strip().split()
        if not tokens:
            continue
        label = tokens[0].upper()
        if label in wanted and label not in rows_by_label:
            rows_by_label[label] = _extract_aligned_row(line, col_positions, len(hours_row))

    if "TXNMN" not in rows_by_label and not any(k in rows_by_label for k in _NBP_QUANTILE_ROWS):
        return None

    timestamps = _step_timestamps(
        issued_at, hours_row, fhrs_row if len(fhrs_row) == len(hours_row) else None
    )
    station_tz = ZoneInfo(station.timezone)

    high_mean_c: float | None = None
    low_mean_c: float | None = None
    high_std_c: float | None = None
    low_std_c: float | None = None
    high_quantiles: dict[str, float] = {}
    low_quantiles: dict[str, float] = {}

    txnmn_row = rows_by_label.get("TXNMN")
    txnsd_row = rows_by_label.get("TXNSD")

    for idx, cur_dt in enumerate(timestamps):
        is_high_col = (
            cur_dt.hour == 0
            and (cur_dt - timedelta(hours=1)).astimezone(station_tz).date() == target_local_date
        )
        is_low_col = (
            cur_dt.hour == 12
            and cur_dt.astimezone(station_tz).date() == target_local_date
        )
        if not is_high_col and not is_low_col:
            continue

        mean_val = (
            _f_to_c(float(txnmn_row[idx]))
            if (txnmn_row and idx < len(txnmn_row) and txnmn_row[idx] is not None)
            else None
        )
        std_val = (
            _f_delta_to_c(float(txnsd_row[idx]))
            if (txnsd_row and idx < len(txnsd_row) and txnsd_row[idx] is not None and txnsd_row[idx] > 0)
            else None
        )
        q_map: dict[str, float] = {}
        for row_key, q_name in _NBP_QUANTILE_ROWS.items():
            q_row = rows_by_label.get(row_key)
            if q_row and idx < len(q_row) and q_row[idx] is not None:
                q_map[q_name] = _f_to_c(float(q_row[idx]))

        if is_high_col:
            if mean_val is not None:
                high_mean_c = mean_val
            elif "p50" in q_map:
                high_mean_c = q_map["p50"]
            if std_val is not None:
                high_std_c = std_val
            if q_map:
                high_quantiles = q_map
        elif is_low_col:
            if mean_val is not None:
                low_mean_c = mean_val
            elif "p50" in q_map:
                low_mean_c = q_map["p50"]
            if std_val is not None:
                low_std_c = std_val
            if q_map:
                low_quantiles = q_map

    if high_mean_c is None and low_mean_c is None:
        return None

    available = issued_at + timedelta(minutes=75)
    if ingested_at_utc is not None:
        ing_utc = ensure_utc(ingested_at_utc)
        if ing_utc > available:
            available = ing_utc

    meta: dict[str, object] = {}
    if high_quantiles:
        meta["nbp_high_quantiles_c"] = high_quantiles
    if low_quantiles:
        meta["nbp_low_quantiles_c"] = low_quantiles

    return ExternalMosForecast(
        source="noaa_nbm_nbp",
        station_icao=target_icao,
        local_date=target_local_date,
        issued_at_utc=issued_at,
        available_at_utc=available,
        predicted_high_c=high_mean_c,
        predicted_low_c=low_mean_c,
        uncertainty_c=high_std_c if high_std_c is not None else low_std_c,
        hourly_temps_c={},
        metadata=meta,
    )


def _index_bulletin_blocks(raw_text: str) -> dict[str, str]:
    """Index ASCII bulletin text by 4-char station header (keeps only US/K-prefix & P* blocks)."""
    blocks: dict[str, str] = {}
    current_icao: str | None = None
    buf: list[str] = []
    for line in raw_text.splitlines():
        m = _HEADER_RE.match(line)
        if m:
            if current_icao is not None and buf:
                blocks[current_icao] = "\n".join(buf)
            cand = m.group(1).upper()
            if cand.startswith(("K", "P")):
                current_icao = cand
                buf = [line]
            else:
                current_icao = None
                buf = []
        elif current_icao is not None:
            buf.append(line)
    if current_icao is not None and buf:
        blocks[current_icao] = "\n".join(buf)
    return blocks


class NoaaTextMosClient:
    """Async client fetching NOAA NBS/NBP (NBM v5.0) and LAMP (LAV) text bulletins."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
        timeout_seconds: float = 25.0,
    ) -> None:
        self._external_client = client
        self._clock: Clock = clock or SystemClock()
        self._timeout_seconds = timeout_seconds
        self._nbm_block_cache: dict[tuple[str, int], dict[str, str]] = {}
        self._nbp_block_cache: dict[tuple[str, int], dict[str, str]] = {}

    async def _fetch_station_block(
        self,
        url_templates: Sequence[str],
        cache: dict[tuple[str, int], dict[str, str]],
        target_icao: str,
        cycle_utc: datetime | None,
    ) -> str | None:
        if cycle_utc is not None:
            candidate_refs = [ensure_utc(cycle_utc)]
        else:
            # Account for ~75m NBM publication latency and fall back one 6h cycle if missing.
            base = ensure_utc(self._clock.now()) - timedelta(minutes=75)
            candidate_refs = [base, base - timedelta(hours=6)]

        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        try:
            for ref in candidate_refs:
                ymd = ref.strftime("%Y%m%d")
                cycle_hour = (ref.hour // 6) * 6
                cache_key = (ymd, cycle_hour)
                blocks = cache.get(cache_key)
                if blocks is None:
                    text_body: str | None = None
                    for tpl in url_templates:
                        url = tpl.format(ymd=ymd, cycle=cycle_hour)
                        try:
                            resp = await client.get(url)
                            if resp.status_code in {403, 404}:
                                continue
                            resp.raise_for_status()
                            text_body = resp.text
                            break
                        except Exception as exc:
                            logger.debug("NOAA text URL %s failed: %s", url, exc)
                    if text_body is None:
                        continue
                    blocks = _index_bulletin_blocks(text_body)
                    if len(cache) >= 2:
                        cache.clear()
                    cache[cache_key] = blocks
                return blocks.get(target_icao)
            return None
        finally:
            if owns:
                await client.aclose()

    async def fetch_nbm_nbs(
        self,
        station: Station,
        target_local_date: date,
        *,
        cycle_utc: datetime | None = None,
    ) -> ExternalMosForecast | None:
        """Fetch NOAA NBM NBS ASCII bulletin (AWS S3 primary, NOMADS fallback)."""
        target_icao = station.icao.strip().upper()
        station_block = await self._fetch_station_block(
            (NOAA_NBM_NBS_S3_URL, NOAA_NBM_NBS_URL),
            self._nbm_block_cache,
            target_icao,
            cycle_utc,
        )
        if not station_block:
            return None
        return parse_noaa_text_bulletin(
            station_block,
            station=station,
            target_local_date=target_local_date,
            source="noaa_nbm_nbs",
            ingested_at_utc=self._clock.now(),
        )

    async def fetch_nbm_nbp(
        self,
        station: Station,
        target_local_date: date,
        *,
        cycle_utc: datetime | None = None,
    ) -> ExternalMosForecast | None:
        """Fetch NOAA NBM NBP quantile ASCII bulletin from public AWS S3."""
        target_icao = station.icao.strip().upper()
        station_block = await self._fetch_station_block(
            (NOAA_NBM_NBP_S3_URL,),
            self._nbp_block_cache,
            target_icao,
            cycle_utc,
        )
        if not station_block:
            return None
        return parse_nbm_nbp_bulletin(
            station_block,
            station=station,
            target_local_date=target_local_date,
            ingested_at_utc=self._clock.now(),
        )
