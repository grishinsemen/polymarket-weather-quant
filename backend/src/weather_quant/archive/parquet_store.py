"""Date/kind-partitioned Parquet archive writer & reader with strict temporal filtering."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import os
import shutil
import tempfile
import time
from array import array
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Literal, Mapping, Sequence, TypeVar
from uuid import uuid4
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from weather_quant.discovery.stations import STATION_CATALOG
from weather_quant.domain.models import (
    EnsembleSnapshot,
    MetarObservation,
    OrderBookSnapshot,
    OrderLevel,
)
from weather_quant.probability.engine import select_bias_candidates_by_local_date
from weather_quant.probability.student_t_emos import HIST_BIAS_DIRECT_NWP_KEYS

ArchiveKind = Literal["orderbook", "metar", "ensemble"]
TModel = TypeVar("TModel", OrderBookSnapshot, MetarObservation, EnsembleSnapshot)

ORDERBOOK_SCHEMA = pa.schema(
    [
        ("event_id", pa.string()),
        ("bucket_id", pa.string()),
        ("token_id", pa.string()),
        ("bids_json", pa.string()),
        ("asks_json", pa.string()),
        ("best_bid", pa.float64()),
        ("best_ask", pa.float64()),
        ("midpoint", pa.float64()),
        ("spread", pa.float64()),
        ("tick_size", pa.float64()),
        ("ingested_at_utc", pa.timestamp("us", tz="UTC")),
        ("is_stale", pa.bool_()),
    ]
)

METAR_SCHEMA = pa.schema(
    [
        ("station_icao", pa.string()),
        ("raw_report", pa.string()),
        ("observed_at_utc", pa.timestamp("us", tz="UTC")),
        ("ingested_at_utc", pa.timestamp("us", tz="UTC")),
        ("temp_c", pa.float64()),
        ("whole_temp_c", pa.int64()),
        ("remark_tenths_c", pa.float64()),
        ("has_remark_tenths", pa.bool_()),
        ("wind_dir_deg", pa.int64()),
        ("wind_speed_kt", pa.int64()),
        ("cloud_cover_oktas", pa.int64()),
        ("is_routine", pa.bool_()),
    ]
)

ENSEMBLE_SCHEMA = pa.schema(
    [
        ("event_id", pa.string()),
        ("station_icao", pa.string()),
        ("fetched_at_utc", pa.timestamp("us", tz="UTC")),
        ("ingested_at_utc", pa.timestamp("us", tz="UTC")),
        ("models_json", pa.string()),
        ("member_count", pa.int64()),
        ("hourly_timestamps_json", pa.string()),
        ("member_temps_json", pa.string()),
        ("metadata_json", pa.string()),
    ]
)

KIND_SCHEMAS: dict[ArchiveKind, pa.Schema] = {
    "orderbook": ORDERBOOK_SCHEMA,
    "metar": METAR_SCHEMA,
    "ensemble": ENSEMBLE_SCHEMA,
}


class ArchiveKindStats(BaseModel):
    """Storage and coverage statistics for a single archived stream kind."""

    file_count: int = 0
    row_count: int = 0
    bytes: int = 0
    partitions: list[str] = Field(default_factory=list)
    earliest_ingested_at_utc: datetime | None = None
    latest_ingested_at_utc: datetime | None = None


class ArchiveHealth(BaseModel):
    """Overall health and footprint metrics for the Parquet archive store."""

    base_dir: str
    total_files: int = 0
    total_bytes: int = 0
    kinds: dict[str, ArchiveKindStats] = Field(default_factory=dict)


class PartitionCompactionResult(BaseModel):
    """Per-partition outcome of lossless Parquet compaction."""

    kind: ArchiveKind
    partition_date: str
    status: Literal[
        "compacted",
        "dry_run",
        "skipped_active",
        "skipped_recent",
        "skipped_already_compact",
        "skipped_empty",
    ]
    files_before: int = 0
    files_after: int = 0
    rows_before: int = 0
    rows_after: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    output_file: str | None = None
    verified: bool = False


class ArchiveCompactionReport(BaseModel):
    """Aggregate report of lossless Parquet compaction with exact row & digest verification."""

    base_dir: str
    before_date_utc: str
    dry_run: bool = True
    backup_dir: str | None = None
    partitions: list[PartitionCompactionResult] = Field(default_factory=list)
    total_files_before: int = 0
    total_files_after: int = 0
    total_rows_before: int = 0
    total_rows_after: int = 0
    total_bytes_before: int = 0
    total_bytes_after: int = 0
    bytes_saved: int = 0


@dataclass(frozen=True)
class OrderBookMetadataScan:
    """Lightweight scan of archived OrderBookSnapshot timestamps and SHA-256 digest."""

    row_count: int
    min_ingested_at_utc: datetime | None
    max_ingested_at_utc: datetime | None
    unique_timestamps: set[datetime]
    book_stamps_sha256: str
    file_ranges: list[tuple[Path, datetime, datetime]]
    has_cross_partition_overlap: bool = False


_LEVEL_CACHE_LIMIT = 30_000
_ENRICHMENT_META_MARKERS = ("shadow_models", "weathernext3_gee", "direct_nwp", "mosmix_s_")
HIST_BIAS_STRIPPED_TOP_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "cloud_cover",
        "cloud_cover_timestamps_utc",
        "relative_humidity_2m",
        "wind_direction_10m",
        "wind_speed_10m",
    }
)


def compact_historical_bias_snapshot(snap: EnsembleSnapshot) -> EnsembleSnapshot:
    """Compact an EnsembleSnapshot strictly for in-memory historical bias/AR(1) caching.

    - Converts each member trajectory row to ``array('d')`` via ``model_copy`` (preserving full
      Pydantic validation on creation; never uses ``model_construct``).
    - Strips top-level live-only weather arrays, ``shadow_models.cloud_cover``, and shadow-only
      ``direct_nwp`` keys outside ``HIST_BIAS_DIRECT_NWP_KEYS``.
    - Leaves ``weathernext3_gee``, ``model_hourly_means_c``, ``mos_anchors_by_date``,
      ``shadow_models`` model trajectories, and all ``HIST_BIAS_DIRECT_NWP_KEYS`` intact.
    - Never mutates *snap* or its metadata dict in-place.
    """
    raw_meta = snap.metadata
    if isinstance(raw_meta, dict):
        new_meta: dict[str, Any] = {
            k: v for k, v in raw_meta.items() if k not in HIST_BIAS_STRIPPED_TOP_METADATA_KEYS
        }
        dnwp = new_meta.get("direct_nwp")
        if isinstance(dnwp, dict):
            kept_dnwp = {dk: dv for dk, dv in dnwp.items() if dk in HIST_BIAS_DIRECT_NWP_KEYS}
            if kept_dnwp:
                new_meta["direct_nwp"] = kept_dnwp
            else:
                new_meta.pop("direct_nwp", None)
        shadow = new_meta.get("shadow_models")
        if isinstance(shadow, dict) and "cloud_cover" in shadow:
            new_meta["shadow_models"] = {
                sk: sv for sk, sv in shadow.items() if sk != "cloud_cover"
            }
    else:
        new_meta = {}

    compact_members: list[Any] = [
        row if isinstance(row, array) and row.typecode == "d" else array("d", row)
        for row in snap.member_temps_c
    ]
    return snap.model_copy(
        update={
            "member_temps_c": compact_members,
            "metadata": new_meta,
        }
    )


def _extract_enrichment_dedupe_tag(raw_meta: Any) -> str:
    """Build deterministic dedupe tag across shadow_models, WN3 GEE, direct_nwp cycles, and MOSMIX_S."""
    if not isinstance(raw_meta, str) or not any(m in raw_meta for m in _ENRICHMENT_META_MARKERS):
        return ""
    try:
        parsed_m = json.loads(raw_meta)
    except Exception:
        return "1"
    if not isinstance(parsed_m, dict):
        return ""

    parts: list[str] = []
    sh = parsed_m.get("shadow_models")
    if isinstance(sh, dict):
        parts.append(str(sh.get("fetched_at_utc") or "1"))

    wn3 = parsed_m.get("weathernext3_gee")
    if isinstance(wn3, dict) and wn3:
        wn3_daily = wn3.get("daily_extremes_c")
        daily_tag = ""
        if isinstance(wn3_daily, dict) and wn3_daily:
            daily_tag = ",".join(
                f"{dk}={dv.get('ingestion_time_utc', '')}"
                for dk, dv in sorted(wn3_daily.items())
                if isinstance(dv, dict)
            )
        parts.append(
            f"wn3={wn3.get('collection_id', '')}:{wn3.get('init_time_utc', '')}:{wn3.get('ingestion_time_utc', '')}:{daily_tag}"
        )

    mos_s_tokens: list[str] = []
    by_date = parsed_m.get("mos_anchors_by_date")
    if isinstance(by_date, dict):
        for d_str in sorted(by_date.keys()):
            amap = by_date.get(d_str)
            if isinstance(amap, dict):
                for ak in sorted(amap.keys()):
                    if str(ak).startswith("mosmix_s_"):
                        mos_s_tokens.append(f"{d_str}:{ak}={amap[ak]}")
    if not mos_s_tokens:
        for ak in sorted(parsed_m.keys()):
            if str(ak).startswith("mosmix_s_"):
                mos_s_tokens.append(f"{ak}={parsed_m[ak]}")
    if mos_s_tokens:
        parts.append("mos_s=" + ",".join(mos_s_tokens))

    dnwp = parsed_m.get("direct_nwp")
    if isinstance(dnwp, dict) and dnwp:
        dnwp_tokens: list[str] = []
        for dk in sorted(dnwp.keys()):
            dv = dnwp.get(dk)
            if not isinstance(dv, dict):
                continue
            if dk == "intraday_lead_0p1c":
                dnwp_tokens.append(f"lead={dv.get('temp_c')}:{dv.get('observed_at_utc')}")
                continue
            stamp = (
                dv.get("cycle_init_utc")
                or dv.get("updated_at_utc")
                or dv.get("update_time_utc")
                or dv.get("generated_at_utc")
            )
            if stamp:
                dnwp_tokens.append(f"{dk}={stamp}")
            else:
                hc = dv.get("hourly_c")
                mx = dv.get("max_c_by_date")
                mn = dv.get("min_c_by_date")
                head = hc[:4] if isinstance(hc, list) else None
                dnwp_tokens.append(f"{dk}={head}:{mx}:{mn}")
        if dnwp_tokens:
            parts.append("dnwp=" + ",".join(dnwp_tokens))

    return "|".join(parts)


def _parse_levels_cached(raw_json: str, cache: dict[str, list[OrderLevel]]) -> list[OrderLevel]:
    cached = cache.get(raw_json)
    if cached is not None:
        return cached
    parsed = json.loads(raw_json)
    levels = [
        OrderLevel.model_construct(price=float(item["price"]), size=float(item["size"]))
        for item in parsed
    ]
    if len(cache) >= _LEVEL_CACHE_LIMIT:
        cache.clear()
    cache[raw_json] = levels
    return levels


def _update_stamps_hasher(
    hasher: Any,
    stamps: Sequence[tuple[str, str, str, float | None, float | None]],
    has_written: bool,
) -> bool:
    if not stamps:
        return has_written
    chunk_size = 50_000
    for start in range(0, len(stamps), chunk_size):
        batch = stamps[start : start + chunk_size]
        encoded = json.dumps(batch, separators=(",", ":"))[1:-1]
        if has_written:
            hasher.update(b",")
        hasher.update(encoded.encode("utf-8"))
        has_written = True
    return has_written


def compute_book_stamps_sha256(books: Sequence[OrderBookSnapshot]) -> str:
    """Compute the exact SHA-256 of sorted book metadata tuples without large JSON buffers."""
    hasher = hashlib.sha256(b"[")
    batch: list[tuple[str, str, str, float | None, float | None]] = []
    has_written = False
    for b in books:
        batch.append(
            (
                b.event_id,
                b.bucket_id,
                _ensure_utc(b.ingested_at_utc).isoformat(),
                b.best_bid,
                b.best_ask,
            )
        )
        if len(batch) >= 50_000:
            has_written = _update_stamps_hasher(hasher, batch, has_written)
            batch.clear()
    if batch:
        _update_stamps_hasher(hasher, batch, has_written)
    hasher.update(b"]")
    return hasher.hexdigest()


def _table_content_digest(table: pa.Table) -> str:
    """Compute a deterministic SHA-256 digest over schema + every cell of a sorted Arrow table."""
    h = hashlib.sha256()
    h.update(f"rows={table.num_rows};cols={','.join(table.column_names)};".encode("utf-8"))
    for name in table.column_names:
        col = table.column(name)
        h.update(f"|col:{name}:".encode("utf-8"))
        for val in col.to_pylist():
            if isinstance(val, datetime):
                s = _ensure_utc(val).isoformat()
            else:
                s = repr(val)
            h.update(s.encode("utf-8"))
            h.update(b"\x1f")
    return h.hexdigest()


def _move_or_unlink_with_retry(src: Path, dest: Path | None, retries: int = 4) -> None:
    """Move *src* to *dest* (or unlink if *dest* is None), retrying briefly on Windows file locks."""
    for attempt in range(retries):
        try:
            if dest is not None:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dest))
            else:
                src.unlink()
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.15 * (attempt + 1))


def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _orderbook_to_row(snap: OrderBookSnapshot) -> dict[str, Any]:
    return {
        "event_id": snap.event_id,
        "bucket_id": snap.bucket_id,
        "token_id": snap.token_id,
        "bids_json": json.dumps([lvl.model_dump(mode="json") for lvl in snap.bids]),
        "asks_json": json.dumps([lvl.model_dump(mode="json") for lvl in snap.asks]),
        "best_bid": snap.best_bid,
        "best_ask": snap.best_ask,
        "midpoint": snap.midpoint,
        "spread": snap.spread,
        "tick_size": snap.tick_size,
        "ingested_at_utc": _ensure_utc(snap.ingested_at_utc),
        "is_stale": snap.is_stale,
    }


def _row_to_orderbook(row: dict[str, Any]) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        event_id=row["event_id"],
        bucket_id=row["bucket_id"],
        token_id=row["token_id"],
        bids=[OrderLevel.model_validate(item) for item in json.loads(row["bids_json"])],
        asks=[OrderLevel.model_validate(item) for item in json.loads(row["asks_json"])],
        best_bid=row["best_bid"],
        best_ask=row["best_ask"],
        midpoint=row["midpoint"],
        spread=row["spread"],
        tick_size=row.get("tick_size"),
        ingested_at_utc=_ensure_utc(row["ingested_at_utc"]),
        is_stale=bool(row["is_stale"]),
    )


def _metar_to_row(obs: MetarObservation) -> dict[str, Any]:
    return {
        "station_icao": obs.station_icao,
        "raw_report": obs.raw_report,
        "observed_at_utc": _ensure_utc(obs.observed_at_utc),
        "ingested_at_utc": _ensure_utc(obs.ingested_at_utc),
        "temp_c": obs.temp_c,
        "whole_temp_c": obs.whole_temp_c,
        "remark_tenths_c": obs.remark_tenths_c,
        "has_remark_tenths": obs.has_remark_tenths,
        "wind_dir_deg": obs.wind_dir_deg,
        "wind_speed_kt": obs.wind_speed_kt,
        "cloud_cover_oktas": obs.cloud_cover_oktas,
        "is_routine": obs.is_routine,
    }


def _row_to_metar(row: dict[str, Any]) -> MetarObservation:
    return MetarObservation(
        station_icao=row["station_icao"],
        raw_report=row["raw_report"],
        observed_at_utc=_ensure_utc(row["observed_at_utc"]),
        ingested_at_utc=_ensure_utc(row["ingested_at_utc"]),
        temp_c=float(row["temp_c"]),
        whole_temp_c=int(row["whole_temp_c"]),
        remark_tenths_c=row["remark_tenths_c"],
        has_remark_tenths=bool(row["has_remark_tenths"]),
        wind_dir_deg=row["wind_dir_deg"],
        wind_speed_kt=row["wind_speed_kt"],
        cloud_cover_oktas=row["cloud_cover_oktas"],
        is_routine=bool(row["is_routine"]),
    )


def _ensemble_to_row(snap: EnsembleSnapshot) -> dict[str, Any]:
    return {
        "event_id": snap.event_id,
        "station_icao": snap.station_icao,
        "fetched_at_utc": _ensure_utc(snap.fetched_at_utc),
        "ingested_at_utc": _ensure_utc(snap.ingested_at_utc),
        "models_json": json.dumps(snap.models),
        "member_count": snap.member_count,
        "hourly_timestamps_json": json.dumps(
            [_ensure_utc(ts).isoformat() for ts in snap.hourly_timestamps_utc]
        ),
        "member_temps_json": json.dumps(snap.member_temps_c),
        "metadata_json": json.dumps(snap.metadata),
    }


def _row_to_ensemble(row: dict[str, Any]) -> EnsembleSnapshot:
    return EnsembleSnapshot(
        event_id=row["event_id"],
        station_icao=row["station_icao"],
        fetched_at_utc=_ensure_utc(row["fetched_at_utc"]),
        ingested_at_utc=_ensure_utc(row["ingested_at_utc"]),
        models=json.loads(row["models_json"]),
        member_count=int(row["member_count"]),
        hourly_timestamps_utc=[
            _ensure_utc(datetime.fromisoformat(ts))
            for ts in json.loads(row["hourly_timestamps_json"])
        ],
        member_temps_c=json.loads(row["member_temps_json"]),
        metadata=json.loads(row["metadata_json"]),
    )


class ParquetArchiveStore:
    """Date/kind-partitioned Parquet archive with strict ingested_at_utc < decision_time guards."""

    def __init__(self, base_dir: Path | str = "data/archive") -> None:
        self.base_dir = Path(base_dir)

    def write_orderbook_snapshots(self, snapshots: Iterable[OrderBookSnapshot]) -> list[Path]:
        return self._write_partitioned("orderbook", snapshots, _orderbook_to_row)

    def write_metar_observations(self, observations: Iterable[MetarObservation]) -> list[Path]:
        return self._write_partitioned("metar", observations, _metar_to_row)

    def write_ensemble_snapshots(self, snapshots: Iterable[EnsembleSnapshot]) -> list[Path]:
        return self._write_partitioned("ensemble", snapshots, _ensemble_to_row)

    async def awrite_orderbook_snapshots(
        self, snapshots: Iterable[OrderBookSnapshot]
    ) -> list[Path]:
        return await asyncio.to_thread(self.write_orderbook_snapshots, list(snapshots))

    async def awrite_metar_observations(
        self, observations: Iterable[MetarObservation]
    ) -> list[Path]:
        return await asyncio.to_thread(self.write_metar_observations, list(observations))

    async def awrite_ensemble_snapshots(
        self, snapshots: Iterable[EnsembleSnapshot]
    ) -> list[Path]:
        return await asyncio.to_thread(self.write_ensemble_snapshots, list(snapshots))

    def _iter_orderbook_files(
        self,
        *,
        decision_utc: datetime | None,
        start_norm: datetime | None,
        end_norm: datetime | None,
    ) -> list[Path]:
        kind_dir = self.base_dir / "orderbook"
        if not kind_dir.exists():
            return []
        max_date = decision_utc.date().isoformat() if decision_utc is not None else None
        if end_norm is not None:
            end_date = end_norm.date().isoformat()
            max_date = end_date if max_date is None or end_date < max_date else max_date
        min_date = start_norm.date().isoformat() if start_norm is not None else None

        paths: list[Path] = []
        for part_dir in sorted(kind_dir.glob("dt=*")):
            dt_str = part_dir.name.removeprefix("dt=")
            if min_date is not None and dt_str < min_date:
                continue
            if max_date is not None and dt_str > max_date:
                continue
            paths.extend(sorted(part_dir.glob("*.parquet")))
        return paths

    def _build_orderbooks_from_table(
        self,
        table: pa.Table,
        bids_cache: dict[str, list[OrderLevel]],
        asks_cache: dict[str, list[OrderLevel]],
    ) -> list[OrderBookSnapshot]:
        if table.num_rows == 0:
            return []
        col_names = set(table.column_names)
        ev_c = table.column("event_id").to_pylist()
        bk_c = table.column("bucket_id").to_pylist()
        tk_c = table.column("token_id").to_pylist()
        bd_c = table.column("bids_json").to_pylist()
        ak_c = table.column("asks_json").to_pylist()
        bb_c = table.column("best_bid").to_pylist()
        ba_c = table.column("best_ask").to_pylist()
        mp_c = table.column("midpoint").to_pylist()
        sp_c = table.column("spread").to_pylist()
        ts_c = table.column("tick_size").to_pylist() if "tick_size" in col_names else None
        in_c = table.column("ingested_at_utc").to_pylist()
        st_c = table.column("is_stale").to_pylist()

        out: list[OrderBookSnapshot] = []
        for idx in range(table.num_rows):
            out.append(
                OrderBookSnapshot.model_construct(
                    event_id=ev_c[idx],
                    bucket_id=bk_c[idx],
                    token_id=tk_c[idx],
                    bids=_parse_levels_cached(bd_c[idx], bids_cache),
                    asks=_parse_levels_cached(ak_c[idx], asks_cache),
                    best_bid=bb_c[idx],
                    best_ask=ba_c[idx],
                    midpoint=mp_c[idx],
                    spread=sp_c[idx],
                    tick_size=ts_c[idx] if ts_c is not None else None,
                    ingested_at_utc=_ensure_utc(in_c[idx]),
                    is_stale=bool(st_c[idx]),
                )
            )
        return out

    def read_orderbook_snapshots(
        self,
        *,
        decision_time: datetime | None = None,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        event_id: str | None = None,
        token_id: str | None = None,
        event_ids: set[str] | None = None,
    ) -> list[OrderBookSnapshot]:
        decision_utc = _ensure_utc(decision_time) if decision_time is not None else None
        start_norm = _ensure_utc(start_utc) if start_utc is not None else None
        end_norm = _ensure_utc(end_utc) if end_utc is not None else None
        files = self._iter_orderbook_files(
            decision_utc=decision_utc,
            start_norm=start_norm,
            end_norm=end_norm,
        )
        if not files:
            return []

        items: list[OrderBookSnapshot] = []
        bids_cache: dict[str, list[OrderLevel]] = {}
        asks_cache: dict[str, list[OrderLevel]] = {}

        for file_path in files:
            meta = pq.read_table(file_path, columns=["event_id", "token_id", "ingested_at_utc"])
            if meta.num_rows == 0:
                continue
            ev_col = meta.column("event_id").to_pylist()
            tk_col = meta.column("token_id").to_pylist()
            in_col = meta.column("ingested_at_utc").to_pylist()
            matched_indices: list[int] = []
            for idx in range(meta.num_rows):
                ev_val = ev_col[idx]
                if event_id is not None and ev_val != event_id:
                    continue
                if event_ids is not None and ev_val not in event_ids:
                    continue
                if token_id is not None and tk_col[idx] != token_id:
                    continue
                ingested = _ensure_utc(in_col[idx])
                if decision_utc is not None and ingested >= decision_utc:
                    continue
                if start_norm is not None and ingested < start_norm:
                    continue
                if end_norm is not None and ingested > end_norm:
                    continue
                matched_indices.append(idx)
            if not matched_indices:
                continue
            table = pq.read_table(file_path)
            if len(matched_indices) < table.num_rows:
                table = table.take(matched_indices)
            items.extend(self._build_orderbooks_from_table(table, bids_cache, asks_cache))

        items.sort(key=lambda b: _ensure_utc(b.ingested_at_utc))
        return items

    def scan_orderbook_metadata(
        self,
        *,
        decision_time: datetime | None = None,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        event_ids: set[str] | None = None,
    ) -> OrderBookMetadataScan:
        """Scan lightweight orderbook metadata columns to compute replay ticks and deterministic run_id."""
        decision_utc = _ensure_utc(decision_time) if decision_time is not None else None
        start_norm = _ensure_utc(start_utc) if start_utc is not None else None
        end_norm = _ensure_utc(end_utc) if end_utc is not None else None
        kind_dir = self.base_dir / "orderbook"
        if not kind_dir.exists():
            return OrderBookMetadataScan(
                row_count=0,
                min_ingested_at_utc=None,
                max_ingested_at_utc=None,
                unique_timestamps=set(),
                book_stamps_sha256=hashlib.sha256(b"[]").hexdigest(),
                file_ranges=[],
            )

        max_date = decision_utc.date().isoformat() if decision_utc is not None else None
        if end_norm is not None:
            end_date = end_norm.date().isoformat()
            max_date = end_date if max_date is None or end_date < max_date else max_date
        min_date = start_norm.date().isoformat() if start_norm is not None else None

        unique_timestamps: set[datetime] = set()
        file_ranges: list[tuple[Path, datetime, datetime]] = []
        min_ts: datetime | None = None
        max_ts: datetime | None = None
        total_rows = 0

        prev_part_max: datetime | None = None
        has_overlap = False
        partition_records: list[list[tuple[datetime, str, str, str, float | None, float | None]]] = []

        for part_dir in sorted(kind_dir.glob("dt=*")):
            dt_str = part_dir.name.removeprefix("dt=")
            if min_date is not None and dt_str < min_date:
                continue
            if max_date is not None and dt_str > max_date:
                continue
            part_rows: list[tuple[datetime, str, str, str, float | None, float | None]] = []
            part_min: datetime | None = None
            part_max: datetime | None = None

            for file_path in sorted(part_dir.glob("*.parquet")):
                meta = pq.read_table(
                    file_path,
                    columns=["event_id", "bucket_id", "token_id", "ingested_at_utc", "best_bid", "best_ask"],
                )
                if meta.num_rows == 0:
                    continue
                ev_c = meta.column("event_id").to_pylist()
                bk_c = meta.column("bucket_id").to_pylist()
                tk_c = meta.column("token_id").to_pylist()
                in_c = meta.column("ingested_at_utc").to_pylist()
                bb_c = meta.column("best_bid").to_pylist()
                ba_c = meta.column("best_ask").to_pylist()

                f_min: datetime | None = None
                f_max: datetime | None = None
                for idx in range(meta.num_rows):
                    ev_val = ev_c[idx]
                    if event_ids is not None and ev_val not in event_ids:
                        continue
                    ingested = _ensure_utc(in_c[idx])
                    if decision_utc is not None and ingested >= decision_utc:
                        continue
                    if start_norm is not None and ingested < start_norm:
                        continue
                    if end_norm is not None and ingested > end_norm:
                        continue
                    part_rows.append(
                        (ingested, ev_val, bk_c[idx], tk_c[idx], bb_c[idx], ba_c[idx])
                    )
                    unique_timestamps.add(ingested)
                    if f_min is None or ingested < f_min:
                        f_min = ingested
                    if f_max is None or ingested > f_max:
                        f_max = ingested

                if f_min is not None and f_max is not None:
                    file_ranges.append((file_path, f_min, f_max))
                    if part_min is None or f_min < part_min:
                        part_min = f_min
                    if part_max is None or f_max > part_max:
                        part_max = f_max

            if part_rows and part_min is not None and part_max is not None:
                if prev_part_max is not None and part_min <= prev_part_max:
                    has_overlap = True
                prev_part_max = part_max if prev_part_max is None or part_max > prev_part_max else prev_part_max
                if min_ts is None or part_min < min_ts:
                    min_ts = part_min
                if max_ts is None or part_max > max_ts:
                    max_ts = part_max
                total_rows += len(part_rows)
                part_rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
                partition_records.append(part_rows)

        hasher = hashlib.sha256(b"[")
        has_written = False
        if not has_overlap:
            for part_rows in partition_records:
                stamps = [(ev, bk, ts.isoformat(), bb, ba) for ts, ev, bk, _tk, bb, ba in part_rows]
                has_written = _update_stamps_hasher(hasher, stamps, has_written)
                part_rows.clear()
        else:
            merged: list[tuple[datetime, str, str, str, float | None, float | None]] = []
            for part_rows in partition_records:
                merged.extend(part_rows)
                part_rows.clear()
            merged.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
            stamps = [(ev, bk, ts.isoformat(), bb, ba) for ts, ev, bk, _tk, bb, ba in merged]
            _update_stamps_hasher(hasher, stamps, has_written)
        hasher.update(b"]")

        return OrderBookMetadataScan(
            row_count=total_rows,
            min_ingested_at_utc=min_ts,
            max_ingested_at_utc=max_ts,
            unique_timestamps=unique_timestamps,
            book_stamps_sha256=hasher.hexdigest(),
            file_ranges=file_ranges,
            has_cross_partition_overlap=has_overlap,
        )

    def iter_orderbook_tick_chunks(
        self,
        *,
        ticks: Sequence[datetime],
        file_ranges: Sequence[tuple[Path, datetime, datetime]],
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        event_ids: set[str] | None = None,
        max_ticks_per_chunk: int = 360,
        include_subbar_extremes: bool = False,
    ) -> Iterator[tuple[int, int, list[OrderBookSnapshot]]]:
        """Yield coalesced OrderBookSnapshot chunks aligned to replay tick windows.

        For each tick slice ``ticks[i0:i1]``, materializes the final snapshot per ``(tick_slot, event_id, bucket_id)``
        in chronological sort order; when ``include_subbar_extremes=True`` (used in ``replay_mode='fast'``),
        also retains the real sub-bar ``min(best_ask)`` and ``max(best_bid)`` touch snapshots so resting
        Post-Only maker fills inside 5-minute bars are preserved faithfully without decoding every tick.
        """
        if not ticks:
            return
        start_norm = _ensure_utc(start_utc) if start_utc is not None else None
        end_norm = _ensure_utc(end_utc) if end_utc is not None else None
        step = max(1, int(max_ticks_per_chunk))

        bids_cache: dict[str, list[OrderLevel]] = {}
        asks_cache: dict[str, list[OrderLevel]] = {}
        meta_cols = (
            ["event_id", "bucket_id", "token_id", "ingested_at_utc", "best_bid", "best_ask"]
            if include_subbar_extremes
            else ["event_id", "bucket_id", "token_id", "ingested_at_utc"]
        )

        for i0 in range(0, len(ticks), step):
            if len(bids_cache) > 50_000:
                bids_cache.clear()
            if len(asks_cache) > 50_000:
                asks_cache.clear()
            i1 = min(len(ticks), i0 + step)
            chunk_ticks = [_ensure_utc(t) for t in ticks[i0:i1]]
            win_start = _ensure_utc(ticks[i0 - 1]) if i0 > 0 else None
            win_end = chunk_ticks[-1]

            overlapping_files = [
                fp
                for fp, f_min, f_max in file_ranges
                if f_max >= (win_start if win_start is not None else f_max) and f_min < win_end
            ]
            if not overlapping_files:
                yield i0, i1, []
                continue

            raw_rows: list[tuple[datetime, str, str, str, float | None, float | None, Path, int]] = []
            for file_path in overlapping_files:
                meta = pq.read_table(file_path, columns=meta_cols)
                if meta.num_rows == 0:
                    continue
                ev_c = meta.column("event_id").to_pylist()
                bk_c = meta.column("bucket_id").to_pylist()
                tk_c = meta.column("token_id").to_pylist()
                in_c = meta.column("ingested_at_utc").to_pylist()
                bb_c = meta.column("best_bid").to_pylist() if include_subbar_extremes else None
                ba_c = meta.column("best_ask").to_pylist() if include_subbar_extremes else None
                for idx in range(meta.num_rows):
                    ev_val = ev_c[idx]
                    if event_ids is not None and ev_val not in event_ids:
                        continue
                    ingested = _ensure_utc(in_c[idx])
                    if win_start is not None and ingested < win_start:
                        continue
                    if ingested >= win_end:
                        continue
                    if start_norm is not None and ingested < start_norm:
                        continue
                    if end_norm is not None and ingested > end_norm:
                        continue
                    raw_rows.append(
                        (
                            ingested,
                            ev_val,
                            bk_c[idx],
                            tk_c[idx],
                            bb_c[idx] if bb_c is not None else None,
                            ba_c[idx] if ba_c is not None else None,
                            file_path,
                            idx,
                        )
                    )

            if not raw_rows:
                yield i0, i1, []
                continue

            raw_rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))

            latest_slot_idx: dict[tuple[int, str, str], int] = {}
            min_ask_slot: dict[tuple[int, str, str], tuple[float, int]] = {}
            max_bid_slot: dict[tuple[int, str, str], tuple[float, int]] = {}
            for pos, (ingested, ev_val, bk_val, _tk, bb_val, ba_val, _fp, _ridx) in enumerate(raw_rows):
                slot = bisect_right(chunk_ticks, ingested)
                s_key = (slot, ev_val, bk_val)
                latest_slot_idx[s_key] = pos
                if include_subbar_extremes:
                    if ba_val is not None:
                        f_ba = float(ba_val)
                        prev_a = min_ask_slot.get(s_key)
                        if prev_a is None or f_ba < prev_a[0]:
                            min_ask_slot[s_key] = (f_ba, pos)
                    if bb_val is not None:
                        f_bb = float(bb_val)
                        prev_b = max_bid_slot.get(s_key)
                        if prev_b is None or f_bb > prev_b[0]:
                            max_bid_slot[s_key] = (f_bb, pos)

            keep_set: set[int] = set(latest_slot_idx.values())
            if include_subbar_extremes:
                for s_key, (f_ba, min_pos) in min_ask_slot.items():
                    lat_pos = latest_slot_idx[s_key]
                    lat_ba = raw_rows[lat_pos][5]
                    if lat_ba is None or f_ba < float(lat_ba) - 1e-6:
                        keep_set.add(min_pos)
                for s_key, (f_bb, max_pos) in max_bid_slot.items():
                    lat_pos = latest_slot_idx[s_key]
                    lat_bb = raw_rows[lat_pos][4]
                    if lat_bb is None or f_bb > float(lat_bb) + 1e-6:
                        keep_set.add(max_pos)
            surviving_positions = sorted(keep_set)
            wanted_by_file: dict[Path, list[tuple[int, int]]] = defaultdict(list)
            for out_pos, raw_pos in enumerate(surviving_positions):
                _ts, _ev, _bk, _tk, _bb, _ba, fp, ridx = raw_rows[raw_pos]
                wanted_by_file[fp].append((ridx, out_pos))

            chunk_books: list[OrderBookSnapshot | None] = [None] * len(surviving_positions)
            for fp, pairs in wanted_by_file.items():
                tbl = pq.read_table(fp)
                take_indices = [ridx for ridx, _ in pairs]
                sub = tbl.take(take_indices)
                built = self._build_orderbooks_from_table(sub, bids_cache, asks_cache)
                for (_, out_pos), book in zip(pairs, built):
                    chunk_books[out_pos] = book
                del tbl, sub, built

            yield i0, i1, [b for b in chunk_books if b is not None]

    def read_metar_observations(
        self,
        *,
        decision_time: datetime | None = None,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        station_icao: str | None = None,
    ) -> list[MetarObservation]:
        rows = self._read_rows(
            "metar",
            decision_time=decision_time,
            start_utc=start_utc,
            end_utc=end_utc,
        )
        items = [_row_to_metar(r) for r in rows]
        if station_icao is not None:
            target = station_icao.upper()
            items = [i for i in items if i.station_icao == target]
        return items

    def read_ensemble_snapshots(
        self,
        *,
        decision_time: datetime | None = None,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        event_id: str | None = None,
        station_icao: str | None = None,
        dedupe_by_station_fetch: bool = False,
        compact_for_hist_bias: bool = False,
    ) -> list[EnsembleSnapshot]:
        kind_dir = self.base_dir / "ensemble"
        if not kind_dir.exists():
            return []

        decision_utc = _ensure_utc(decision_time) if decision_time is not None else None
        start_norm = _ensure_utc(start_utc) if start_utc is not None else None
        end_norm = _ensure_utc(end_utc) if end_utc is not None else None
        target_icao = station_icao.upper() if station_icao is not None else None

        max_date = decision_utc.date().isoformat() if decision_utc is not None else None
        if end_norm is not None:
            end_date = end_norm.date().isoformat()
            max_date = end_date if max_date is None or end_date < max_date else max_date
        min_date = start_norm.date().isoformat() if start_norm is not None else None

        selected_by_file: dict[Path, list[int]] = {}
        seen_keys: set[tuple[str, str, str]] = set()

        for part_dir in sorted(kind_dir.glob("dt=*")):
            dt_str = part_dir.name.removeprefix("dt=")
            if min_date is not None and dt_str < min_date:
                continue
            if max_date is not None and dt_str > max_date:
                continue
            for file_path in sorted(part_dir.glob("*.parquet")):
                cols = ["event_id", "station_icao", "fetched_at_utc", "ingested_at_utc"]
                if dedupe_by_station_fetch:
                    cols.append("metadata_json")
                meta = pq.read_table(file_path, columns=cols)
                if meta.num_rows == 0:
                    continue
                ev_col = meta.column("event_id").to_pylist()
                st_col = meta.column("station_icao").to_pylist()
                ft_col = meta.column("fetched_at_utc").to_pylist()
                in_col = meta.column("ingested_at_utc").to_pylist()
                meta_col = meta.column("metadata_json").to_pylist() if dedupe_by_station_fetch else None
                matched_indices: list[int] = []
                for idx in range(meta.num_rows):
                    ingested = _ensure_utc(in_col[idx])
                    if decision_utc is not None and ingested >= decision_utc:
                        continue
                    if start_norm is not None and ingested < start_norm:
                        continue
                    if end_norm is not None and ingested > end_norm:
                        continue
                    if event_id is not None and ev_col[idx] != event_id:
                        continue
                    icao_val = str(st_col[idx]).upper()
                    if target_icao is not None and icao_val != target_icao:
                        continue
                    if dedupe_by_station_fetch:
                        shadow_tag = _extract_enrichment_dedupe_tag(
                            meta_col[idx] if meta_col is not None else None
                        )
                        dkey = (icao_val, _ensure_utc(ft_col[idx]).isoformat(), shadow_tag)
                        if dkey in seen_keys:
                            continue
                        seen_keys.add(dkey)
                    matched_indices.append(idx)
                if matched_indices:
                    selected_by_file[file_path] = matched_indices

        items: list[EnsembleSnapshot] = []
        try:
            for file_path, indices in selected_by_file.items():
                table = pq.read_table(file_path)
                if len(indices) < table.num_rows:
                    table = table.take(indices)
                rows = table.to_pylist()
                del table
                for row in rows:
                    snap = _row_to_ensemble(row)
                    items.append(
                        compact_historical_bias_snapshot(snap) if compact_for_hist_bias else snap
                    )
                del rows
        finally:
            if compact_for_hist_bias:
                self.release_unused_memory()

        items.sort(key=lambda s: _ensure_utc(s.ingested_at_utc))
        return items

    def read_latest_ensemble_snapshots(
        self,
        *,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        dedupe_by: Literal["station", "station_day"] = "station",
        keep: Literal["latest", "earliest"] = "latest",
        tz_by_icao: Mapping[str, str] | None = None,
        stations_filter: set[str] | frozenset[str] | None = None,
        compact_for_hist_bias: bool = False,
    ) -> list[EnsembleSnapshot]:
        """Fast metadata-first ensemble reader that skips giant JSON payloads for non-selected files.

        When ``tz_by_icao`` is supplied with ``dedupe_by="station_day"`` and ``keep="latest"``,
        deduplication buckets by each station's exact local IANA date of ``max(fetched, ingested)``
        so every timezone (UTC-8..UTC+13) retains its freshest premarket snapshot strictly before
        ``local_midnight`` without UTC-bucket aliasing or extra memory overhead.
        """
        kind_dir = self.base_dir / "ensemble"
        if not kind_dir.exists():
            return []

        start_norm = _ensure_utc(start_utc) if start_utc is not None else None
        end_norm = _ensure_utc(end_utc) if end_utc is not None else None
        min_date = start_norm.date().isoformat() if start_norm is not None else None
        max_date = end_norm.date().isoformat() if end_norm is not None else None
        allowed_icaos = {s.strip().upper() for s in stations_filter} if stations_filter else None
        tz_cache: dict[str, ZoneInfo | timezone] = {}
        for cat_icao, cat_st in STATION_CATALOG.items():
            try:
                tz_cache[cat_icao.strip().upper()] = ZoneInfo(cat_st.timezone)
            except Exception:
                tz_cache[cat_icao.strip().upper()] = timezone.utc
        if tz_by_icao:
            for k, tz_name in tz_by_icao.items():
                try:
                    tz_cache[k.strip().upper()] = ZoneInfo(tz_name)
                except Exception:
                    tz_cache[k.strip().upper()] = timezone.utc

        # key -> (rank_ts, file_path, row_idx)
        winners: dict[tuple[str, ...], tuple[tuple[datetime, datetime], Path, int]] = {}

        for part_dir in sorted(kind_dir.glob("dt=*")):
            dt_str = part_dir.name.removeprefix("dt=")
            if min_date is not None and dt_str < min_date:
                continue
            if max_date is not None and dt_str > max_date:
                continue
            for file_path in sorted(part_dir.glob("*.parquet")):
                meta = pq.read_table(
                    file_path,
                    columns=["station_icao", "fetched_at_utc", "ingested_at_utc"],
                )
                if meta.num_rows == 0:
                    continue
                st_col = meta.column("station_icao").to_pylist()
                ft_col = meta.column("fetched_at_utc").to_pylist()
                in_col = meta.column("ingested_at_utc").to_pylist()
                for idx in range(meta.num_rows):
                    icao = str(st_col[idx]).upper()
                    if allowed_icaos is not None and icao not in allowed_icaos:
                        continue
                    ingested = _ensure_utc(in_col[idx])
                    if start_norm is not None and ingested < start_norm:
                        continue
                    if end_norm is not None and ingested > end_norm:
                        continue
                    fetched = _ensure_utc(ft_col[idx])
                    if dedupe_by == "station":
                        key: tuple[str, ...] = (icao,)
                    elif keep == "latest" and tz_by_icao is not None:
                        st_tz = tz_cache.get(icao, timezone.utc)
                        eff_ts = fetched if fetched >= ingested else ingested
                        local_ing = ingested.astimezone(st_tz)
                        pre02_tag = (
                            "pre02"
                            if (local_ing.hour, local_ing.minute, local_ing.second, local_ing.microsecond)
                            <= (2, 0, 0, 0)
                            else "post02"
                        )
                        key = (icao, eff_ts.astimezone(st_tz).date().isoformat(), pre02_tag)
                    elif keep == "latest":
                        # 6-hour UTC buckets + local 02:00 boundary tag preserve premarket snapshots (<= 02:00 local)
                        # across all IANA timezones (UTC-8..UTC+13) even when post-02:00 shadow enrichments arrive
                        st_tz = tz_cache.get(icao, timezone.utc)
                        local_ing = ingested.astimezone(st_tz)
                        pre02_tag = (
                            "pre02"
                            if (local_ing.hour, local_ing.minute, local_ing.second, local_ing.microsecond)
                            <= (2, 0, 0, 0)
                            else "post02"
                        )
                        key = (icao, ingested.date().isoformat(), str(ingested.hour // 6), pre02_tag)
                    else:
                        key = (icao, ingested.date().isoformat())
                    rank_ts = (fetched, ingested) if keep == "latest" else (ingested, fetched)
                    prev = winners.get(key)
                    if prev is None:
                        winners[key] = (rank_ts, file_path, idx)
                    elif keep == "latest" and rank_ts > prev[0]:
                        winners[key] = (rank_ts, file_path, idx)
                    elif keep == "earliest" and rank_ts < prev[0]:
                        winners[key] = (rank_ts, file_path, idx)

        by_file: dict[Path, list[int]] = defaultdict(list)
        for _, file_path, idx in winners.values():
            by_file[file_path].append(idx)

        items: list[EnsembleSnapshot] = []
        try:
            for file_path, indices in by_file.items():
                table = pq.read_table(file_path)
                if len(indices) < table.num_rows:
                    table = table.take(indices)
                rows = table.to_pylist()
                del table
                for row in rows:
                    snap = _row_to_ensemble(row)
                    items.append(
                        compact_historical_bias_snapshot(snap) if compact_for_hist_bias else snap
                    )
                del rows
        finally:
            self.release_unused_memory()

        items.sort(key=lambda s: _ensure_utc(s.ingested_at_utc))
        return items

    def read_historical_bias_ensemble_snapshots(
        self,
        *,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        use_freshest_premarket: bool = True,
        tz_by_icao: Mapping[str, str] | None = None,
        stations_filter: set[str] | frozenset[str] | None = None,
        existing_by_key: Mapping[tuple[str, datetime, datetime], EnsembleSnapshot] | None = None,
    ) -> list[EnsembleSnapshot]:
        """Streaming, low-RAM historical ensemble loader strictly for ``_hist_ensembles_cache``.

        1. Pass 1: metadata-only 6-hour dedupe (identical keys/ranking to
           ``read_latest_ensemble_snapshots(dedupe_by='station_day')``).
        2. Pass 2: streaming ``iter_batches`` over ``hourly_timestamps_json`` + Arrow C++ check
           that ``member_temps_json`` is non-empty (no giant JSON strings converted to Python),
           selecting one snapshot per ``(station, local_date)`` via the shared engine rule
           (unknown stations outside ``STATION_CATALOG`` are kept unfiltered).
        3. Pass 3: reuse already-loaded snapshots from ``existing_by_key`` by
           ``(station_icao, fetched_at_utc, ingested_at_utc)``; decode only new winners via
           streaming ``iter_batches``, validate with Pydantic, and compact with ``array('d')``
           + historical-only metadata stripping.
        """
        kind_dir = self.base_dir / "ensemble"
        if not kind_dir.exists():
            return []

        start_norm = _ensure_utc(start_utc) if start_utc is not None else None
        end_norm = _ensure_utc(end_utc) if end_utc is not None else None
        min_date = start_norm.date().isoformat() if start_norm is not None else None
        max_date = end_norm.date().isoformat() if end_norm is not None else None
        allowed_icaos = {s.strip().upper() for s in stations_filter} if stations_filter else None
        keep: Literal["latest", "earliest"] = "latest" if use_freshest_premarket else "earliest"

        tz_cache: dict[str, ZoneInfo | timezone] = {}
        for cat_icao, cat_st in STATION_CATALOG.items():
            try:
                tz_cache[cat_icao.strip().upper()] = ZoneInfo(cat_st.timezone)
            except Exception:
                tz_cache[cat_icao.strip().upper()] = timezone.utc
        if tz_by_icao:
            for k, tz_name in tz_by_icao.items():
                try:
                    tz_cache[k.strip().upper()] = ZoneInfo(tz_name)
                except Exception:
                    tz_cache[k.strip().upper()] = timezone.utc
        known_stations = set(tz_cache.keys())

        # Pass 1: lightweight metadata scan + 6-hour dedupe (exact parity with read_latest_ensemble_snapshots)
        winners: dict[tuple[str, ...], tuple[tuple[datetime, datetime], Path, int, str, datetime, datetime]] = {}
        try:
            for part_dir in sorted(kind_dir.glob("dt=*")):
                dt_str = part_dir.name.removeprefix("dt=")
                if min_date is not None and dt_str < min_date:
                    continue
                if max_date is not None and dt_str > max_date:
                    continue
                for file_path in sorted(part_dir.glob("*.parquet")):
                    meta = pq.read_table(
                        file_path,
                        columns=["station_icao", "fetched_at_utc", "ingested_at_utc"],
                        use_threads=False,
                    )
                    if meta.num_rows == 0:
                        continue
                    st_col = meta.column("station_icao").to_pylist()
                    ft_col = meta.column("fetched_at_utc").to_pylist()
                    in_col = meta.column("ingested_at_utc").to_pylist()
                    del meta
                    for idx in range(len(st_col)):
                        icao = str(st_col[idx]).strip().upper()
                        if allowed_icaos is not None and icao not in allowed_icaos:
                            continue
                        ingested = _ensure_utc(in_col[idx])
                        if start_norm is not None and ingested < start_norm:
                            continue
                        if end_norm is not None and ingested > end_norm:
                            continue
                        fetched = _ensure_utc(ft_col[idx])
                        if keep == "latest" and tz_by_icao is not None:
                            st_tz = tz_cache.get(icao, timezone.utc)
                            eff_ts = fetched if fetched >= ingested else ingested
                            local_ing = ingested.astimezone(st_tz)
                            pre02_tag = (
                                "pre02"
                                if (local_ing.hour, local_ing.minute, local_ing.second, local_ing.microsecond)
                                <= (2, 0, 0, 0)
                                else "post02"
                            )
                            key: tuple[str, ...] = (icao, eff_ts.astimezone(st_tz).date().isoformat(), pre02_tag)
                        elif keep == "latest":
                            st_tz = tz_cache.get(icao, timezone.utc)
                            local_ing = ingested.astimezone(st_tz)
                            pre02_tag = (
                                "pre02"
                                if (local_ing.hour, local_ing.minute, local_ing.second, local_ing.microsecond)
                                <= (2, 0, 0, 0)
                                else "post02"
                            )
                            key = (icao, ingested.date().isoformat(), str(ingested.hour // 6), pre02_tag)
                        else:
                            key = (icao, ingested.date().isoformat())
                        rank_ts = (fetched, ingested) if keep == "latest" else (ingested, fetched)
                        prev = winners.get(key)
                        if prev is None:
                            winners[key] = (rank_ts, file_path, idx, icao, fetched, ingested)
                        elif keep == "latest" and rank_ts > prev[0]:
                            winners[key] = (rank_ts, file_path, idx, icao, fetched, ingested)
                        elif keep == "earliest" and rank_ts < prev[0]:
                            winners[key] = (rank_ts, file_path, idx, icao, fetched, ingested)

            self.release_unused_memory()
            if not winners:
                return []

            # Pass 2: streaming non-empty member_temps_json check + hourly_timestamps_json extraction
            by_file_pass2: dict[Path, dict[int, tuple[str, datetime, datetime]]] = defaultdict(dict)
            for _rank_ts, file_path, idx, icao, fetched, ingested in winners.values():
                by_file_pass2[file_path][idx] = (icao, fetched, ingested)

            candidates_by_icao: dict[str, list[tuple[datetime, Sequence[datetime], tuple[Path, int, tuple[str, datetime, datetime]]]]] = defaultdict(list)
            selected_unique: dict[tuple[Path, int], tuple[str, datetime, datetime]] = {}

            for file_path, idx_map in sorted(by_file_pass2.items()):
                disk_idx_map: dict[int, tuple[str, datetime, datetime]] = {}
                reused_rows: dict[int, tuple[str, datetime, datetime, Sequence[datetime]]] = {}
                if existing_by_key:
                    for row_idx, (icao, fetched, ingested) in idx_map.items():
                        rkey = (icao, fetched, ingested)
                        cached_snap = existing_by_key.get(rkey)
                        if cached_snap is not None:
                            if cached_snap.member_temps_c and cached_snap.hourly_timestamps_utc:
                                reused_rows[row_idx] = (icao, fetched, ingested, cached_snap.hourly_timestamps_utc)
                        else:
                            disk_idx_map[row_idx] = (icao, fetched, ingested)
                else:
                    disk_idx_map = idx_map

                disk_rows_ts: dict[int, list[datetime]] = {}
                if disk_idx_map:
                    pf = pq.ParquetFile(file_path)
                    row_base = 0
                    for batch in pf.iter_batches(
                        batch_size=64,
                        columns=["hourly_timestamps_json", "member_temps_json"],
                    ):
                        n_b = batch.num_rows
                        wanted_local = sorted(
                            r - row_base for r in disk_idx_map if row_base <= r < row_base + n_b
                        )
                        if wanted_local:
                            sub = batch.take(wanted_local)
                            mt_col = sub.column("member_temps_json")
                            trimmed = pc.utf8_trim_whitespace(mt_col)
                            non_empty = pc.and_(
                                pc.is_valid(mt_col),
                                pc.and_(
                                    pc.not_equal(trimmed, pa.scalar("[]")),
                                    pc.not_equal(trimmed, pa.scalar("")),
                                ),
                            ).to_pylist()
                            ts_col = sub.column("hourly_timestamps_json").to_pylist()
                            del sub, mt_col, trimmed
                            for loc_i, ok_m, raw_ts in zip(wanted_local, non_empty, ts_col):
                                if not ok_m or not raw_ts:
                                    continue
                                raw_list = json.loads(raw_ts)
                                if not raw_list:
                                    continue
                                disk_rows_ts[row_base + loc_i] = [
                                    _ensure_utc(datetime.fromisoformat(ts_str)) for ts_str in raw_list
                                ]
                        row_base += n_b
                        del batch
                    del pf
                    self.release_unused_memory()

                # Process rows in deterministic ascending row_idx order so tie-breaking matches cold load
                for row_idx in sorted(idx_map.keys()):
                    icao, fetched, ingested = idx_map[row_idx]
                    rkey = (icao, fetched, ingested)
                    if row_idx in reused_rows:
                        ts_seq: Sequence[datetime] = reused_rows[row_idx][3]
                    elif row_idx in disk_rows_ts:
                        ts_seq = disk_rows_ts[row_idx]
                    else:
                        continue
                    if icao not in known_stations:
                        selected_unique[(file_path, row_idx)] = rkey
                    else:
                        candidates_by_icao[icao].append((ingested, ts_seq, (file_path, row_idx, rkey)))

            for icao, cands in candidates_by_icao.items():
                chosen_by_day = select_bias_candidates_by_local_date(
                    cands,
                    station_tz=tz_cache[icao],
                    select_freshest_premarket=use_freshest_premarket,
                    target_dates=None,
                    decision_time_utc=None,
                )
                for fp_sel, ridx_sel, rkey_sel in chosen_by_day.values():
                    selected_unique[(fp_sel, ridx_sel)] = rkey_sel

            # Pass 3: reuse already-loaded objects and stream-decode only newly selected rows
            items: list[EnsembleSnapshot] = []
            to_decode_by_file: dict[Path, set[int]] = defaultdict(set)
            for (fp_sel, ridx_sel), rkey_sel in selected_unique.items():
                cached_snap = existing_by_key.get(rkey_sel) if existing_by_key else None
                if cached_snap is not None:
                    items.append(cached_snap)
                else:
                    to_decode_by_file[fp_sel].add(ridx_sel)

            for file_path, wanted_set in sorted(to_decode_by_file.items()):
                pf = pq.ParquetFile(file_path)
                row_base = 0
                for batch in pf.iter_batches(batch_size=32):
                    n_b = batch.num_rows
                    wanted_local = sorted(
                        r - row_base for r in wanted_set if row_base <= r < row_base + n_b
                    )
                    if wanted_local:
                        sub = batch.take(wanted_local)
                        rows = sub.to_pylist()
                        del sub
                        for row in rows:
                            snap = _row_to_ensemble(row)
                            items.append(compact_historical_bias_snapshot(snap))
                        del rows
                    row_base += n_b
                    del batch
                del pf
                self.release_unused_memory()

            items.sort(key=lambda s: _ensure_utc(s.ingested_at_utc))
            return items
        finally:
            gc.collect()
            self.release_unused_memory()

    async def aread_historical_bias_ensemble_snapshots(self, **kwargs: Any) -> list[EnsembleSnapshot]:
        return await asyncio.to_thread(self.read_historical_bias_ensemble_snapshots, **kwargs)

    def read_latest_orderbook_snapshots(
        self,
        *,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        event_ids: set[str] | None = None,
    ) -> list[OrderBookSnapshot]:
        """Fast metadata-first reader returning only the latest OrderBookSnapshot per (event_id, bucket_id)."""
        kind_dir = self.base_dir / "orderbook"
        if not kind_dir.exists():
            return []

        start_norm = _ensure_utc(start_utc) if start_utc is not None else None
        end_norm = _ensure_utc(end_utc) if end_utc is not None else None
        min_date = start_norm.date().isoformat() if start_norm is not None else None
        max_date = end_norm.date().isoformat() if end_norm is not None else None

        winners: dict[tuple[str, str], tuple[datetime, Path, int]] = {}

        for part_dir in sorted(kind_dir.glob("dt=*")):
            dt_str = part_dir.name.removeprefix("dt=")
            if min_date is not None and dt_str < min_date:
                continue
            if max_date is not None and dt_str > max_date:
                continue
            for file_path in sorted(part_dir.glob("*.parquet")):
                meta = pq.read_table(
                    file_path,
                    columns=["event_id", "bucket_id", "ingested_at_utc"],
                )
                if meta.num_rows == 0:
                    continue
                ev_col = meta.column("event_id").to_pylist()
                bk_col = meta.column("bucket_id").to_pylist()
                in_col = meta.column("ingested_at_utc").to_pylist()
                for idx in range(meta.num_rows):
                    ev_id = str(ev_col[idx])
                    if event_ids is not None and ev_id not in event_ids:
                        continue
                    ingested = _ensure_utc(in_col[idx])
                    if start_norm is not None and ingested < start_norm:
                        continue
                    if end_norm is not None and ingested > end_norm:
                        continue
                    key = (ev_id, str(bk_col[idx]))
                    prev = winners.get(key)
                    if prev is None or ingested >= prev[0]:
                        winners[key] = (ingested, file_path, idx)

        by_file: dict[Path, list[int]] = defaultdict(list)
        for _, file_path, idx in winners.values():
            by_file[file_path].append(idx)

        items: list[OrderBookSnapshot] = []
        try:
            for file_path, indices in by_file.items():
                table = pq.read_table(file_path)
                if len(indices) < table.num_rows:
                    table = table.take(indices)
                rows = table.to_pylist()
                del table
                for row in rows:
                    items.append(_row_to_orderbook(row))
                del rows
        finally:
            self.release_unused_memory()

        items.sort(key=lambda b: _ensure_utc(b.ingested_at_utc))
        return items

    @staticmethod
    def release_unused_memory() -> None:
        """Return freed Arrow C++ decompression buffers back to the OS."""
        pa.default_memory_pool().release_unused()

    async def aread_orderbook_snapshots(self, **kwargs: Any) -> list[OrderBookSnapshot]:
        return await asyncio.to_thread(self.read_orderbook_snapshots, **kwargs)

    async def aread_latest_orderbook_snapshots(self, **kwargs: Any) -> list[OrderBookSnapshot]:
        return await asyncio.to_thread(self.read_latest_orderbook_snapshots, **kwargs)

    async def aread_metar_observations(self, **kwargs: Any) -> list[MetarObservation]:
        return await asyncio.to_thread(self.read_metar_observations, **kwargs)

    async def aread_ensemble_snapshots(self, **kwargs: Any) -> list[EnsembleSnapshot]:
        return await asyncio.to_thread(self.read_ensemble_snapshots, **kwargs)

    async def aread_latest_ensemble_snapshots(self, **kwargs: Any) -> list[EnsembleSnapshot]:
        return await asyncio.to_thread(self.read_latest_ensemble_snapshots, **kwargs)

    def get_health(self) -> ArchiveHealth:
        """Inspect Parquet partitions, file counts, byte footprint, and UTC timestamp bounds."""
        total_files = 0
        total_bytes = 0
        kinds_stats: dict[str, ArchiveKindStats] = {}

        for kind in ("orderbook", "metar", "ensemble"):
            kind_dir = self.base_dir / kind
            if not kind_dir.exists():
                kinds_stats[kind] = ArchiveKindStats()
                continue

            files = sorted(kind_dir.glob("dt=*/*.parquet"))
            partitions = sorted(
                {p.parent.name.removeprefix("dt=") for p in files if p.parent.name.startswith("dt=")}
            )
            kind_bytes = sum(p.stat().st_size for p in files)
            row_count = 0
            earliest: datetime | None = None
            latest: datetime | None = None

            for file_path in files:
                table = pq.read_table(file_path, columns=["ingested_at_utc"])
                row_count += table.num_rows
                if table.num_rows > 0:
                    stamps = [_ensure_utc(ts) for ts in table.column("ingested_at_utc").to_pylist()]
                    f_min = min(stamps)
                    f_max = max(stamps)
                    earliest = f_min if earliest is None or f_min < earliest else earliest
                    latest = f_max if latest is None or f_max > latest else latest

            total_files += len(files)
            total_bytes += kind_bytes
            kinds_stats[kind] = ArchiveKindStats(
                file_count=len(files),
                row_count=row_count,
                bytes=kind_bytes,
                partitions=partitions,
                earliest_ingested_at_utc=earliest,
                latest_ingested_at_utc=latest,
            )

        return ArchiveHealth(
            base_dir=str(self.base_dir),
            total_files=total_files,
            total_bytes=total_bytes,
            kinds=kinds_stats,
        )

    async def aget_health(self) -> ArchiveHealth:
        return await asyncio.to_thread(self.get_health)

    def compact_completed_partitions(
        self,
        *,
        before_date_utc: date | None = None,
        kinds: Iterable[ArchiveKind] = ("orderbook", "metar", "ensemble"),
        min_age_minutes: float = 30.0,
        compression: str = "zstd",
        compression_level: int = 3,
        dry_run: bool = False,
        backup_dir: Path | str | None = None,
    ) -> ArchiveCompactionReport:
        """Losslessly merge small per-day Parquet parts into one verified compressed file per day.

        Safety guarantees:
        - Strictly skips active/future partitions (``dt >= before_date_utc``) and any partition
          whose newest file was modified within ``min_age_minutes``.
        - Drops ZERO rows (preserves every timestamp and heartbeat snapshot verbatim).
        - Re-reads the written temp file from disk and verifies exact schema, row count, and
          cell-for-cell SHA-256 digest before atomically publishing and retiring originals.
        """
        cutoff_date = before_date_utc or datetime.now(timezone.utc).date()
        cutoff_str = cutoff_date.isoformat()
        now_epoch = time.time()
        backup_root = Path(backup_dir) if backup_dir is not None else None

        results: list[PartitionCompactionResult] = []
        tot_files_before = 0
        tot_files_after = 0
        tot_rows_before = 0
        tot_rows_after = 0
        tot_bytes_before = 0
        tot_bytes_after = 0

        for kind in kinds:
            kind_dir = self.base_dir / kind
            if not kind_dir.exists():
                continue
            schema = KIND_SCHEMAS[kind]

            for part_dir in sorted(kind_dir.glob("dt=*")):
                if not part_dir.is_dir():
                    continue
                dt_str = part_dir.name.removeprefix("dt=")
                files = sorted(part_dir.glob("*.parquet"))
                if not files:
                    results.append(
                        PartitionCompactionResult(
                            kind=kind,
                            partition_date=dt_str,
                            status="skipped_empty",
                        )
                    )
                    continue

                bytes_before = sum(f.stat().st_size for f in files)
                rows_before = sum(pq.read_metadata(f).num_rows for f in files)
                tot_files_before += len(files)
                tot_rows_before += rows_before
                tot_bytes_before += bytes_before

                if dt_str >= cutoff_str:
                    tot_files_after += len(files)
                    tot_rows_after += rows_before
                    tot_bytes_after += bytes_before
                    results.append(
                        PartitionCompactionResult(
                            kind=kind,
                            partition_date=dt_str,
                            status="skipped_active",
                            files_before=len(files),
                            files_after=len(files),
                            rows_before=rows_before,
                            rows_after=rows_before,
                            bytes_before=bytes_before,
                            bytes_after=bytes_before,
                        )
                    )
                    continue

                if min_age_minutes > 0.0:
                    newest_mtime = max(f.stat().st_mtime for f in files)
                    if (now_epoch - newest_mtime) < min_age_minutes * 60.0:
                        tot_files_after += len(files)
                        tot_rows_after += rows_before
                        tot_bytes_after += bytes_before
                        results.append(
                            PartitionCompactionResult(
                                kind=kind,
                                partition_date=dt_str,
                                status="skipped_recent",
                                files_before=len(files),
                                files_after=len(files),
                                rows_before=rows_before,
                                rows_after=rows_before,
                                bytes_before=bytes_before,
                                bytes_after=bytes_before,
                            )
                        )
                        continue

                if len(files) == 1 and files[0].name.startswith("compact-"):
                    tot_files_after += 1
                    tot_rows_after += rows_before
                    tot_bytes_after += bytes_before
                    results.append(
                        PartitionCompactionResult(
                            kind=kind,
                            partition_date=dt_str,
                            status="skipped_already_compact",
                            files_before=1,
                            files_after=1,
                            rows_before=rows_before,
                            rows_after=rows_before,
                            bytes_before=bytes_before,
                            bytes_after=bytes_before,
                            output_file=str(files[0]),
                            verified=True,
                        )
                    )
                    continue

                tables: list[pa.Table] = []
                for f in files:
                    tbl = pq.read_table(f)
                    if tbl.num_rows == 0:
                        continue
                    if not tbl.schema.equals(schema):
                        # Forward-compatible schema evolution: fill missing nullable columns (e.g. tick_size) with nulls
                        existing_names = set(tbl.column_names)
                        cols = [
                            tbl.column(field.name)
                            if field.name in existing_names
                            else pa.nulls(tbl.num_rows, type=field.type)
                            for field in schema
                        ]
                        tbl = pa.Table.from_arrays(cols, schema=schema)
                    tables.append(tbl)

                if not tables:
                    merged = pa.Table.from_pylist([], schema=schema)
                else:
                    # Preserve exact sorted-filename concatenation order so readers that
                    # break ties by first-seen row (e.g. dedupe_by_station_fetch=True)
                    # observe bit-for-bit identical streams before and after compaction.
                    merged = pa.concat_tables(tables)

                if merged.num_rows != rows_before:
                    raise RuntimeError(
                        f"Pre-write row count mismatch in {kind}/dt={dt_str}: "
                        f"expected {rows_before}, got {merged.num_rows}"
                    )

                expected_digest = _table_content_digest(merged)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
                final_name = f"compact-{dt_str}-{stamp}-{uuid4().hex[:6]}.parquet"

                if dry_run:
                    with tempfile.TemporaryDirectory(prefix="wq_compact_dry_") as tmp_dir:
                        tmp_path = Path(tmp_dir) / f".{final_name}.tmp"
                        pq.write_table(
                            merged,
                            tmp_path,
                            compression=compression,
                            compression_level=compression_level,
                        )
                        verify_tbl = pq.read_table(tmp_path)
                        if verify_tbl.num_rows != rows_before:
                            raise RuntimeError(
                                f"Dry-run row verification failed in {kind}/dt={dt_str}"
                            )
                        if not verify_tbl.schema.equals(schema):
                            raise RuntimeError(
                                f"Dry-run schema verification failed in {kind}/dt={dt_str}"
                            )
                        if _table_content_digest(verify_tbl) != expected_digest:
                            raise RuntimeError(
                                f"Dry-run SHA-256 digest mismatch in {kind}/dt={dt_str}"
                            )
                        bytes_after = tmp_path.stat().st_size

                    tot_files_after += 1
                    tot_rows_after += rows_before
                    tot_bytes_after += bytes_after
                    results.append(
                        PartitionCompactionResult(
                            kind=kind,
                            partition_date=dt_str,
                            status="dry_run",
                            files_before=len(files),
                            files_after=1,
                            rows_before=rows_before,
                            rows_after=rows_before,
                            bytes_before=bytes_before,
                            bytes_after=bytes_after,
                            output_file=str(part_dir / final_name),
                            verified=True,
                        )
                    )
                    continue

                # Apply mode: write hidden .tmp (invisible to *.parquet globs), verify fully, swap atomically
                tmp_path = part_dir / f".{final_name}.tmp"
                final_path = part_dir / final_name
                try:
                    pq.write_table(
                        merged,
                        tmp_path,
                        compression=compression,
                        compression_level=compression_level,
                    )
                    verify_tbl = pq.read_table(tmp_path)
                    if verify_tbl.num_rows != rows_before:
                        raise RuntimeError(
                            f"Post-write row verification failed in {kind}/dt={dt_str}: "
                            f"expected {rows_before}, got {verify_tbl.num_rows}"
                        )
                    if not verify_tbl.schema.equals(schema):
                        raise RuntimeError(
                            f"Post-write schema verification failed in {kind}/dt={dt_str}"
                        )
                    if _table_content_digest(verify_tbl) != expected_digest:
                        raise RuntimeError(
                            f"Post-write SHA-256 digest mismatch in {kind}/dt={dt_str}"
                        )
                    bytes_after = tmp_path.stat().st_size
                    os.replace(tmp_path, final_path)
                except Exception:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
                    raise

                # Retire original small parts (backing them up first if backup_dir is provided)
                for src in files:
                    dest = (backup_root / kind / f"dt={dt_str}" / src.name) if backup_root is not None else None
                    _move_or_unlink_with_retry(src, dest)

                # Final partition sanity check on disk
                remaining_files = sorted(part_dir.glob("*.parquet"))
                post_rows = sum(pq.read_metadata(p).num_rows for p in remaining_files)
                if post_rows != rows_before:
                    raise RuntimeError(
                        f"Final partition verification mismatch in {kind}/dt={dt_str}: "
                        f"expected {rows_before}, found {post_rows}"
                    )

                tot_files_after += len(remaining_files)
                tot_rows_after += post_rows
                tot_bytes_after += bytes_after
                results.append(
                    PartitionCompactionResult(
                        kind=kind,
                        partition_date=dt_str,
                        status="compacted",
                        files_before=len(files),
                        files_after=len(remaining_files),
                        rows_before=rows_before,
                        rows_after=post_rows,
                        bytes_before=bytes_before,
                        bytes_after=bytes_after,
                        output_file=str(final_path),
                        verified=True,
                    )
                )

        return ArchiveCompactionReport(
            base_dir=str(self.base_dir),
            before_date_utc=cutoff_str,
            dry_run=dry_run,
            backup_dir=str(backup_root) if backup_root is not None else None,
            partitions=results,
            total_files_before=tot_files_before,
            total_files_after=tot_files_after,
            total_rows_before=tot_rows_before,
            total_rows_after=tot_rows_after,
            total_bytes_before=tot_bytes_before,
            total_bytes_after=tot_bytes_after,
            bytes_saved=max(0, tot_bytes_before - tot_bytes_after),
        )

    async def acompact_completed_partitions(self, **kwargs: Any) -> ArchiveCompactionReport:
        return await asyncio.to_thread(self.compact_completed_partitions, **kwargs)

    def _write_partitioned(
        self,
        kind: ArchiveKind,
        records: Iterable[TModel],
        to_row: Callable[[TModel], dict[str, Any]],
    ) -> list[Path]:
        by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            ingested = _ensure_utc(record.ingested_at_utc)
            dt_key = ingested.date().isoformat()
            by_date[dt_key].append(to_row(record))

        if not by_date:
            return []

        schema = KIND_SCHEMAS[kind]
        written: list[Path] = []
        for dt_key, rows in sorted(by_date.items()):
            part_dir = self.base_dir / kind / f"dt={dt_key}"
            part_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
            file_path = part_dir / f"part-{stamp}-{uuid4().hex[:8]}.parquet"
            table = pa.Table.from_pylist(rows, schema=schema)
            # Atomic publish: write to a hidden .tmp (invisible to *.parquet globs), then swap in,
            # so a crash/restart mid-write can never leave a footer-less corrupt part file.
            tmp_path = part_dir / f".{file_path.name}.tmp"
            try:
                pq.write_table(table, tmp_path, compression="zstd", compression_level=3)
                os.replace(tmp_path, file_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
            written.append(file_path)
        return written

    def _read_rows(
        self,
        kind: ArchiveKind,
        *,
        decision_time: datetime | None,
        start_utc: datetime | None,
        end_utc: datetime | None,
    ) -> list[dict[str, Any]]:
        kind_dir = self.base_dir / kind
        if not kind_dir.exists():
            return []

        decision_utc = _ensure_utc(decision_time) if decision_time is not None else None
        start_norm = _ensure_utc(start_utc) if start_utc is not None else None
        end_norm = _ensure_utc(end_utc) if end_utc is not None else None

        max_date = decision_utc.date().isoformat() if decision_utc is not None else None
        if end_norm is not None:
            end_date = end_norm.date().isoformat()
            max_date = end_date if max_date is None or end_date < max_date else max_date
        min_date = start_norm.date().isoformat() if start_norm is not None else None

        rows: list[dict[str, Any]] = []
        for part_dir in sorted(kind_dir.glob("dt=*")):
            dt_str = part_dir.name.removeprefix("dt=")
            if min_date is not None and dt_str < min_date:
                continue
            if max_date is not None and dt_str > max_date:
                continue
            for file_path in sorted(part_dir.glob("*.parquet")):
                if decision_utc is not None or start_norm is not None or end_norm is not None:
                    ts_table = pq.read_table(file_path, columns=["ingested_at_utc"])
                    if ts_table.num_rows == 0:
                        continue
                    has_match = any(
                        (decision_utc is None or _ensure_utc(ts) < decision_utc)
                        and (start_norm is None or _ensure_utc(ts) >= start_norm)
                        and (end_norm is None or _ensure_utc(ts) <= end_norm)
                        for ts in ts_table.column("ingested_at_utc").to_pylist()
                    )
                    if not has_match:
                        continue
                table = pq.read_table(file_path)
                for row in table.to_pylist():
                    ingested = _ensure_utc(row["ingested_at_utc"])
                    if decision_utc is not None and ingested >= decision_utc:
                        continue
                    if start_norm is not None and ingested < start_norm:
                        continue
                    if end_norm is not None and ingested > end_norm:
                        continue
                    rows.append(row)

        rows.sort(key=lambda r: _ensure_utc(r["ingested_at_utc"]))
        return rows
