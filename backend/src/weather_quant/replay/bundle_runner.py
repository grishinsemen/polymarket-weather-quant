"""Two-layer baked 5m Replay Bundles and fast zero-SQLite Experiment Replay runner."""

from __future__ import annotations

import gc
import gzip
import hashlib
import json
import math
import os
import pickle
from bisect import bisect_right, insort
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Literal
from zoneinfo import ZoneInfoNotFoundError

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from weather_quant.archive.parquet_store import OrderBookMetadataScan, ParquetArchiveStore
from weather_quant.domain.clock import TemporalIntegrityError, VirtualClock, assert_before_decision
from weather_quant.domain.models import (
    EnsembleSnapshot,
    EventProbabilitySnapshot,
    ExperimentRunSummary,
    MetarObservation,
    ModelVersionRecord,
    OrderBookSnapshot,
    OrderLevel,
    WeatherEvent,
)
from weather_quant.ml.quantile_mos import (
    MosProbabilityProvider,
    QuantileMosModel,
    is_ml_mos_model,
)
from weather_quant.probability.engine import (
    DailyBiasObservation,
    build_daily_bias_observations_from_history,
    extract_wn3_gee_extreme_c,
)
from weather_quant.replay.fast_store import InMemoryReplayStore
from weather_quant.replay.metrics import (
    ForecastEvalObservation,
    ReplayDiagnostics,
    compute_brain_slice_metrics,
    compute_strategy_contour_metrics,
    evaluate_replay_gates,
    extract_market_probs,
)
from weather_quant.replay.prob_cache import (
    DEFAULT_PROB_CACHE_DIR,
    DiskProbabilityCache,
    model_config_fingerprint,
)
from weather_quant.replay.runner import (
    ExperimentReplayResult,
    ReplayEquityPoint,
    ReplayProgressCallback,
    ReplayTradeEntry,
    build_prob_engine,
    coalesce_replay_ticks,
    compute_brier_score,
    compute_equity_sharpe,
    compute_log_loss,
    deterministic_run_id,
    ensure_utc,
    get_zoneinfo,
    group_routine_metars_by_station,
    metar_available_at_utc,
    resolve_winning_bucket_index,
    select_freshest_ensemble,
    settle_expired_events,
)
from weather_quant.strategy.engine import (
    StrategyEngine,
    StrategyParams,
    StrategyVersionRecord,
    derive_no_book,
    settlement_close_utc,
)
from weather_quant.strategy.paper_executor import PaperExecutor

BUNDLE_SCHEMA_VERSION = 2
_EPS = 1e-9
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

_BOOK_PARQUET_SCHEMA = pa.schema(
    [
        ("tick_idx", pa.int32()),
        ("ingested_ts_ns", pa.int64()),
        ("event_idx", pa.int32()),
        ("bucket_idx", pa.int32()),
        ("token_idx", pa.int32()),
        ("best_bid", pa.float64()),
        ("best_ask", pa.float64()),
        ("midpoint", pa.float64()),
        ("spread", pa.float64()),
        ("tick_size", pa.float64()),
        ("is_stale", pa.bool_()),
        ("bids_json", pa.string()),
        ("asks_json", pa.string()),
    ]
)

ProbTupleKey = tuple[str, str, int, str]


@dataclass(slots=True)
class EnsembleLite:
    """Compact ensemble header (no member_temps_c) for fast low-RAM replay."""

    event_id: str
    station_icao: str
    ingested_at_utc: datetime
    hourly_timestamps_utc: list[datetime]
    member_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_snapshot(cls, ens: EnsembleSnapshot) -> "EnsembleLite":
        return cls(
            event_id=ens.event_id,
            station_icao=ens.station_icao,
            ingested_at_utc=ensure_utc(ens.ingested_at_utc),
            hourly_timestamps_utc=[ensure_utc(ts) for ts in ens.hourly_timestamps_utc],
            member_count=int(ens.member_count),
        )


def _dt_to_ns(ts: datetime) -> int:
    u = ensure_utc(ts)
    delta = u - _EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _ns_to_dt(ns: int) -> datetime:
    sec, rem_ns = divmod(int(ns), 1_000_000_000)
    return _EPOCH + timedelta(seconds=sec, microseconds=rem_ns // 1_000)


def _is_routine_metar(m: MetarObservation) -> bool:
    return bool(m.is_routine and not m.raw_report.strip().upper().startswith("SPECI"))


def _opt_float(val: float) -> float | None:
    return None if math.isnan(val) else float(val)


def safe_model_filename(model_version: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in model_version)


def model_config_sha256(model_rec: ModelVersionRecord) -> str:
    cfg = {k: v for k, v in (model_rec.config_json or {}).items() if k != "ui_hidden"}
    raw = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def probs_bundle_path(bundle_dir: Path | str, model_version: str) -> Path:
    return Path(bundle_dir) / f"probs_{safe_model_filename(model_version)}.pkl.gz"


_OS_SET = object.__setattr__
_OBS_FIELDS = frozenset(OrderBookSnapshot.model_fields)
_LVL_FIELDS = frozenset(OrderLevel.model_fields)
_NEW = object.__new__


def _fast_level(price: float, size: float) -> OrderLevel:
    """Equivalent to ``OrderLevel.model_construct`` without pydantic's per-call overhead."""
    o = _NEW(OrderLevel)
    _OS_SET(o, "__dict__", {"price": price, "size": size})
    _OS_SET(o, "__pydantic_fields_set__", set(_LVL_FIELDS))
    _OS_SET(o, "__pydantic_extra__", None)
    _OS_SET(o, "__pydantic_private__", None)
    return o


def _fast_snapshot(d: dict[str, Any]) -> OrderBookSnapshot:
    """Equivalent to ``OrderBookSnapshot.model_construct(**d)`` (all fields supplied)."""
    o = _NEW(OrderBookSnapshot)
    _OS_SET(o, "__dict__", d)
    _OS_SET(o, "__pydantic_fields_set__", set(_OBS_FIELDS))
    _OS_SET(o, "__pydantic_extra__", None)
    _OS_SET(o, "__pydantic_private__", None)
    return o


def _parse_levels_cached(raw_json: str, cache: dict[str, list[OrderLevel]]) -> list[OrderLevel]:
    cached = cache.get(raw_json)
    if cached is not None:
        return cached
    if not raw_json or raw_json == "[]":
        empty: list[OrderLevel] = []
        cache[raw_json] = empty
        return empty
    parsed = json.loads(raw_json)
    levels = [
        _fast_level(float(lvl["price"]), float(lvl["size"]))
        if isinstance(lvl, dict)
        else _fast_level(float(lvl[0]), float(lvl[1]))
        for lvl in parsed
    ]
    cache[raw_json] = levels
    return levels


def _levels_to_json(levels: Sequence[OrderLevel]) -> str:
    if not levels:
        return "[]"
    return json.dumps([[lvl.price, lvl.size] for lvl in levels], separators=(",", ":"))


def _col_to_float64_nan(col: pa.Array | pa.ChunkedArray) -> np.ndarray:
    arr = col.to_numpy(zero_copy_only=False)
    if arr.dtype == np.float64:
        return arr
    return arr.astype(np.float64, copy=False)


def _col_to_bool(col: pa.Array | pa.ChunkedArray) -> np.ndarray:
    return col.fill_null(False).to_numpy(zero_copy_only=False).astype(np.bool_, copy=False)


@dataclass
class _BookColumns:
    """Compact NumPy + PyArrow columnar orderbook layer (keeps JSON strings in Arrow memory)."""

    row_count: int
    tick_idx: np.ndarray
    ingested_ts_ns: np.ndarray
    event_idx: np.ndarray
    bucket_idx: np.ndarray
    token_idx: np.ndarray
    best_bid: np.ndarray
    best_ask: np.ndarray
    midpoint: np.ndarray
    spread: np.ndarray
    tick_size: np.ndarray
    is_stale: np.ndarray
    bids_json_arr: pa.Array | pa.ChunkedArray
    asks_json_arr: pa.Array | pa.ChunkedArray
    tick_offsets: np.ndarray

    @classmethod
    def from_table(cls, table: pa.Table, num_ticks: int) -> "_BookColumns":
        n = table.num_rows
        if n == 0:
            empty_f = np.empty(0, dtype=np.float64)
            empty_s = pa.array([], type=pa.string())
            return cls(
                row_count=0,
                tick_idx=np.empty(0, dtype=np.int32),
                ingested_ts_ns=np.empty(0, dtype=np.int64),
                event_idx=np.empty(0, dtype=np.int32),
                bucket_idx=np.empty(0, dtype=np.int32),
                token_idx=np.empty(0, dtype=np.int32),
                best_bid=empty_f,
                best_ask=empty_f,
                midpoint=empty_f,
                spread=empty_f,
                tick_size=empty_f,
                is_stale=np.empty(0, dtype=np.bool_),
                bids_json_arr=empty_s,
                asks_json_arr=empty_s,
                tick_offsets=np.zeros(num_ticks + 1, dtype=np.int64),
            )
        t_arr = table.column("tick_idx").to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
        offsets = np.searchsorted(t_arr, np.arange(num_ticks + 1, dtype=np.int32), side="left")
        return cls(
            row_count=n,
            tick_idx=t_arr,
            ingested_ts_ns=table.column("ingested_ts_ns").to_numpy(zero_copy_only=False).astype(np.int64, copy=False),
            event_idx=table.column("event_idx").to_numpy(zero_copy_only=False).astype(np.int32, copy=False),
            bucket_idx=table.column("bucket_idx").to_numpy(zero_copy_only=False).astype(np.int32, copy=False),
            token_idx=table.column("token_idx").to_numpy(zero_copy_only=False).astype(np.int32, copy=False),
            best_bid=_col_to_float64_nan(table.column("best_bid")),
            best_ask=_col_to_float64_nan(table.column("best_ask")),
            midpoint=_col_to_float64_nan(table.column("midpoint")),
            spread=_col_to_float64_nan(table.column("spread")),
            tick_size=_col_to_float64_nan(table.column("tick_size")),
            is_stale=_col_to_bool(table.column("is_stale")),
            bids_json_arr=table.column("bids_json"),
            asks_json_arr=table.column("asks_json"),
            tick_offsets=offsets,
        )

    def materialize(
        self,
        row_idx: int,
        event_ids: Sequence[str],
        bucket_ids: Sequence[str],
        token_ids: Sequence[str],
        bids_cache: dict[str, list[OrderLevel]],
        asks_cache: dict[str, list[OrderLevel]],
    ) -> OrderBookSnapshot:
        bj = self.bids_json_arr[row_idx].as_py() or "[]"
        aj = self.asks_json_arr[row_idx].as_py() or "[]"
        return _fast_snapshot(
            {
                "event_id": event_ids[int(self.event_idx[row_idx])],
                "bucket_id": bucket_ids[int(self.bucket_idx[row_idx])],
                "token_id": token_ids[int(self.token_idx[row_idx])],
                "bids": _parse_levels_cached(bj, bids_cache),
                "asks": _parse_levels_cached(aj, asks_cache),
                "best_bid": _opt_float(self.best_bid[row_idx]),
                "best_ask": _opt_float(self.best_ask[row_idx]),
                "midpoint": _opt_float(self.midpoint[row_idx]),
                "spread": _opt_float(self.spread[row_idx]),
                "tick_size": _opt_float(self.tick_size[row_idx]),
                "ingested_at_utc": _ns_to_dt(int(self.ingested_ts_ns[row_idx])),
                "is_stale": bool(self.is_stale[row_idx]),
            }
        )


@dataclass
class ReplayBundle:
    """Loaded two-layer replay bundle held in memory for fast multi-variant A/B runs."""

    bundle_dir: Path
    manifest: dict[str, Any]
    start_utc: datetime
    end_utc: datetime
    ticks: list[datetime]
    events_sorted: list[WeatherEvent]
    event_ids: list[str]
    bucket_ids: list[str]
    token_ids: list[str]
    event_idx_by_id: dict[str, int]
    bucket_idx_by_id: dict[str, int]
    ensembles_lite: list[EnsembleLite]
    prior_ensembles_lite: list[EnsembleLite]
    metars_sorted: list[MetarObservation]
    prior_metars_sorted: list[MetarObservation]
    settlement_metars_by_icao: dict[str, list[MetarObservation]]
    metars_sorted_by_icao: dict[str, list[MetarObservation]]
    event_tz_by_id: dict[str, Any]
    book_scan_row_count: int
    book_stamps_sha256: str
    max_book_ingested_at_utc: datetime | None
    subbar_mode: Literal["extremes", "all"]
    books_5m: _BookColumns
    books_subbar: _BookColumns
    _bids_cache: dict[str, list[OrderLevel]] = field(default_factory=dict)
    _asks_cache: dict[str, list[OrderLevel]] = field(default_factory=dict)


def _write_table_atomic(writer: pq.ParquetWriter, tmp_path: Path, final_path: Path) -> None:
    writer.close()
    os.replace(tmp_path, final_path)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.with_suffix(f".tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _build_chunk_table_from_cols(
    tick_idx_c: list[int],
    ns_c: list[int],
    ev_c: list[int],
    bk_c: list[int],
    tk_c: list[int],
    bb_c: list[float | None],
    ba_c: list[float | None],
    mp_c: list[float | None],
    sp_c: list[float | None],
    ts_c: list[float | None],
    st_c: list[bool],
    bj_c: list[str],
    aj_c: list[str],
) -> pa.Table:
    if not tick_idx_c:
        return pa.Table.from_pylist([], schema=_BOOK_PARQUET_SCHEMA)
    return pa.Table.from_arrays(
        [
            pa.array(tick_idx_c, type=pa.int32()),
            pa.array(ns_c, type=pa.int64()),
            pa.array(ev_c, type=pa.int32()),
            pa.array(bk_c, type=pa.int32()),
            pa.array(tk_c, type=pa.int32()),
            pa.array(bb_c, type=pa.float64()),
            pa.array(ba_c, type=pa.float64()),
            pa.array(mp_c, type=pa.float64()),
            pa.array(sp_c, type=pa.float64()),
            pa.array(ts_c, type=pa.float64()),
            pa.array(st_c, type=pa.bool_()),
            pa.array(bj_c, type=pa.string()),
            pa.array(aj_c, type=pa.string()),
        ],
        schema=_BOOK_PARQUET_SCHEMA,
    )


def _extract_bundle_book_layers_from_archive(
    *,
    book_scan: OrderBookMetadataScan,
    ticks: Sequence[datetime],
    event_ids_set: set[str],
    start_utc: datetime,
    end_utc: datetime,
    books_5m_path: Path,
    books_subbar_path: Path,
    subbar_mode: Literal["extremes", "all"],
    max_ticks_per_chunk: int = 180,
) -> tuple[list[str], list[str], list[str], int, int]:
    """Stream raw archive chunks into disjoint books_5m.parquet + books_subbar.parquet (non-final only)."""
    event_id_list = sorted(event_ids_set)
    event_idx_map = {eid: idx for idx, eid in enumerate(event_id_list)}
    bucket_idx_map: dict[str, int] = {}
    token_idx_map: dict[str, int] = {}
    bucket_id_list: list[str] = []
    token_id_list: list[str] = []

    def _get_or_add(mapping: dict[str, int], items: list[str], key: str) -> int:
        idx = mapping.get(key)
        if idx is None:
            idx = len(items)
            mapping[key] = idx
            items.append(key)
        return idx

    tmp_5m = books_5m_path.with_suffix(f".tmp.{os.getpid()}.parquet")
    tmp_sub = books_subbar_path.with_suffix(f".tmp.{os.getpid()}.parquet")
    writer_5m = pq.ParquetWriter(tmp_5m, _BOOK_PARQUET_SCHEMA, compression="zstd")
    writer_sub = pq.ParquetWriter(tmp_sub, _BOOK_PARQUET_SCHEMA, compression="zstd")
    rows_5m_total = 0
    rows_sub_total = 0

    meta_cols = (
        ["event_id", "bucket_id", "token_id", "ingested_at_utc", "best_bid", "best_ask"]
        if subbar_mode == "extremes"
        else ["event_id", "bucket_id", "token_id", "ingested_at_utc"]
    )
    step = max(1, int(max_ticks_per_chunk))
    file_ranges = book_scan.file_ranges

    try:
        for i0 in range(0, len(ticks), step):
            i1 = min(len(ticks), i0 + step)
            chunk_ticks = [ensure_utc(t) for t in ticks[i0:i1]]
            win_start = ensure_utc(ticks[i0 - 1]) if i0 > 0 else None
            win_end = chunk_ticks[-1]

            overlapping_files = [
                fp
                for fp, f_min, f_max in file_ranges
                if f_max >= (win_start if win_start is not None else f_max) and f_min < win_end
            ]
            if not overlapping_files:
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
                bb_c = meta.column("best_bid").to_pylist() if subbar_mode == "extremes" else None
                ba_c = meta.column("best_ask").to_pylist() if subbar_mode == "extremes" else None
                for idx in range(meta.num_rows):
                    ev_val = ev_c[idx]
                    if event_ids_set and ev_val not in event_ids_set:
                        continue
                    ingested = ensure_utc(in_c[idx])
                    if win_start is not None and ingested < win_start:
                        continue
                    if ingested >= win_end:
                        continue
                    if ingested < start_utc or ingested > end_utc:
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
                del meta

            if not raw_rows:
                continue

            raw_rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))

            latest_slot_idx: dict[tuple[int, str, str], int] = {}
            min_ask_slot: dict[tuple[int, str, str], tuple[float, int]] = {}
            max_bid_slot: dict[tuple[int, str, str], tuple[float, int]] = {}
            slot_by_pos: list[int] = [0] * len(raw_rows)

            for pos, (ingested, ev_val, bk_val, _tk, bb_val, ba_val, _fp, _ridx) in enumerate(raw_rows):
                slot = bisect_right(chunk_ticks, ingested)
                slot_by_pos[pos] = slot
                s_key = (slot, ev_val, bk_val)
                latest_slot_idx[s_key] = pos
                if subbar_mode == "extremes":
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

            latest_pos_set = set(latest_slot_idx.values())
            if subbar_mode == "extremes":
                keep_set = set(latest_pos_set)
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
            else:
                surviving_positions = list(range(len(raw_rows)))

            n_surv = len(surviving_positions)
            wanted_by_file: dict[Path, list[tuple[int, int]]] = {}
            for out_pos, raw_pos in enumerate(surviving_positions):
                wanted_by_file.setdefault(raw_rows[raw_pos][6], []).append((raw_rows[raw_pos][7], out_pos))

            # Flat pre-allocated columnar lists (avoid millions of dicts!)
            c_tick = [0] * n_surv
            c_ns = [0] * n_surv
            c_ev = [0] * n_surv
            c_bk = [0] * n_surv
            c_tk = [0] * n_surv
            c_bb: list[float | None] = [None] * n_surv
            c_ba: list[float | None] = [None] * n_surv
            c_mp: list[float | None] = [None] * n_surv
            c_sp: list[float | None] = [None] * n_surv
            c_ts: list[float | None] = [None] * n_surv
            c_st: list[bool] = [False] * n_surv
            c_bj: list[str] = ["[]"] * n_surv
            c_aj: list[str] = ["[]"] * n_surv
            c_is_latest = [False] * n_surv

            for fp, pairs in wanted_by_file.items():
                tbl = pq.read_table(fp)
                col_names = set(tbl.column_names)
                take_indices = [ridx for ridx, _ in pairs]
                need_take = len(take_indices) < tbl.num_rows or any(
                    ridx != pos for pos, ridx in enumerate(take_indices)
                )
                sub = tbl.take(take_indices) if need_take else tbl
                del tbl
                ev_c = sub.column("event_id").to_pylist()
                bk_c = sub.column("bucket_id").to_pylist()
                tk_c = sub.column("token_id").to_pylist()
                bd_c = sub.column("bids_json").to_pylist()
                ak_c = sub.column("asks_json").to_pylist()
                bb_c = sub.column("best_bid").to_pylist()
                ba_c = sub.column("best_ask").to_pylist()
                mp_c = sub.column("midpoint").to_pylist()
                sp_c = sub.column("spread").to_pylist()
                ts_c = sub.column("tick_size").to_pylist() if "tick_size" in col_names else None
                in_c = sub.column("ingested_at_utc").to_pylist()
                st_c = sub.column("is_stale").to_pylist()
                del sub
                for local_i, (_, out_pos) in enumerate(pairs):
                    raw_pos = surviving_positions[out_pos]
                    c_tick[out_pos] = i0 + slot_by_pos[raw_pos]
                    c_ns[out_pos] = _dt_to_ns(in_c[local_i])
                    c_ev[out_pos] = _get_or_add(event_idx_map, event_id_list, ev_c[local_i])
                    c_bk[out_pos] = _get_or_add(bucket_idx_map, bucket_id_list, bk_c[local_i])
                    c_tk[out_pos] = _get_or_add(token_idx_map, token_id_list, tk_c[local_i])
                    c_bb[out_pos] = bb_c[local_i]
                    c_ba[out_pos] = ba_c[local_i]
                    c_mp[out_pos] = mp_c[local_i]
                    c_sp[out_pos] = sp_c[local_i]
                    c_ts[out_pos] = ts_c[local_i] if ts_c is not None else None
                    c_st[out_pos] = bool(st_c[local_i])
                    c_bj[out_pos] = bd_c[local_i] or "[]"
                    c_aj[out_pos] = ak_c[local_i] or "[]"
                    c_is_latest[out_pos] = raw_pos in latest_pos_set

            idx_5m = [i for i in range(n_surv) if c_is_latest[i]]
            idx_sub = [i for i in range(n_surv) if not c_is_latest[i]]
            if idx_5m:
                tbl_5m = _build_chunk_table_from_cols(
                    [c_tick[i] for i in idx_5m],
                    [c_ns[i] for i in idx_5m],
                    [c_ev[i] for i in idx_5m],
                    [c_bk[i] for i in idx_5m],
                    [c_tk[i] for i in idx_5m],
                    [c_bb[i] for i in idx_5m],
                    [c_ba[i] for i in idx_5m],
                    [c_mp[i] for i in idx_5m],
                    [c_sp[i] for i in idx_5m],
                    [c_ts[i] for i in idx_5m],
                    [c_st[i] for i in idx_5m],
                    [c_bj[i] for i in idx_5m],
                    [c_aj[i] for i in idx_5m],
                )
                writer_5m.write_table(tbl_5m)
                rows_5m_total += tbl_5m.num_rows
                del tbl_5m
            if idx_sub:
                tbl_sub = _build_chunk_table_from_cols(
                    [c_tick[i] for i in idx_sub],
                    [c_ns[i] for i in idx_sub],
                    [c_ev[i] for i in idx_sub],
                    [c_bk[i] for i in idx_sub],
                    [c_tk[i] for i in idx_sub],
                    [c_bb[i] for i in idx_sub],
                    [c_ba[i] for i in idx_sub],
                    [c_mp[i] for i in idx_sub],
                    [c_sp[i] for i in idx_sub],
                    [c_ts[i] for i in idx_sub],
                    [c_st[i] for i in idx_sub],
                    [c_bj[i] for i in idx_sub],
                    [c_aj[i] for i in idx_sub],
                )
                writer_sub.write_table(tbl_sub)
                rows_sub_total += tbl_sub.num_rows
                del tbl_sub

            del raw_rows, surviving_positions, wanted_by_file
            del c_tick, c_ns, c_ev, c_bk, c_tk, c_bb, c_ba, c_mp, c_sp, c_ts, c_st, c_bj, c_aj, c_is_latest
            gc.collect()
            pa.default_memory_pool().release_unused()
    except Exception:
        writer_5m.close()
        writer_sub.close()
        for p in (tmp_5m, tmp_sub):
            if p.exists():
                p.unlink()
        raise

    _write_table_atomic(writer_5m, tmp_5m, books_5m_path)
    _write_table_atomic(writer_sub, tmp_sub, books_subbar_path)
    return event_id_list, bucket_id_list, token_id_list, rows_5m_total, rows_sub_total


def _extract_bundle_book_layers_from_list(
    *,
    books_sorted: Sequence[OrderBookSnapshot],
    ticks: Sequence[datetime],
    event_ids_set: set[str],
    books_5m_path: Path,
    books_subbar_path: Path,
    subbar_mode: Literal["extremes", "all"],
) -> tuple[list[str], list[str], list[str], int, int]:
    """Build disjoint books_5m.parquet and books_subbar.parquet (non-final only) from memory."""
    event_id_list = sorted(event_ids_set)
    event_idx_map = {eid: idx for idx, eid in enumerate(event_id_list)}
    bucket_idx_map: dict[str, int] = {}
    token_idx_map: dict[str, int] = {}
    bucket_id_list: list[str] = []
    token_id_list: list[str] = []

    def _get_or_add(mapping: dict[str, int], items: list[str], key: str) -> int:
        idx = mapping.get(key)
        if idx is None:
            idx = len(items)
            mapping[key] = idx
            items.append(key)
        return idx

    ticks_utc = [ensure_utc(t) for t in ticks]
    max_tick = ticks_utc[-1] if ticks_utc else None
    filtered: list[tuple[int, OrderBookSnapshot]] = []
    latest_slot_idx: dict[tuple[int, str, str], int] = {}
    min_ask_slot: dict[tuple[int, str, str], tuple[float, int]] = {}
    max_bid_slot: dict[tuple[int, str, str], tuple[float, int]] = {}

    for b in books_sorted:
        ing = ensure_utc(b.ingested_at_utc)
        if max_tick is not None and ing >= max_tick:
            continue
        slot = bisect_right(ticks_utc, ing)
        if slot >= len(ticks_utc):
            continue
        pos = len(filtered)
        filtered.append((slot, b))
        s_key = (slot, b.event_id, b.bucket_id)
        latest_slot_idx[s_key] = pos
        if subbar_mode == "extremes":
            if b.best_ask is not None:
                f_ba = float(b.best_ask)
                prev_a = min_ask_slot.get(s_key)
                if prev_a is None or f_ba < prev_a[0]:
                    min_ask_slot[s_key] = (f_ba, pos)
            if b.best_bid is not None:
                f_bb = float(b.best_bid)
                prev_b = max_bid_slot.get(s_key)
                if prev_b is None or f_bb > prev_b[0]:
                    max_bid_slot[s_key] = (f_bb, pos)

    latest_pos_set = set(latest_slot_idx.values())
    if subbar_mode == "extremes":
        keep_set = set(latest_pos_set)
        for s_key, (f_ba, min_pos) in min_ask_slot.items():
            lat_pos = latest_slot_idx[s_key]
            lat_ba = filtered[lat_pos][1].best_ask
            if lat_ba is None or f_ba < float(lat_ba) - 1e-6:
                keep_set.add(min_pos)
        for s_key, (f_bb, max_pos) in max_bid_slot.items():
            lat_pos = latest_slot_idx[s_key]
            lat_bb = filtered[lat_pos][1].best_bid
            if lat_bb is None or f_bb > float(lat_bb) + 1e-6:
                keep_set.add(max_pos)
        surviving = sorted(keep_set)
    else:
        surviving = list(range(len(filtered)))

    def _empty_cols() -> list[list[Any]]:
        return [[] for _ in range(13)]

    cols_5m = _empty_cols()
    cols_sub = _empty_cols()
    for pos in surviving:
        slot, b = filtered[pos]
        target = cols_5m if pos in latest_pos_set else cols_sub
        target[0].append(slot)
        target[1].append(_dt_to_ns(b.ingested_at_utc))
        target[2].append(_get_or_add(event_idx_map, event_id_list, b.event_id))
        target[3].append(_get_or_add(bucket_idx_map, bucket_id_list, b.bucket_id))
        target[4].append(_get_or_add(token_idx_map, token_id_list, b.token_id))
        target[5].append(b.best_bid)
        target[6].append(b.best_ask)
        target[7].append(b.midpoint)
        target[8].append(b.spread)
        target[9].append(b.tick_size)
        target[10].append(bool(b.is_stale))
        target[11].append(_levels_to_json(b.bids))
        target[12].append(_levels_to_json(b.asks))

    t5 = _build_chunk_table_from_cols(*cols_5m)
    tsub = _build_chunk_table_from_cols(*cols_sub)
    pq.write_table(t5, books_5m_path, compression="zstd")
    pq.write_table(tsub, books_subbar_path, compression="zstd")
    return event_id_list, bucket_id_list, token_id_list, t5.num_rows, tsub.num_rows


def _compute_book_stamp_hash_from_list(books_sorted: Sequence[OrderBookSnapshot]) -> tuple[int, str, datetime | None]:
    if not books_sorted:
        return 0, hashlib.sha256(b"[]").hexdigest(), None
    hasher = hashlib.sha256(b"[")
    for i, b in enumerate(books_sorted):
        if i:
            hasher.update(b",")
        item = [b.event_id, b.bucket_id, ensure_utc(b.ingested_at_utc).isoformat(), b.best_bid, b.best_ask]
        hasher.update(json.dumps(item, separators=(",", ":")).encode("utf-8"))
    hasher.update(b"]")
    return len(books_sorted), hasher.hexdigest(), ensure_utc(books_sorted[-1].ingested_at_utc)


def _load_ensembles_for_bundle_window(
    archive_store: ParquetArchiveStore,
    events_sorted: Sequence[WeatherEvent],
    model_rec: ModelVersionRecord,
    start_utc: datetime,
    end_utc: datetime,
) -> tuple[list[EnsembleSnapshot], list[EnsembleSnapshot]]:
    event_ids = {e.event_id for e in events_sorted}
    icaos = {e.station.icao.upper() for e in events_sorted}
    compact_replay = not bool((model_rec.config_json or {}).get("use_atmo_residual_lgb", False))
    all_ens = archive_store.read_ensemble_snapshots(
        start_utc=start_utc,
        end_utc=end_utc,
        dedupe_by_station_fetch=True,
        compact_for_hist_bias=compact_replay,
    )
    if event_ids:
        all_ens = [e for e in all_ens if e.event_id in event_ids or e.station_icao.upper() in icaos]
    all_ens.sort(key=lambda e: (ensure_utc(e.ingested_at_utc), e.event_id))

    bias_days = int((model_rec.config_json or {}).get("bias_window_days", (model_rec.config_json or {}).get("bias_days", 45)))
    prior_start = start_utc - timedelta(days=max(1, bias_days) + 2)
    prior_end = start_utc - timedelta(microseconds=1)
    use_freshest = bool((model_rec.config_json or {}).get("use_freshest_premarket_bias", False))
    prior_ens = archive_store.read_latest_ensemble_snapshots(
        start_utc=prior_start,
        end_utc=prior_end,
        dedupe_by="station_day",
        keep="latest" if use_freshest else "earliest",
        compact_for_hist_bias=compact_replay,
    )
    recent_ens = archive_store.read_ensemble_snapshots(
        start_utc=max(prior_start, start_utc - timedelta(hours=36)),
        end_utc=prior_end,
        dedupe_by_station_fetch=True,
        compact_for_hist_bias=compact_replay,
    )
    if icaos:
        prior_ens = [e for e in prior_ens if e.station_icao.upper() in icaos]
        recent_ens = [e for e in recent_ens if e.station_icao.upper() in icaos]
    merged: dict[tuple[str, datetime, datetime], EnsembleSnapshot] = {}
    for e in (*prior_ens, *recent_ens):
        ek = (e.station_icao.strip().upper(), ensure_utc(e.fetched_at_utc), ensure_utc(e.ingested_at_utc))
        merged[ek] = e
    prior_sorted = sorted(merged.values(), key=lambda e: (ensure_utc(e.ingested_at_utc), e.event_id))
    return all_ens, prior_sorted


def bake_bundle_probs(
    bundle_dir: Path | str,
    model_rec: ModelVersionRecord,
    *,
    mos_model: QuantileMosModel | None = None,
    ensembles_override: Sequence[EnsembleSnapshot] | None = None,
    prior_ensembles_override: Sequence[EnsembleSnapshot] | None = None,
    archive_store: ParquetArchiveStore | None = None,
    recent_bias_by_station: Mapping[str, Sequence[DailyBiasObservation]] | None = None,
    strict_temporal: bool = True,
    prob_cache_dir: Path | str = DEFAULT_PROB_CACHE_DIR,
    flush_disk_cache: bool = True,
    reuse_disk_cache: bool = True,
    progress_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Bake model probabilities for an existing replay bundle without touching orderbooks."""
    bdir = Path(bundle_dir)
    with open(bdir / "market_meta.pkl", "rb") as fh:
        meta = pickle.load(fh)

    ticks: list[datetime] = meta["ticks"]
    events_sorted: list[WeatherEvent] = meta["events_sorted"]
    event_ids: list[str] = meta["event_ids"]
    metars_sorted: list[MetarObservation] = meta["metars_sorted"]
    prior_metars_sorted: list[MetarObservation] = meta["prior_metars_sorted"]
    event_tz_name_by_id: dict[str, str] = meta["event_tz_name_by_id"]
    start_utc: datetime = ensure_utc(meta["start_utc"])
    end_utc: datetime = ensure_utc(meta["end_utc"])
    del meta

    if ensembles_override is not None and prior_ensembles_override is not None:
        ensembles_sorted = list(ensembles_override)
        prior_ensembles_sorted = list(prior_ensembles_override)
    elif archive_store is not None:
        ensembles_sorted, prior_ensembles_sorted = _load_ensembles_for_bundle_window(
            archive_store, events_sorted, model_rec, start_utc, end_utc
        )
    else:
        raise ValueError("bake_bundle_probs requires either ensembles_override or archive_store.")

    b5_meta = pq.read_table(bdir / "books_5m.parquet", columns=["tick_idx", "event_idx"])
    book_dirty_by_tick: dict[int, set[str]] = {}
    if b5_meta.num_rows > 0:
        t_col = b5_meta.column("tick_idx").to_numpy(zero_copy_only=False)
        e_col = b5_meta.column("event_idx").to_numpy(zero_copy_only=False)
        # Deduplicate (tick_idx, event_idx) via numpy unique for speed + tiny RAM
        pairs = np.unique(t_col.astype(np.int64) * 1_000_000 + e_col.astype(np.int64))
        for val in pairs:
            ti = int(val // 1_000_000)
            ei = int(val % 1_000_000)
            book_dirty_by_tick.setdefault(ti, set()).add(event_ids[ei])
        del t_col, e_col, pairs
    del b5_meta

    disk_cache: DiskProbabilityCache | None = None
    if reuse_disk_cache:
        disk_cache = DiskProbabilityCache(model_rec, cache_dir=prob_cache_dir)
        disk_cache.load()

    base_prob_engine = build_prob_engine(model_rec)
    mos_provider = (
        MosProbabilityProvider(mos_model=mos_model, baseline_engine=base_prob_engine)
        if mos_model is not None
        else None
    )

    event_tz_by_id = {eid: get_zoneinfo(tz_name) for eid, tz_name in event_tz_name_by_id.items()}
    close_by_event = {e.event_id: settlement_close_utc(e) for e in events_sorted}
    events_by_icao: dict[str, list[str]] = {}
    station_by_icao: dict[str, Any] = {}
    for ev in events_sorted:
        icao_up = ev.station.icao.strip().upper()
        events_by_icao.setdefault(icao_up, []).append(ev.event_id)
        station_by_icao[icao_up] = ev.station

    latest_ensembles: dict[str, EnsembleSnapshot] = {}
    latest_ensembles_by_station: dict[str, EnsembleSnapshot] = {}
    ens_history_by_station: dict[str, list[EnsembleSnapshot]] = {}
    metars_by_station: dict[str, list[MetarObservation]] = {}
    metar_history_by_station: dict[str, list[MetarObservation]] = {}

    for pe in prior_ensembles_sorted:
        if ensure_utc(pe.ingested_at_utc) > start_utc:
            continue
        icao_pe = pe.station_icao.strip().upper()
        ens_history_by_station.setdefault(icao_pe, []).append(pe)
        if pe.event_id:
            latest_ensembles[pe.event_id] = pe
        latest_ensembles_by_station[icao_pe] = pe

    seed_cutoff_utc = start_utc - timedelta(hours=48)
    seen_live_metar_keys: set[tuple[str, datetime, str]] = set()
    for pm in prior_metars_sorted:
        if metar_available_at_utc(pm) > start_utc:
            continue
        icao_pm = pm.station_icao.strip().upper()
        metar_history_by_station.setdefault(icao_pm, []).append(pm)
        if metar_available_at_utc(pm) >= seed_cutoff_utc:
            mk = (icao_pm, ensure_utc(pm.observed_at_utc), pm.raw_report)
            if mk not in seen_live_metar_keys:
                seen_live_metar_keys.add(mk)
                metars_by_station.setdefault(icao_pm, []).append(pm)

    ens_cover_cache: dict[tuple[int, Any, str], bool] = {}
    rolling_bias_cache: dict[tuple[str, Any, Any, Any], list[DailyBiasObservation]] = {}
    global_bias_tuple_cache: dict[tuple[str, Any, tuple[Any, ...]], tuple[DailyBiasObservation, ...]] = {}
    station_items_sorted = tuple(sorted(station_by_icao.items()))
    station_tzs_sorted = tuple(get_zoneinfo(st.timezone) for _, st in station_items_sorted)
    last_prob_input_stamp: dict[str, tuple[datetime | None, int, Any]] = {}
    checked_close_events: set[str] = set()
    probs_out: dict[ProbTupleKey, EventProbabilitySnapshot] = {}
    wn3_ready_by_key: dict[ProbTupleKey, bool] = {}
    cache_hits = 0
    computed_cnt = 0

    clock = VirtualClock(ticks[0] if ticks else start_utc)
    ens_idx = 0
    metar_idx = 0
    total_ticks = len(ticks)
    log_step = max(1, total_ticks // 10) if total_ticks > 0 else 1

    for tick_pos, tick_time in enumerate(ticks):
        clock.set(tick_time)
        dirty_events = set(book_dirty_by_tick.get(tick_pos, ()))

        while ens_idx < len(ensembles_sorted) and ensure_utc(ensembles_sorted[ens_idx].ingested_at_utc) < tick_time:
            e = ensembles_sorted[ens_idx]
            assert_before_decision(e.ingested_at_utc, tick_time, label="ensemble")
            latest_ensembles[e.event_id] = e
            icao_up = e.station_icao.upper()
            latest_ensembles_by_station[icao_up] = e
            ens_history_by_station.setdefault(icao_up, []).append(e)
            dirty_events.add(e.event_id)
            for ev_id in events_by_icao.get(icao_up, ()):
                dirty_events.add(ev_id)
            ens_idx += 1

        while metar_idx < len(metars_sorted) and metar_available_at_utc(metars_sorted[metar_idx]) < tick_time:
            m = metars_sorted[metar_idx]
            assert_before_decision(m.ingested_at_utc, tick_time, label="metar_ingested")
            if strict_temporal:
                assert_before_decision(m.observed_at_utc, tick_time, label="metar_observed")
            icao_m = m.station_icao.upper()
            mk = (icao_m, ensure_utc(m.observed_at_utc), m.raw_report)
            if mk not in seen_live_metar_keys:
                seen_live_metar_keys.add(mk)
                metars_by_station.setdefault(icao_m, []).append(m)
                metar_history_by_station.setdefault(icao_m, []).append(m)
            for ev_id in events_by_icao.get(icao_m, ()):
                dirty_events.add(ev_id)
            metar_idx += 1

        for ev in events_sorted:
            if ev.event_id not in checked_close_events and tick_time >= close_by_event[ev.event_id]:
                checked_close_events.add(ev.event_id)
                dirty_events.add(ev.event_id)

        for event in events_sorted:
            if event.event_id not in dirty_events:
                continue
            ev_tz = event_tz_by_id[event.event_id]
            icao_ev = event.station.icao.upper()
            ens = select_freshest_ensemble(
                event,
                latest_ensembles.get(event.event_id),
                latest_ensembles_by_station.get(icao_ev),
                ev_tz,
                cover_cache=ens_cover_cache,
            )
            if ens is None:
                continue
            station_metars = [
                m
                for m in metars_by_station.get(icao_ev, ())
                if ensure_utc(m.observed_at_utc) < tick_time
            ]
            ens_ts = ensure_utc(ens.ingested_at_utc)
            tick_local_day = tick_time.astimezone(ev_tz).date()
            prob_key = (ens_ts, len(station_metars), tick_local_day)
            if last_prob_input_stamp.get(event.event_id) == prob_key:
                continue
            last_prob_input_stamp[event.event_id] = prob_key

            tup_key: ProbTupleKey = (
                event.event_id,
                ens_ts.isoformat(),
                len(station_metars),
                tick_local_day.isoformat(),
            )
            if tup_key in probs_out:
                continue

            shared_key = (model_rec.model_version, event.event_id, *prob_key)
            if disk_cache is not None and shared_key in disk_cache:
                probs_out[tup_key] = disk_cache[shared_key]
                if base_prob_engine.enable_wn3_gee_overlay:
                    wn3_ready_by_key[tup_key] = (
                        extract_wn3_gee_extreme_c(
                            ens,
                            event.local_date,
                            event.station.timezone,
                            event.polarity,
                            decision_time_utc=tick_time,
                        )
                        is not None
                    )
                cache_hits += 1
                continue

            if recent_bias_by_station is not None:
                bias_obs: Sequence[DailyBiasObservation] = recent_bias_by_station.get(icao_ev, ())
                global_bias_obs = [
                    obs for obs_list in recent_bias_by_station.values() for obs in obs_list
                ]
            else:
                cache_key = (icao_ev, event.polarity.value, event.local_date, tick_local_day)
                if cache_key not in rolling_bias_cache:
                    rolling_bias_cache[cache_key] = build_daily_bias_observations_from_history(
                        station=event.station,
                        polarity=event.polarity,
                        remark_tenths_enabled=event.remark_tenths_enabled,
                        ensembles=ens_history_by_station.get(icao_ev, ()),
                        metars=metar_history_by_station.get(icao_ev, ()),
                        before_local_date=event.local_date,
                        window_days=base_prob_engine.bias_window_days,
                        decision_time_utc=tick_time,
                        use_regional_nwp_weights=base_prob_engine.use_regional_nwp_weights,
                        regional_nwp_weights=base_prob_engine.regional_nwp_weights,
                        use_shadow_phys_ai=base_prob_engine.use_shadow_phys_ai,
                        regional_family_weights=base_prob_engine.regional_family_weights,
                        shadow_model_weights=base_prob_engine.shadow_model_weights,
                        use_family_variance=base_prob_engine.use_family_variance,
                        regional_het_var=base_prob_engine.regional_het_var,
                        regional_family_het_var=base_prob_engine.regional_family_het_var,
                        select_freshest_premarket=base_prob_engine.use_freshest_premarket_bias,
                        enable_phase0_drop1_cleanup=base_prob_engine.enable_phase0_drop1_cleanup,
                        enable_ncep_aigefs025_slot=base_prob_engine.enable_ncep_aigefs025_slot,
                        include_taf_shadow_slot=base_prob_engine.enable_intl_taf_anchor,
                        include_wn3_gee_slot=base_prob_engine.enable_wn3_gee_overlay,
                    )
                bias_obs = rolling_bias_cache[cache_key]
                o_days_key = tuple(tick_time.astimezone(o_tz).date() for o_tz in station_tzs_sorted)
                gb_key = (event.polarity.value, event.local_date, o_days_key)
                global_bias_obs_cached = global_bias_tuple_cache.get(gb_key)
                if global_bias_obs_cached is None:
                    g_tmp: list[DailyBiasObservation] = []
                    seen_gk: set[tuple[str, Any]] = set()
                    for (other_icao, other_station), o_day in zip(station_items_sorted, o_days_key):
                        ok = (other_icao, event.polarity.value, event.local_date, o_day)
                        if ok not in rolling_bias_cache:
                            rolling_bias_cache[ok] = build_daily_bias_observations_from_history(
                                station=other_station,
                                polarity=event.polarity,
                                remark_tenths_enabled=event.remark_tenths_enabled,
                                ensembles=ens_history_by_station.get(other_icao, ()),
                                metars=metar_history_by_station.get(other_icao, ()),
                                before_local_date=event.local_date,
                                window_days=base_prob_engine.bias_window_days,
                                decision_time_utc=tick_time,
                                use_regional_nwp_weights=base_prob_engine.use_regional_nwp_weights,
                                regional_nwp_weights=base_prob_engine.regional_nwp_weights,
                                use_shadow_phys_ai=base_prob_engine.use_shadow_phys_ai,
                                regional_family_weights=base_prob_engine.regional_family_weights,
                                shadow_model_weights=base_prob_engine.shadow_model_weights,
                                use_family_variance=base_prob_engine.use_family_variance,
                                regional_het_var=base_prob_engine.regional_het_var,
                                regional_family_het_var=base_prob_engine.regional_family_het_var,
                                select_freshest_premarket=base_prob_engine.use_freshest_premarket_bias,
                                enable_phase0_drop1_cleanup=base_prob_engine.enable_phase0_drop1_cleanup,
                                enable_ncep_aigefs025_slot=base_prob_engine.enable_ncep_aigefs025_slot,
                                include_taf_shadow_slot=base_prob_engine.enable_intl_taf_anchor,
                                include_wn3_gee_slot=base_prob_engine.enable_wn3_gee_overlay,
                            )
                        for b_item in rolling_bias_cache[ok]:
                            gk = (other_icao, b_item.local_date)
                            if gk not in seen_gk:
                                seen_gk.add(gk)
                                g_tmp.append(b_item)
                    global_bias_obs_cached = tuple(g_tmp)
                    if len(global_bias_tuple_cache) >= 32:
                        global_bias_tuple_cache.clear()
                    global_bias_tuple_cache[gb_key] = global_bias_obs_cached
                global_bias_obs = global_bias_obs_cached

            try:
                if mos_provider is not None and mos_provider.is_station_covered(event.station.icao):
                    snap = mos_provider.compute_probabilities(
                        station=event.station,
                        event=event,
                        ensemble=ens,
                        recent_bias_obs=bias_obs,
                        intraday_metars=station_metars,
                        clock=clock,
                        strict_temporal=strict_temporal,
                    )
                    if snap.model_version != model_rec.model_version:
                        snap = snap.model_copy(
                            update={
                                "model_version": model_rec.model_version,
                                "buckets": [
                                    b.model_copy(update={"model_version": model_rec.model_version})
                                    for b in snap.buckets
                                ],
                            }
                        )
                else:
                    snap = base_prob_engine.compute_probabilities(
                        station=event.station,
                        event=event,
                        ensemble=ens,
                        recent_bias_obs=bias_obs,
                        intraday_metars=station_metars,
                        clock=clock,
                        model_version=model_rec.model_version,
                        strict_temporal=strict_temporal,
                        global_bias_obs=global_bias_obs,
                    )
            except TemporalIntegrityError:
                raise
            except (ValueError, ZoneInfoNotFoundError):
                continue

            probs_out[tup_key] = snap
            if base_prob_engine.enable_wn3_gee_overlay:
                wn3_ready_by_key[tup_key] = (
                    extract_wn3_gee_extreme_c(
                        ens,
                        event.local_date,
                        event.station.timezone,
                        event.polarity,
                        decision_time_utc=tick_time,
                    )
                    is not None
                )
            computed_cnt += 1
            if disk_cache is not None:
                disk_cache[shared_key] = snap

        if progress_fn is not None and ((tick_pos + 1) % log_step == 0 or tick_pos + 1 == total_ticks):
            progress_fn(
                f"  probs {model_rec.model_version}: tick {tick_pos + 1}/{total_ticks} | "
                f"keys={len(probs_out)} (hits={cache_hits}, computed={computed_cnt})"
            )

    if disk_cache is not None:
        if flush_disk_cache:
            disk_cache.flush()
        del disk_cache

    out_path = probs_bundle_path(bdir, model_rec.model_version)
    tmp_path = out_path.with_suffix(f".tmp.{os.getpid()}.gz")
    payload = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "model_version": model_rec.model_version,
        "model_config_hash": model_config_sha256(model_rec),
        "prob_cache_fingerprint": model_config_fingerprint(model_rec),
        "key_count": len(probs_out),
        "prior_ensembles_lite": [
            EnsembleLite.from_snapshot(pe)
            for pe in prior_ensembles_sorted
            if ensure_utc(pe.ingested_at_utc) <= start_utc
        ],
        "probs": probs_out,
        "wn3_ready_by_key": wn3_ready_by_key if base_prob_engine.enable_wn3_gee_overlay else None,
    }
    try:
        with gzip.open(tmp_path, "wb", compresslevel=3) as fh:
            pickle.dump(payload, fh, protocol=5)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    manifest_path = bdir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        models_list = list(manifest.get("models", []))
        if model_rec.model_version not in models_list:
            models_list.append(model_rec.model_version)
            manifest["models"] = models_list
        _write_json_atomic(manifest_path, manifest)

    return {
        "model_version": model_rec.model_version,
        "path": str(out_path),
        "keys": len(probs_out),
        "cache_hits": cache_hits,
        "computed": computed_cnt,
        "model_config_hash": payload["model_config_hash"],
    }


def bake_replay_bundle(
    *,
    output_dir: Path | str,
    events: Sequence[WeatherEvent],
    ensembles: Sequence[EnsembleSnapshot],
    metars: Sequence[MetarObservation],
    dataset_start_utc: datetime,
    dataset_end_utc: datetime,
    prior_ensembles: Sequence[EnsembleSnapshot] = (),
    prior_metars: Sequence[MetarObservation] = (),
    archive_store: ParquetArchiveStore | None = None,
    book_scan: OrderBookMetadataScan | None = None,
    books: Sequence[OrderBookSnapshot] | None = None,
    decision_times: Sequence[datetime] | None = None,
    tick_step_seconds: int = 300,
    subbar_mode: Literal["extremes", "all"] = "extremes",
    models: Sequence[tuple[ModelVersionRecord, QuantileMosModel | None]] = (),
    recent_bias_by_station: Mapping[str, Sequence[DailyBiasObservation]] | None = None,
    strict_temporal: bool = True,
    prob_cache_dir: Path | str = DEFAULT_PROB_CACHE_DIR,
    flush_disk_cache: bool = True,
    reuse_disk_cache: bool = True,
    max_ticks_per_chunk: int = 180,
    progress_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Bake a reusable, compact 5m Replay Bundle (market layer + optional model prob layers)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_utc = ensure_utc(dataset_start_utc)
    end_utc = ensure_utc(dataset_end_utc)

    events_sorted = sorted(events, key=lambda e: e.event_id)
    event_ids_set = {e.event_id for e in events_sorted}
    ensembles_sorted = sorted(
        ensembles,
        key=lambda e: (ensure_utc(e.ingested_at_utc), e.event_id),
    )
    metars_sorted = sorted(
        metars,
        key=lambda m: (
            metar_available_at_utc(m),
            ensure_utc(m.ingested_at_utc),
            ensure_utc(m.observed_at_utc),
            m.station_icao,
            m.raw_report,
        ),
    )
    prior_ensembles_sorted = sorted(
        (pe for pe in prior_ensembles if ensure_utc(pe.ingested_at_utc) <= start_utc),
        key=lambda e: (ensure_utc(e.ingested_at_utc), e.event_id),
    )
    prior_metars_sorted = sorted(
        (pm for pm in prior_metars if metar_available_at_utc(pm) <= start_utc),
        key=metar_available_at_utc,
    )

    use_archive = archive_store is not None and book_scan is not None
    books_sorted: list[OrderBookSnapshot] = []
    if not use_archive:
        books_sorted = sorted(
            books or (),
            key=lambda b: (ensure_utc(b.ingested_at_utc), b.event_id, b.bucket_id, b.token_id),
        )

    if decision_times is not None:
        ticks = sorted(ensure_utc(t) for t in decision_times)
    else:
        raw_stamps: set[datetime] = set()
        if use_archive:
            assert book_scan is not None
            for ts in book_scan.unique_timestamps:
                raw_stamps.add(ensure_utc(ts) + timedelta(milliseconds=1))
        else:
            for b in books_sorted:
                raw_stamps.add(ensure_utc(b.ingested_at_utc) + timedelta(milliseconds=1))
        for e in ensembles_sorted:
            raw_stamps.add(ensure_utc(e.ingested_at_utc) + timedelta(milliseconds=1))
        for m in metars_sorted:
            raw_stamps.add(metar_available_at_utc(m) + timedelta(milliseconds=1))
        ticks = coalesce_replay_ticks(
            raw_stamps,
            max_uncoalesced=0,
            min_step=timedelta(seconds=max(1, int(tick_step_seconds))),
        )

    books_5m_path = out_dir / "books_5m.parquet"
    books_subbar_path = out_dir / "books_subbar.parquet"
    if use_archive:
        assert book_scan is not None
        event_id_list, bucket_id_list, token_id_list, rows_5m, rows_sub = _extract_bundle_book_layers_from_archive(
            book_scan=book_scan,
            ticks=ticks,
            event_ids_set=event_ids_set,
            start_utc=start_utc,
            end_utc=end_utc,
            books_5m_path=books_5m_path,
            books_subbar_path=books_subbar_path,
            subbar_mode=subbar_mode,
            max_ticks_per_chunk=max_ticks_per_chunk,
        )
        scan_row_count = book_scan.row_count
        scan_sha256 = book_scan.book_stamps_sha256
        scan_max_ts = book_scan.max_ingested_at_utc
    else:
        event_id_list, bucket_id_list, token_id_list, rows_5m, rows_sub = _extract_bundle_book_layers_from_list(
            books_sorted=books_sorted,
            ticks=ticks,
            event_ids_set=event_ids_set,
            books_5m_path=books_5m_path,
            books_subbar_path=books_subbar_path,
            subbar_mode=subbar_mode,
        )
        scan_row_count, scan_sha256, scan_max_ts = _compute_book_stamp_hash_from_list(books_sorted)

    seen_settle_keys: set[tuple[str, datetime, str]] = set()
    all_metars_for_settlement: list[MetarObservation] = []
    for sm in (*prior_metars_sorted, *metars_sorted):
        mk = (sm.station_icao.strip().upper(), ensure_utc(sm.observed_at_utc), sm.raw_report)
        if mk not in seen_settle_keys:
            seen_settle_keys.add(mk)
            all_metars_for_settlement.append(sm)
    all_metars_for_settlement.sort(key=metar_available_at_utc)
    settlement_metars_by_icao = group_routine_metars_by_station(all_metars_for_settlement)
    metars_sorted_by_icao = group_routine_metars_by_station(metars_sorted)
    event_tz_name_by_id = {ev.event_id: ev.station.timezone for ev in events_sorted}

    # Store ONLY lightweight ensemble headers in market_meta.pkl (~3 MB vs ~885 MB!)
    ensembles_lite = [EnsembleLite.from_snapshot(e) for e in ensembles_sorted]
    prior_ensembles_lite = [EnsembleLite.from_snapshot(pe) for pe in prior_ensembles_sorted]

    meta_payload = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "ticks": ticks,
        "events_sorted": events_sorted,
        "event_ids": event_id_list,
        "bucket_ids": bucket_id_list,
        "token_ids": token_id_list,
        "ensembles_lite": ensembles_lite,
        "prior_ensembles_lite": prior_ensembles_lite,
        "metars_sorted": metars_sorted,
        "prior_metars_sorted": prior_metars_sorted,
        "settlement_metars_by_icao": settlement_metars_by_icao,
        "metars_sorted_by_icao": metars_sorted_by_icao,
        "event_tz_name_by_id": event_tz_name_by_id,
        "book_scan_row_count": scan_row_count,
        "book_stamps_sha256": scan_sha256,
        "max_book_ingested_at_utc": scan_max_ts,
        "subbar_mode": subbar_mode,
        "tick_step_seconds": int(tick_step_seconds),
    }
    tmp_meta = out_dir / f"market_meta.tmp.{os.getpid()}.pkl"
    with open(tmp_meta, "wb") as fh:
        pickle.dump(meta_payload, fh, protocol=5)
    os.replace(tmp_meta, out_dir / "market_meta.pkl")
    del meta_payload, ensembles_lite, prior_ensembles_lite

    manifest: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "bundle_name": out_dir.name,
        "start_utc": start_utc.isoformat(),
        "end_utc": end_utc.isoformat(),
        "tick_step_seconds": int(tick_step_seconds),
        "subbar_mode": subbar_mode,
        "tick_count": len(ticks),
        "event_count": len(events_sorted),
        "bucket_count": len(bucket_id_list),
        "token_count": len(token_id_list),
        "books_5m_rows": rows_5m,
        "books_subbar_rows": rows_sub,
        "book_scan_row_count": scan_row_count,
        "book_stamps_sha256": scan_sha256,
        "ensemble_count": len(ensembles_sorted),
        "metar_count": len(metars_sorted),
        "prior_ensemble_count": len(prior_ensembles_sorted),
        "prior_metar_count": len(prior_metars_sorted),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": [],
    }
    _write_json_atomic(out_dir / "manifest.json", manifest)
    if progress_fn is not None:
        progress_fn(f"  market layer baked: ticks={len(ticks)} | 5m={rows_5m} | sub_only={rows_sub}")

    model_reports: list[dict[str, Any]] = []
    for model_rec, mos_model in models:
        rep = bake_bundle_probs(
            out_dir,
            model_rec,
            mos_model=mos_model,
            ensembles_override=ensembles_sorted,
            prior_ensembles_override=prior_ensembles_sorted,
            recent_bias_by_station=recent_bias_by_station,
            strict_temporal=strict_temporal,
            prob_cache_dir=prob_cache_dir,
            flush_disk_cache=flush_disk_cache,
            reuse_disk_cache=reuse_disk_cache,
            progress_fn=progress_fn,
        )
        model_reports.append(rep)
        gc.collect()
        pa.default_memory_pool().release_unused()

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["model_reports"] = model_reports
    return manifest


def load_replay_bundle(bundle_dir: Path | str, *, load_subbar: bool = True) -> ReplayBundle:
    """Load compact market metadata and Arrow/NumPy orderbook layers of a baked bundle."""
    bdir = Path(bundle_dir)
    manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    if int(manifest.get("schema_version", 0)) != BUNDLE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported replay bundle schema_version={manifest.get('schema_version')!r} "
            f"(expected {BUNDLE_SCHEMA_VERSION})"
        )
    with open(bdir / "market_meta.pkl", "rb") as fh:
        meta = pickle.load(fh)

    ticks: list[datetime] = meta["ticks"]
    num_ticks = len(ticks)
    t_5m = pq.read_table(bdir / "books_5m.parquet")
    books_5m = _BookColumns.from_table(t_5m, num_ticks)
    del t_5m

    if load_subbar:
        t_sub = pq.read_table(bdir / "books_subbar.parquet")
        books_subbar = _BookColumns.from_table(t_sub, num_ticks)
        del t_sub
    else:
        books_subbar = _BookColumns.from_table(pa.Table.from_pylist([], schema=_BOOK_PARQUET_SCHEMA), num_ticks)
    pa.default_memory_pool().release_unused()

    event_ids: list[str] = meta["event_ids"]
    bucket_ids: list[str] = meta["bucket_ids"]
    event_tz_by_id = {eid: get_zoneinfo(tz_name) for eid, tz_name in meta["event_tz_name_by_id"].items()}

    return ReplayBundle(
        bundle_dir=bdir,
        manifest=manifest,
        start_utc=ensure_utc(meta["start_utc"]),
        end_utc=ensure_utc(meta["end_utc"]),
        ticks=ticks,
        events_sorted=meta["events_sorted"],
        event_ids=event_ids,
        bucket_ids=bucket_ids,
        token_ids=meta["token_ids"],
        event_idx_by_id={eid: i for i, eid in enumerate(event_ids)},
        bucket_idx_by_id={bid: i for i, bid in enumerate(bucket_ids)},
        ensembles_lite=meta["ensembles_lite"],
        prior_ensembles_lite=meta["prior_ensembles_lite"],
        metars_sorted=meta["metars_sorted"],
        prior_metars_sorted=meta["prior_metars_sorted"],
        settlement_metars_by_icao=meta["settlement_metars_by_icao"],
        metars_sorted_by_icao=meta["metars_sorted_by_icao"],
        event_tz_by_id=event_tz_by_id,
        book_scan_row_count=int(meta["book_scan_row_count"]),
        book_stamps_sha256=str(meta["book_stamps_sha256"]),
        max_book_ingested_at_utc=meta.get("max_book_ingested_at_utc"),
        subbar_mode=meta.get("subbar_mode", "extremes"),
        books_5m=books_5m,
        books_subbar=books_subbar,
    )


class BakedProbs(dict):  # type: ignore[type-arg]
    """Baked probability mapping carrying the model-specific prior ensemble headers."""

    prior_ensembles_lite: list[EnsembleLite] | None = None
    wn3_ready_by_key: dict[ProbTupleKey, bool] | None = None


def attach_prior_ensembles_to_probs(
    bundle_dir: Path | str,
    model_rec: ModelVersionRecord,
    archive_store: ParquetArchiveStore,
) -> int:
    """Back-fill model-specific prior ensemble headers into an already baked probs file."""
    bdir = Path(bundle_dir)
    path = probs_bundle_path(bdir, model_rec.model_version)
    with open(bdir / "market_meta.pkl", "rb") as fh:
        meta = pickle.load(fh)
    start_utc = ensure_utc(meta["start_utc"])
    _, prior = _load_ensembles_for_bundle_window(
        archive_store, meta["events_sorted"], model_rec, start_utc, ensure_utc(meta["end_utc"])
    )
    with gzip.open(path, "rb") as fh:
        payload = pickle.load(fh)
    payload["prior_ensembles_lite"] = [
        EnsembleLite.from_snapshot(pe) for pe in prior if ensure_utc(pe.ingested_at_utc) <= start_utc
    ]
    tmp = path.with_suffix(f".tmp.{os.getpid()}.gz")
    with gzip.open(tmp, "wb", compresslevel=3) as fh:
        pickle.dump(payload, fh, protocol=5)
    os.replace(tmp, path)
    return len(payload["prior_ensembles_lite"])


def load_bundle_probs(
    bundle_dir: Path | str,
    model_rec: ModelVersionRecord,
    *,
    verify_config_hash: bool = True,
) -> dict[ProbTupleKey, EventProbabilitySnapshot]:
    """Load baked probabilities for *model_rec*, verifying config SHA-256 to reject stale caches."""
    path = probs_bundle_path(bundle_dir, model_rec.model_version)
    if not path.exists():
        raise FileNotFoundError(f"Baked probabilities not found for {model_rec.model_version!r}: {path}")
    with gzip.open(path, "rb") as fh:
        payload = pickle.load(fh)
    if verify_config_hash:
        expected_hash = model_config_sha256(model_rec)
        actual_hash = str(payload.get("model_config_hash", ""))
        if actual_hash != expected_hash:
            raise ValueError(
                f"Stale probability bundle for {model_rec.model_version!r}: "
                f"bundle hash {actual_hash[:12]} != model config hash {expected_hash[:12]}. "
                f"Re-bake with --add-model {model_rec.model_version}."
            )
    probs = BakedProbs(payload["probs"])
    probs.prior_ensembles_lite = payload.get("prior_ensembles_lite")
    probs.wn3_ready_by_key = payload.get("wn3_ready_by_key")
    return probs


async def run_replay_on_bundle(
    *,
    bundle: ReplayBundle,
    model_rec: ModelVersionRecord,
    strategy_rec: StrategyVersionRecord,
    probs: Mapping[ProbTupleKey, EventProbabilitySnapshot],
    mos_model: QuantileMosModel | None = None,
    strict_temporal: bool = True,
    record_audit: bool = False,
    eval_premarket_forecasts: bool = False,
    progress_cb: ReplayProgressCallback | None = None,
    wn3_ready_fn: Callable[[WeatherEvent, datetime], bool] | None = None,
) -> ExperimentReplayResult:
    """Run a fast deterministic 5m Experiment Replay over a loaded ReplayBundle."""
    start_utc = bundle.start_utc
    end_utc = bundle.end_utc
    ticks = bundle.ticks
    events_sorted = bundle.events_sorted
    ensembles_lite = bundle.ensembles_lite
    metars_sorted = bundle.metars_sorted
    event_ids = bundle.event_ids
    bucket_ids = bundle.bucket_ids
    token_ids = bundle.token_ids
    event_idx_by_id = bundle.event_idx_by_id
    bucket_idx_by_id = bundle.bucket_idx_by_id
    event_tz_by_id = bundle.event_tz_by_id
    settlement_metars_by_icao = bundle.settlement_metars_by_icao
    metars_sorted_by_icao = bundle.metars_sorted_by_icao
    bids_cache = bundle._bids_cache
    asks_cache = bundle._asks_cache
    b5 = bundle.books_5m
    bsub = bundle.books_subbar

    if len(bids_cache) > 60_000:
        bids_cache.clear()
    if len(asks_cache) > 60_000:
        asks_cache.clear()

    run_id = deterministic_run_id(
        model_version=model_rec.model_version,
        strategy_version=strategy_rec.strategy_version,
        dataset_start_utc=start_utc,
        dataset_end_utc=end_utc,
        events=events_sorted,
        books=(),
        ensembles=ensembles_lite,  # type: ignore[arg-type]
        metars=metars_sorted,
        book_count=bundle.book_scan_row_count,
        book_stamps_sha256=bundle.book_stamps_sha256,
        replay_mode="fast",
    )

    clock = VirtualClock(ticks[0] if ticks else start_utc)
    store = InMemoryReplayStore(record_audit=record_audit)
    strat_params = StrategyParams.from_manifest(strategy_rec)
    executor = PaperExecutor(
        db=None,  # type: ignore[arg-type]
        clock=clock,
        store=store,  # type: ignore[arg-type]
        strict_maker_fills=strat_params.strict_maker_fills,
        stale_feed_seconds=(
            float(strategy_rec.stale_feed_seconds)
            if strat_params.enforce_fresh_executor_books
            else None
        ),
    )
    engine = StrategyEngine(
        db=None,  # type: ignore[arg-type]
        executor=executor,
        clock=clock,
        manifest=strategy_rec,
        store=store,  # type: ignore[arg-type]
    )
    await engine.initialize()

    all_metars_for_settlement: list[MetarObservation] = []
    seen_settle_keys: set[tuple[str, datetime, str]] = set()
    for sm in (*bundle.prior_metars_sorted, *metars_sorted):
        mk = (sm.station_icao.strip().upper(), ensure_utc(sm.observed_at_utc), sm.raw_report)
        if mk not in seen_settle_keys:
            seen_settle_keys.add(mk)
            all_metars_for_settlement.append(sm)
    all_metars_for_settlement.sort(key=metar_available_at_utc)

    latest_books: dict[str, dict[str, OrderBookSnapshot]] = {}
    latest_ensembles: dict[str, EnsembleLite] = {}
    latest_ensembles_by_station: dict[str, EnsembleLite] = {}
    metars_by_station: dict[str, list[MetarObservation]] = {}
    latest_routine_by_station: dict[str, MetarObservation | None] = {}
    metar_obs_utc_by_station: dict[str, list[datetime]] = {}
    local_day_metar_counts: dict[tuple[str, Any], int] = {}

    def _record_station_metar_caches(icao_key: str, m: MetarObservation) -> None:
        obs_u = ensure_utc(m.observed_at_utc)
        metars_by_station.setdefault(icao_key, []).append(m)
        insort(metar_obs_utc_by_station.setdefault(icao_key, []), obs_u)
        if _is_routine_metar(m):
            latest_routine_by_station[icao_key] = m

    # Prior ensembles depend on the model config (e.g. use_freshest_premarket_bias), so the
    # prior set baked next to the probabilities takes precedence over the market-layer one.
    prior_lite = getattr(probs, "prior_ensembles_lite", None) or bundle.prior_ensembles_lite
    for pe in prior_lite:
        if pe.ingested_at_utc > start_utc:
            continue
        icao_pe = pe.station_icao.strip().upper()
        if pe.event_id:
            latest_ensembles[pe.event_id] = pe
        latest_ensembles_by_station[icao_pe] = pe

    seed_cutoff_utc = start_utc - timedelta(hours=48)
    seen_live_metar_keys: set[tuple[str, datetime, str]] = set()
    for pm in bundle.prior_metars_sorted:
        if metar_available_at_utc(pm) > start_utc:
            continue
        if metar_available_at_utc(pm) >= seed_cutoff_utc:
            icao_pm = pm.station_icao.strip().upper()
            mk = (icao_pm, ensure_utc(pm.observed_at_utc), pm.raw_report)
            if mk not in seen_live_metar_keys:
                seen_live_metar_keys.add(mk)
                _record_station_metar_caches(icao_pm, pm)

    events_by_icao: dict[str, list[WeatherEvent]] = {}
    for ev in events_sorted:
        events_by_icao.setdefault(ev.station.icao.upper(), []).append(ev)
    for ev in events_sorted:
        icao_ev = ev.station.icao.upper()
        ev_tz = event_tz_by_id[ev.event_id]
        cnt = 0
        for m in metars_by_station.get(icao_ev, ()):
            if _is_routine_metar(m) and ensure_utc(m.observed_at_utc).astimezone(ev_tz).date() == ev.local_date:
                cnt += 1
        local_day_metar_counts[(ev.event_id, ev.local_date)] = cnt

    event_by_id = {ev.event_id: ev for ev in events_sorted}
    event_by_idx: list[WeatherEvent | None] = [event_by_id.get(eid) for eid in event_ids]
    bucket_meta_by_eb: dict[tuple[str, str], Any] = {}
    for ev in events_sorted:
        for bk in ev.buckets:
            bucket_meta_by_eb[(ev.event_id, bk.bucket_id)] = bk

    ens_cover_cache: dict[tuple[int, Any, str], bool] = {}
    latest_probs: dict[str, EventProbabilitySnapshot] = {}
    wn3_overlay_enabled = bool((model_rec.config_json or {}).get("enable_wn3_gee_overlay", False))
    probs_wn3_map: Mapping[ProbTupleKey, bool] | None = getattr(probs, "wn3_ready_by_key", None)
    latest_wn3_ready: dict[str, bool] = {}
    last_prob_input_stamp: dict[str, tuple[datetime | None, int, Any]] = {}
    premarket_eval: dict[str, ForecastEvalObservation] = {}
    premarket_model_only: dict[str, ForecastEvalObservation] = {}
    decision_entry_evals: list[ForecastEvalObservation] = []
    seen_entry_order_ids: set[str] = set()
    decision_order_evals: list[ForecastEvalObservation] = []

    equity_curve: list[ReplayEquityPoint] = [
        ReplayEquityPoint(
            timestamp_utc=ticks[0] if ticks else start_utc,
            equity_usd=strategy_rec.reference_bankroll,
            realized_pnl_usd=0.0,
            unrealized_pnl_usd=0.0,
        )
    ]
    peak_equity = strategy_rec.reference_bankroll
    max_drawdown = 0.0
    close_by_event = {e.event_id: settlement_close_utc(e) for e in events_sorted}
    checked_close_events: set[str] = set()
    total_ticks = len(ticks)
    progress_step = max(1, total_ticks // 25) if total_ticks > 0 else 1

    resting_by_eb_idx: dict[tuple[int, int], list[Any]] = {}
    resting_event_ids: set[str] = set()

    def _sync_resting_event_sync(ev_id: str) -> None:
        ev_i = event_idx_by_id.get(ev_id)
        if ev_i is not None:
            for k in [k for k in resting_by_eb_idx if k[0] == ev_i]:
                del resting_by_eb_idx[k]
        grouped = store.resting_bucket_keys_for_event(ev_id)
        if grouped:
            resting_event_ids.add(ev_id)
            if ev_i is not None:
                for bk_id, ord_list in grouped.items():
                    bk_i = bucket_idx_by_id.get(bk_id)
                    if bk_i is not None:
                        resting_by_eb_idx[(ev_i, bk_i)] = ord_list
        else:
            resting_event_ids.discard(ev_id)

    ens_idx = 0
    metar_idx = 0
    b5_t_off = b5.tick_offsets
    bsub_t_off = bsub.tick_offsets
    bsub_ev_arr = bsub.event_idx
    bsub_bk_arr = bsub.bucket_idx
    bsub_tk_arr = bsub.token_idx
    bsub_ns_arr = bsub.ingested_ts_ns
    bsub_bb = bsub.best_bid
    bsub_ba = bsub.best_ask

    b5_ev_arr = b5.event_idx
    b5_bk_arr = b5.bucket_idx
    b5_tk_arr = b5.token_idx
    b5_ns_arr = b5.ingested_ts_ns
    b5_bb = b5.best_bid
    b5_ba = b5.best_ask
    b5_mp = b5.midpoint
    b5_sp = b5.spread
    b5_ts = b5.tick_size
    b5_st = b5.is_stale
    b5_bj_arr = b5.bids_json_arr
    b5_aj_arr = b5.asks_json_arr

    async def _handle_crossing_book(
        b: OrderBookSnapshot,
        ev_i: int,
        resting_sub: list[Any],
        tick_time: datetime,
    ) -> None:
        ev_sub = event_by_idx[ev_i]
        b_time = ensure_utc(b.ingested_at_utc) + timedelta(milliseconds=1)
        if ev_sub is None or b_time > tick_time:
            return
        executor.register_event(ev_sub)
        clock.set(b_time)
        b_meta = bucket_meta_by_eb.get((b.event_id, b.bucket_id))
        for r_ord in list(resting_sub):
            max_age = strat_params.max_order_age_minutes
            if (
                max_age is not None
                and (b_time - ensure_utc(r_ord.created_at_utc)).total_seconds()
                > max_age * 60.0 + _EPS
            ):
                await executor.cancel_order(r_ord.order_id)
                continue
            if r_ord.side == "BUY":
                eff_b = (
                    derive_no_book(b, no_token_id=b_meta.no_token_id if b_meta else None)
                    if r_ord.outcome_side == "NO"
                    else b
                )
                crash_thr = strat_params.crash_cancel_ask_threshold
                drop_ratio = strat_params.crash_cancel_drop_ratio
                if eff_b.best_ask is not None and (
                    (r_ord.limit_price >= 0.06 - _EPS and eff_b.best_ask <= crash_thr + _EPS)
                    or (drop_ratio is not None and eff_b.best_ask <= r_ord.limit_price * drop_ratio + _EPS)
                ):
                    await executor.cancel_order(r_ord.order_id)
        sub_fills = await executor.on_book(b)
        _sync_resting_event_sync(b.event_id)
        sub_buys = [sf for sf in sub_fills if sf.side == "BUY"]
        if sub_buys:
            ev_prob_sub = latest_probs.get(b.event_id)
            if ev_prob_sub is not None:
                ev_tz_s = event_tz_by_id[b.event_id]
                icao_s = ev_sub.station.icao.upper()
                loc_mets = sum(
                    1
                    for m in metars_by_station.get(icao_s, ())
                    if _is_routine_metar(m)
                    and ensure_utc(m.observed_at_utc) < b_time
                    and ensure_utc(m.observed_at_utc).astimezone(ev_tz_s).date() == ev_sub.local_date
                )
                snap_books = dict(latest_books.get(b.event_id, {}))
                for sf in sub_buys:
                    if sf.order_id not in seen_entry_order_ids:
                        seen_entry_order_ids.add(sf.order_id)
                        decision_entry_evals.append(
                            ForecastEvalObservation(
                                event=ev_sub,
                                prob_snapshot=ev_prob_sub,
                                books=snap_books,
                                captured_at_utc=b_time,
                                metar_count_local_day=loc_mets,
                            )
                        )

    def _is_crossed(
        resting_sub: list[Any],
        tk_id: str,
        bb_f: float,
        ba_f: float,
    ) -> bool:
        has_bb = not math.isnan(bb_f)
        has_ba = not math.isnan(ba_f)
        for r_ord in resting_sub:
            if r_ord.side == "BUY":
                if r_ord.outcome_side == "NO" and tk_id != r_ord.token_id:
                    eff_ask = round(1.0 - bb_f, 6) if has_bb else None
                else:
                    eff_ask = ba_f if has_ba else None
                if eff_ask is not None and eff_ask <= r_ord.limit_price + _EPS:
                    return True
            else:
                if r_ord.outcome_side == "NO" and tk_id != r_ord.token_id:
                    eff_bid = round(1.0 - ba_f, 6) if has_ba else None
                else:
                    eff_bid = bb_f if has_bb else None
                if eff_bid is not None and eff_bid >= r_ord.limit_price - _EPS:
                    return True
        return False

    for tick_idx_1, tick_time in enumerate(ticks, start=1):
        tick_pos = tick_idx_1 - 1
        clock.set(tick_time)
        dirty_events: set[str] = set()
        metar_arrived = False

        k0 = int(b5_t_off[tick_pos])
        k1 = int(b5_t_off[tick_pos + 1])

        # --- Sub-bar fast scan across disjoint bsub (non-final) + b5 (final) rows ---
        # Only runs when at least one resting order exists!
        if resting_by_eb_idx:
            s0 = int(bsub_t_off[tick_pos])
            s1 = int(bsub_t_off[tick_pos + 1])
            candidates: list[tuple[int, int, int, int, bool, int]] = []
            for r in range(s0, s1):
                ev_i = int(bsub_ev_arr[r])
                bk_i = int(bsub_bk_arr[r])
                if (ev_i, bk_i) in resting_by_eb_idx:
                    candidates.append((int(bsub_ns_arr[r]), ev_i, bk_i, int(bsub_tk_arr[r]), True, r))
            for r in range(k0, k1):
                ev_i = int(b5_ev_arr[r])
                bk_i = int(b5_bk_arr[r])
                if (ev_i, bk_i) in resting_by_eb_idx:
                    candidates.append((int(b5_ns_arr[r]), ev_i, bk_i, int(b5_tk_arr[r]), False, r))
            if candidates:
                candidates.sort(key=lambda c: (c[0], c[1], c[2], c[3]))
                last_non_cross: dict[tuple[int, int], tuple[bool, int]] = {}
                for _ns, ev_i, bk_i, tk_i, is_sub, row_i in candidates:
                    resting_sub = resting_by_eb_idx.get((ev_i, bk_i))
                    if not resting_sub:
                        continue
                    src = bsub if is_sub else b5
                    bb_f = float(bsub_bb[row_i]) if is_sub else float(b5_bb[row_i])
                    ba_f = float(bsub_ba[row_i]) if is_sub else float(b5_ba[row_i])
                    if not _is_crossed(resting_sub, token_ids[tk_i], bb_f, ba_f):
                        last_non_cross[(ev_i, bk_i)] = (is_sub, row_i)
                        continue
                    prev_entry = last_non_cross.pop((ev_i, bk_i), None)
                    if prev_entry is not None:
                        p_src = bsub if prev_entry[0] else b5
                        executor.observe_passive_book(
                            p_src.materialize(prev_entry[1], event_ids, bucket_ids, token_ids, bids_cache, asks_cache)
                        )
                    b = src.materialize(row_i, event_ids, bucket_ids, token_ids, bids_cache, asks_cache)
                    if strict_temporal:
                        assert_before_decision(b.ingested_at_utc, tick_time, label="orderbook")
                    latest_books.setdefault(b.event_id, {})[b.bucket_id] = b
                    dirty_events.add(b.event_id)
                    await _handle_crossing_book(b, ev_i, resting_sub, tick_time)
                for p_is_sub, p_row_i in last_non_cross.values():
                    p_src = bsub if p_is_sub else b5
                    executor.observe_passive_book(
                        p_src.materialize(p_row_i, event_ids, bucket_ids, token_ids, bids_cache, asks_cache)
                    )
            clock.set(tick_time)

        # --- Final 5m tick orderbook snapshots (slice from C++ Arrow arrays) ---
        if k1 > k0:
            cnt = k1 - k0
            bj_list = b5_bj_arr.slice(k0, cnt).to_pylist()
            aj_list = b5_aj_arr.slice(k0, cnt).to_pylist()
            for off in range(cnt):
                r = k0 + off
                ev_id = event_ids[int(b5_ev_arr[r])]
                bk_id = bucket_ids[int(b5_bk_arr[r])]
                tk_id = token_ids[int(b5_tk_arr[r])]
                bb_f = b5_bb[r]
                ba_f = b5_ba[r]
                mp_f = b5_mp[r]
                sp_f = b5_sp[r]
                ts_f = b5_ts[r]
                ing_dt = _ns_to_dt(int(b5_ns_arr[r]))
                if strict_temporal:
                    assert_before_decision(ing_dt, tick_time, label="orderbook")
                snap = _fast_snapshot(
                    {
                        "event_id": ev_id,
                        "bucket_id": bk_id,
                        "token_id": tk_id,
                        "bids": _parse_levels_cached(bj_list[off] or "[]", bids_cache),
                        "asks": _parse_levels_cached(aj_list[off] or "[]", asks_cache),
                        "best_bid": None if ((bb_f) != bb_f) else float(bb_f),
                        "best_ask": None if ((ba_f) != ba_f) else float(ba_f),
                        "midpoint": None if ((mp_f) != mp_f) else float(mp_f),
                        "spread": None if ((sp_f) != sp_f) else float(sp_f),
                        "tick_size": None if ((ts_f) != ts_f) else float(ts_f),
                        "ingested_at_utc": ing_dt,
                        "is_stale": bool(b5_st[r]),
                    }
                )
                latest_books.setdefault(ev_id, {})[bk_id] = snap
                dirty_events.add(ev_id)

        # --- Ensembles ---
        while ens_idx < len(ensembles_lite) and ensembles_lite[ens_idx].ingested_at_utc < tick_time:
            e = ensembles_lite[ens_idx]
            assert_before_decision(e.ingested_at_utc, tick_time, label="ensemble")
            latest_ensembles[e.event_id] = e
            icao_up = e.station_icao.upper()
            latest_ensembles_by_station[icao_up] = e
            dirty_events.add(e.event_id)
            for ev in events_by_icao.get(icao_up, ()):
                dirty_events.add(ev.event_id)
            ens_idx += 1

        # --- Routine METARs ---
        while metar_idx < len(metars_sorted) and metar_available_at_utc(metars_sorted[metar_idx]) < tick_time:
            m = metars_sorted[metar_idx]
            assert_before_decision(m.ingested_at_utc, tick_time, label="metar_ingested")
            if strict_temporal:
                assert_before_decision(m.observed_at_utc, tick_time, label="metar_observed")
            icao_m = m.station_icao.upper()
            obs_u = ensure_utc(m.observed_at_utc)
            mk = (icao_m, obs_u, m.raw_report)
            if mk not in seen_live_metar_keys:
                seen_live_metar_keys.add(mk)
                _record_station_metar_caches(icao_m, m)
                if _is_routine_metar(m):
                    for ev in events_by_icao.get(icao_m, ()):
                        ev_tz = event_tz_by_id[ev.event_id]
                        if obs_u.astimezone(ev_tz).date() == ev.local_date:
                            lk = (ev.event_id, ev.local_date)
                            local_day_metar_counts[lk] = local_day_metar_counts.get(lk, 0) + 1
            for ev in events_by_icao.get(icao_m, ()):
                dirty_events.add(ev.event_id)
            metar_arrived = True
            metar_idx += 1

        newly_expired = [
            ev
            for ev in events_sorted
            if ev.event_id not in checked_close_events and tick_time >= close_by_event[ev.event_id]
        ]
        for ev in newly_expired:
            checked_close_events.add(ev.event_id)
            dirty_events.add(ev.event_id)

        for event in events_sorted:
            if event.event_id not in dirty_events:
                continue
            ev_tz = event_tz_by_id[event.event_id]
            icao_ev = event.station.icao.upper()
            ens = select_freshest_ensemble(
                event,
                latest_ensembles.get(event.event_id),  # type: ignore[arg-type]
                latest_ensembles_by_station.get(icao_ev),  # type: ignore[arg-type]
                ev_tz,
                cover_cache=ens_cover_cache,
            )
            if ens is None:
                continue

            obs_list = metar_obs_utc_by_station.get(icao_ev)
            station_metar_cnt = bisect_right(obs_list, tick_time - timedelta(microseconds=1)) if obs_list else 0
            if obs_list and station_metar_cnt > 0 and obs_list[station_metar_cnt - 1] >= tick_time:
                while station_metar_cnt > 0 and obs_list[station_metar_cnt - 1] >= tick_time:
                    station_metar_cnt -= 1
            ens_ts = ens.ingested_at_utc
            tick_local_day = tick_time.astimezone(ev_tz).date()
            prob_key = (ens_ts, station_metar_cnt, tick_local_day)
            if last_prob_input_stamp.get(event.event_id) != prob_key:
                tup_key: ProbTupleKey = (
                    event.event_id,
                    ens_ts.isoformat(),
                    station_metar_cnt,
                    tick_local_day.isoformat(),
                )
                cached_snap = probs.get(tup_key)
                if cached_snap is None:
                    raise KeyError(
                        f"Missing baked probability for model={model_rec.model_version!r} key={tup_key}. "
                        f"Re-bake with --add-model {model_rec.model_version}."
                    )
                latest_probs[event.event_id] = cached_snap.model_copy(
                    update={"computed_at_utc": tick_time}
                )
                last_prob_input_stamp[event.event_id] = prob_key
                if wn3_overlay_enabled:
                    if probs_wn3_map is not None and tup_key in probs_wn3_map:
                        latest_wn3_ready[event.event_id] = bool(probs_wn3_map[tup_key])
                    elif wn3_ready_fn is not None:
                        latest_wn3_ready[event.event_id] = bool(wn3_ready_fn(event, tick_time))
                    elif isinstance(ens.metadata, Mapping) and "weathernext3_gee" in ens.metadata:
                        latest_wn3_ready[event.event_id] = (
                            extract_wn3_gee_extreme_c(
                                ens,  # type: ignore[arg-type]
                                event.local_date,
                                event.station.timezone,
                                event.polarity,
                                decision_time_utc=tick_time,
                            )
                            is not None
                        )

            event_prob = latest_probs.get(event.event_id)
            event_books = latest_books.get(event.event_id, {})
            if event_prob is not None and event_books:
                local_day_metars = local_day_metar_counts.get((event.event_id, event.local_date), 0)
                if eval_premarket_forecasts and tick_time < close_by_event[event.event_id] and local_day_metars == 0:
                    obs = ForecastEvalObservation(
                        event=event,
                        prob_snapshot=event_prob,
                        books=dict(event_books),
                        captured_at_utc=tick_time,
                        metar_count_local_day=0,
                    )
                    premarket_model_only[event.event_id] = obs
                    if (
                        extract_market_probs(
                            event,
                            event_books,
                            reference_utc=tick_time,
                            max_book_age_seconds=3600.0,
                        )
                        is not None
                    ):
                        premarket_eval[event.event_id] = obs

                latest_routine = latest_routine_by_station.get(icao_ev)
                if latest_routine is not None and ensure_utc(latest_routine.observed_at_utc) >= tick_time:
                    st_mets = metars_by_station.get(icao_ev, ())
                    latest_routine = next(
                        (
                            m
                            for m in reversed(st_mets)
                            if _is_routine_metar(m) and ensure_utc(m.observed_at_utc) < tick_time
                        ),
                        None,
                    )
                tick_res = await engine.tick_event(
                    event,
                    event_prob,
                    event_books,
                    latest_routine,
                    ensemble_ingested_at_utc=ens.ingested_at_utc,
                    wn3_overlay_enabled=wn3_overlay_enabled,
                    wn3_coverage_ready=(
                        latest_wn3_ready.get(event.event_id)
                        if wn3_overlay_enabled
                        else None
                    ),
                )
                if (
                    tick_res.placed
                    or tick_res.cancelled
                    or tick_res.fills
                    or event.event_id in resting_event_ids
                ):
                    _sync_resting_event_sync(event.event_id)
                buy_fills_now = [f for f in tick_res.fills if f.side == "BUY"]
                new_entry_order_ids: list[str] = []
                for f in buy_fills_now:
                    if f.order_id not in seen_entry_order_ids:
                        seen_entry_order_ids.add(f.order_id)
                        new_entry_order_ids.append(f.order_id)
                if new_entry_order_ids:
                    book_copy = dict(event_books)
                    for _ in new_entry_order_ids:
                        decision_entry_evals.append(
                            ForecastEvalObservation(
                                event=event,
                                prob_snapshot=event_prob,
                                books=book_copy,
                                captured_at_utc=tick_time,
                                metar_count_local_day=local_day_metars,
                            )
                        )
                elif any(o.side == "BUY" for o in tick_res.placed):
                    decision_order_evals.append(
                        ForecastEvalObservation(
                            event=event,
                            prob_snapshot=event_prob,
                            books=dict(event_books),
                            captured_at_utc=tick_time,
                            metar_count_local_day=local_day_metars,
                        )
                    )

        if metar_arrived or newly_expired:
            settled_cnt = await settle_expired_events(
                store,  # type: ignore[arg-type]
                events_sorted,
                all_metars_for_settlement,
                tick_time,
                metars_by_station=settlement_metars_by_icao,
            )
            if settled_cnt > 0 and resting_event_ids:
                for r_ev_id in list(resting_event_ids):
                    _sync_resting_event_sync(r_ev_id)

        portfolio = await engine.portfolio(model_version=model_rec.model_version)
        peak_equity = max(peak_equity, portfolio.equity_usd)
        max_drawdown = max(max_drawdown, peak_equity - portfolio.equity_usd)
        equity_curve.append(
            ReplayEquityPoint(
                timestamp_utc=tick_time,
                equity_usd=round(portfolio.equity_usd, 6),
                realized_pnl_usd=round(portfolio.realized_pnl_usd, 6),
                unrealized_pnl_usd=round(portfolio.unrealized_pnl_usd, 6),
            )
        )
        if progress_cb is not None and (tick_idx_1 % progress_step == 0 or tick_idx_1 == total_ticks):
            progress_cb(
                {
                    "stage": "simulating",
                    "label": f"Tick {tick_idx_1} / {total_ticks}",
                    "current": tick_idx_1,
                    "total": total_ticks,
                    "pct": int(100 * (tick_idx_1 / max(1, total_ticks))),
                }
            )

    clock.set(end_utc)
    await settle_expired_events(
        store,  # type: ignore[arg-type]
        events_sorted,
        all_metars_for_settlement,
        end_utc,
        metars_by_station=settlement_metars_by_icao,
    )

    final_portfolio = await engine.portfolio(model_version=model_rec.model_version)
    peak_equity = max(peak_equity, final_portfolio.equity_usd)
    max_drawdown = max(max_drawdown, peak_equity - final_portfolio.equity_usd)

    orders = await store.list_orders(limit=100_000)
    fills = await store.list_fills(limit=100_000)
    clvs = await store.list_clv(limit=100_000)
    all_positions = await store.list_positions()

    orders_chron = sorted(
        orders,
        key=lambda o: (ensure_utc(o.created_at_utc), o.event_id, o.bucket_id, o.side, o.limit_price),
    )
    fills_chron = sorted(
        fills,
        key=lambda f: (ensure_utc(f.filled_at_utc), f.event_id, f.bucket_id, f.side, f.fill_price),
    )

    order_id_map = {o.order_id: f"ord-{idx:04d}" for idx, o in enumerate(orders_chron, start=1)}
    trade_log: list[ReplayTradeEntry] = []
    filled_order_ids: set[str] = set()
    for idx, f in enumerate(fills_chron, start=1):
        filled_order_ids.add(f.order_id)
        trade_log.append(
            ReplayTradeEntry(
                trade_id=f"trd-{idx:04d}",
                order_id=order_id_map.get(f.order_id, f.order_id),
                event_id=f.event_id,
                station_icao=f.station_icao,
                bucket_id=f.bucket_id,
                side=f.side,
                outcome_side=f.outcome_side,
                fill_price=round(f.fill_price, 6),
                fill_shares=round(f.fill_shares, 6),
                fill_usd=round(f.fill_usd, 6),
                fee_usd=round(f.fee_usd, 6),
                is_maker=f.is_maker,
                expected_edge=f.expected_edge,
                actual_edge=f.realized_edge,
                model_version=f.model_version,
                strategy_version=f.strategy_version,
                filled_at_utc=ensure_utc(f.filled_at_utc),
            )
        )

    expected_edges = [p.expected_edge for p in all_positions if p.expected_edge is not None]
    actual_edges = [p.realized_edge for p in all_positions if p.realized_edge is not None]
    avg_expected_edge = round(sum(expected_edges) / len(expected_edges), 6) if expected_edges else None
    avg_actual_edge = round(sum(actual_edges) / len(actual_edges), 6) if actual_edges else None
    sharpe_ratio = compute_equity_sharpe(equity_curve)

    denom_orders = len(orders_chron)
    fill_rate = round(len(filled_order_ids) / denom_orders, 6) if denom_orders > 0 else 0.0
    avg_clv = round(sum(c.clv for c in clvs) / len(clvs), 6) if clvs else 0.0
    legacy_brier = compute_brier_score(
        events_sorted,
        latest_probs,
        all_metars_for_settlement,
        end_utc,
        metars_by_station=settlement_metars_by_icao,
    )
    legacy_log_loss = compute_log_loss(
        events_sorted,
        latest_probs,
        all_metars_for_settlement,
        end_utc,
        metars_by_station=settlement_metars_by_icao,
    )

    net_pnl = round(final_portfolio.equity_usd - strategy_rec.reference_bankroll, 6)
    net_return_pct = (
        round((net_pnl / strategy_rec.reference_bankroll) * 100.0, 4)
        if strategy_rec.reference_bankroll > 0
        else 0.0
    )

    winning_idx_by_event: dict[str, int] = {}
    for event in events_sorted:
        close_utc = close_by_event[event.event_id]
        if end_utc < close_utc:
            continue
        ev_tz = event_tz_by_id[event.event_id]
        local_day_start_utc = datetime(
            event.local_date.year,
            event.local_date.month,
            event.local_date.day,
            0,
            0,
            tzinfo=ev_tz,
        ).astimezone(timezone.utc)
        if start_utc > local_day_start_utc + timedelta(hours=2):
            continue
        win_idx = resolve_winning_bucket_index(
            event, metars_sorted, end_utc, metars_by_station=metars_sorted_by_icao
        )
        if win_idx is not None:
            winning_idx_by_event[event.event_id] = win_idx

    entry_winning_idx_by_event = dict(winning_idx_by_event)
    if bundle.prior_metars_sorted:
        for event in events_sorted:
            if event.event_id in entry_winning_idx_by_event or end_utc < close_by_event[event.event_id]:
                continue
            ev_tz = event_tz_by_id[event.event_id]
            icao_up = event.station.icao.strip().upper()
            day_routine_count = sum(
                1
                for m in settlement_metars_by_icao.get(icao_up, ())
                if ensure_utc(m.observed_at_utc).astimezone(ev_tz).date() == event.local_date
            )
            if day_routine_count >= 6:
                win_idx = resolve_winning_bucket_index(
                    event,
                    all_metars_for_settlement,
                    end_utc,
                    metars_by_station=settlement_metars_by_icao,
                )
                if win_idx is not None:
                    entry_winning_idx_by_event[event.event_id] = win_idx

    premarket_obs_list = [
        obs
        for event in events_sorted
        if (obs := premarket_eval.get(event.event_id) or premarket_model_only.get(event.event_id)) is not None
    ]
    decision_obs_list = decision_entry_evals if decision_entry_evals else decision_order_evals

    is_ml_model = mos_model is not None or is_ml_mos_model(model_rec)
    covered_stations: set[str] | None = None
    if is_ml_model:
        if mos_model is not None and getattr(mos_model, "covered_stations", None):
            covered_stations = {str(s).strip().upper() for s in mos_model.covered_stations}
        elif isinstance((model_rec.config_json or {}).get("covered_stations"), list):
            covered_stations = {
                str(s).strip().upper() for s in model_rec.config_json["covered_stations"]
            }

    premarket_metrics = compute_brain_slice_metrics(
        label="premarket",
        observations=premarket_obs_list,
        winning_idx_by_event=winning_idx_by_event,
        train_end_utc=model_rec.train_end_utc,
    )
    decision_metrics = compute_brain_slice_metrics(
        label="decision_entry",
        observations=decision_obs_list,
        winning_idx_by_event=entry_winning_idx_by_event,
        train_end_utc=model_rec.train_end_utc,
    )
    ml_cov_premarket = (
        compute_brain_slice_metrics(
            label="ml_covered_premarket",
            observations=premarket_obs_list,
            winning_idx_by_event=winning_idx_by_event,
            train_end_utc=model_rec.train_end_utc,
            allowed_stations=covered_stations,
        )
        if covered_stations
        else None
    )
    ml_cov_decision = (
        compute_brain_slice_metrics(
            label="ml_covered_decision_entry",
            observations=decision_obs_list,
            winning_idx_by_event=entry_winning_idx_by_event,
            train_end_utc=model_rec.train_end_utc,
            allowed_stations=covered_stations,
        )
        if covered_stations
        else None
    )

    primary_slice_name: Literal["premarket", "decision_entry"] = (
        "premarket"
        if (premarket_metrics.market_sample_count > 0 or decision_metrics.market_sample_count == 0)
        else "decision_entry"
    )
    primary_brain = premarket_metrics if primary_slice_name == "premarket" else decision_metrics

    brier_score = (
        premarket_metrics.model_brier
        if premarket_metrics.model_brier is not None
        else (decision_metrics.model_brier if decision_metrics.model_brier is not None else legacy_brier)
    )
    log_loss = (
        premarket_metrics.model_log_loss
        if premarket_metrics.model_log_loss is not None
        else (decision_metrics.model_log_loss if decision_metrics.model_log_loss is not None else legacy_log_loss)
    )

    strategy_metrics = compute_strategy_contour_metrics(
        clvs=clvs,
        fills=fills_chron,
        positions=all_positions,
        equity_points=[(pt.timestamp_utc, pt.equity_usd) for pt in equity_curve],
        initial_bankroll=strategy_rec.reference_bankroll,
        final_equity=final_portfolio.equity_usd,
        max_drawdown_usd=max_drawdown,
        net_return_pct=net_return_pct,
    )
    gates = evaluate_replay_gates(
        primary_brain=primary_brain,
        strategy=strategy_metrics,
        fill_rate=fill_rate,
        trade_count=len(fills_chron),
        min_sub_markout_samples=3,
    )
    diagnostics = ReplayDiagnostics(
        replay_mode="fast",
        primary_brain_slice=primary_slice_name,
        is_ml_model=is_ml_model,
        train_end_utc=model_rec.train_end_utc,
        premarket=premarket_metrics,
        decision_entry=decision_metrics,
        ml_covered_premarket=ml_cov_premarket,
        ml_covered_decision_entry=ml_cov_decision,
        strategy=strategy_metrics,
        gates=gates,
    )

    summary = ExperimentRunSummary(
        run_id=run_id,
        model_version=model_rec.model_version,
        strategy_version=strategy_rec.strategy_version,
        dataset_start_utc=start_utc,
        dataset_end_utc=end_utc,
        brier_score=brier_score,
        log_loss=log_loss,
        sharpe_ratio=sharpe_ratio,
        avg_clv=avg_clv,
        fill_rate=fill_rate,
        trade_count=len(fills_chron),
        max_drawdown_usd=round(max_drawdown, 6),
        net_pnl_usd=net_pnl,
        net_return_pct=net_return_pct,
        is_promoted=False,
        created_at_utc=end_utc,
        diagnostics=diagnostics.model_dump(mode="json"),
    )

    return ExperimentReplayResult(
        summary=summary,
        trade_log=trade_log,
        equity_curve=equity_curve,
        order_count=len(orders_chron),
        filled_order_count=len(filled_order_ids),
        sharpe_ratio=sharpe_ratio,
        avg_expected_edge=avg_expected_edge,
        avg_actual_edge=avg_actual_edge,
    )
