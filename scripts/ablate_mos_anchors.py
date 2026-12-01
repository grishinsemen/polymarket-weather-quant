"""Run Contour 1 MOS-anchor, dual-basis, and emos-student-t-v3 ablations on a shared Parquet scan.

Compares 8 model configurations in strictly identical Replay conditions (>= start_utc)
on top of ``kelly-multi-strict-v6.1.1`` (default) with ``Maker CLV 30m`` & ``Taker Drift 30m``:
  1) 1_v2_no_anchors   : emos-student-t-v2 with mos_anchor_weight=0.0
  2) 2_v2_fixed_030    : emos-student-t-v2 with fixed mos_anchor_weight=0.30 (ignores *_uncertainty_c)
  3) 3_v2_fixed_050    : emos-student-t-v2 with fixed mos_anchor_weight=0.50 (ignores *_uncertainty_c)
  4) 4_v2_fixed_070    : emos-student-t-v2 with fixed mos_anchor_weight=0.70 (ignores *_uncertainty_c)
  5) 5_v2_fixed_100    : emos-student-t-v2 with fixed mos_anchor_weight=1.00 (pure MOS center, +/-2.5C cap)
  6) 6_v2_dynamic_ettt : emos-student-t-v2 with dynamic E_TTT inverse-variance weighting [0.10..0.45]
  7) 7_v2_dual_basis   : (6) + align_warmstart_bias_basis=True
  8) 8_v3_candidate    : emos-student-t-v3 (hl=10d, shrk=4d, dual-basis, mos_sigma_shrink=0.65)
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    EnsembleSnapshot,
    MetarObservation,
    ModelVersionRecord,
    OrderBookSnapshot,
    StrategyVersionRecord,
    WeatherEvent,
)
from weather_quant.feeds.hub import apply_date_mos_anchors
from weather_quant.probability.engine import DailyBiasObservation, build_daily_bias_observations_from_history
from weather_quant.probability.student_t_emos import region_of_station
from weather_quant.replay.metrics import (
    ForecastEvalObservation,
    compute_brain_slice_metrics,
    extract_market_probs,
)
from weather_quant.replay.runner import (
    _build_prob_engine,
    _coalesce_replay_ticks,
    _ensure_utc,
    _metar_available_at_utc,
    _resolve_winning_bucket_index,
    _select_freshest_ensemble,
    execute_replay_isolated,
    load_replay_archive_inputs,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    default_strategy_manifest,
    settlement_close_utc,
    v2_multi_kelly_strict_manifest,
    v3_1_multi_kelly_strict_manifest,
    v3_multi_kelly_strict_manifest,
    v4_multi_kelly_strict_manifest,
    v5_multi_kelly_strict_manifest,
    v6_1_1_multi_kelly_strict_manifest,
    v6_1_multi_kelly_strict_manifest,
    v6_multi_kelly_strict_manifest,
)

DEFAULT_START_UTC = "2026-11-27T15:00:00+00:00"
DEFAULT_STRATEGY = "kelly-multi-strict-v6.1.1"
_UNCERTAINTY_KEYS = ("mosmix_uncertainty_c", "nbm_uncertainty_c", "nws_point_uncertainty_c")
_STALE_MOSMIX_FIXED_ICAOS = frozenset({"EGLC", "RKSI", "SBGR", "UUEE", "NZWN"})


def _builtin_strategy_map() -> dict[str, StrategyVersionRecord]:
    manifests = (
        default_strategy_manifest(),
        v2_multi_kelly_strict_manifest(),
        v3_multi_kelly_strict_manifest(),
        v3_1_multi_kelly_strict_manifest(),
        v4_multi_kelly_strict_manifest(),
        v5_multi_kelly_strict_manifest(),
        v6_multi_kelly_strict_manifest(),
        v6_1_multi_kelly_strict_manifest(),
        v6_1_1_multi_kelly_strict_manifest(),
    )
    return {m.strategy_version: m for m in manifests}


def _strip_mos_uncertainty(ens: EnsembleSnapshot) -> EnsembleSnapshot:
    meta = dict(ens.metadata or {})
    changed = False
    for k in _UNCERTAINTY_KEYS:
        if k in meta:
            meta.pop(k, None)
            changed = True
    by_date = meta.get("mos_anchors_by_date")
    if isinstance(by_date, dict):
        cleaned_dates: dict[str, Any] = {}
        for day_k, payload in by_date.items():
            if isinstance(payload, dict) and any(k in payload for k in _UNCERTAINTY_KEYS):
                d_copy = dict(payload)
                for k in _UNCERTAINTY_KEYS:
                    d_copy.pop(k, None)
                cleaned_dates[day_k] = d_copy
                changed = True
            else:
                cleaned_dates[day_k] = payload
        if changed:
            meta["mos_anchors_by_date"] = cleaned_dates
    return ens.model_copy(update={"metadata": meta}) if changed else ens


def _fmt(val: float | None, digits: int = 4, signed: bool = False) -> str:
    if val is None:
        return "   n/a"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(val)


def _paired_dll_se(
    observations: Sequence[ForecastEvalObservation],
    winning_idx_by_event: dict[str, int],
    allowed_stations: set[str] | None = None,
) -> float | None:
    import math

    diffs: list[float] = []
    for obs in observations:
        ev = obs.event
        if allowed_stations is not None and ev.station.icao.upper() not in allowed_stations:
            continue
        raw_win_idx = winning_idx_by_event.get(ev.event_id)
        if raw_win_idx is None or raw_win_idx < 0 or raw_win_idx >= len(ev.buckets):
            continue
        ordered = sorted(ev.buckets, key=lambda b: (b.outcome_index, b.bucket_id))
        win_bucket_id = ev.buckets[raw_win_idx].bucket_id
        ordered_win_idx = next((i for i, b in enumerate(ordered) if b.bucket_id == win_bucket_id), None)
        if ordered_win_idx is None:
            continue
        mkt_p = extract_market_probs(ev, obs.books)
        if mkt_p is None:
            continue
        prob_map = {b.bucket_id: float(b.fair_probability) for b in obs.prob_snapshot.buckets}
        raw_p = [max(1e-4, min(1.0 - 1e-4, prob_map.get(b.bucket_id, 0.0))) for b in ordered]
        tot = sum(raw_p)
        p = [x / tot for x in raw_p] if tot > 1e-9 else [1.0 / len(raw_p)] * len(raw_p)
        m_ll = -math.log(p[ordered_win_idx])
        k_ll = -math.log(max(1e-4, mkt_p[ordered_win_idx]))
        diffs.append(k_ll - m_ll)
    if len(diffs) < 2:
        return None
    mu = sum(diffs) / len(diffs)
    var = sum((d - mu) ** 2 for d in diffs) / (len(diffs) - 1)
    return math.sqrt(var / len(diffs))


def _tail_bins_str(metrics: Any) -> str:
    parts: list[str] = []
    for tb in getattr(metrics, "tail_bins", ()):
        if tb.label in {"1-5%", "5-15%"}:
            parts.append(f"{tb.label}:{tb.mean_prob*100:.2f}%->{tb.empirical_rate*100:.2f}%(n={tb.count})")
    return " ".join(parts)


def _eval_variant_observations(
    *,
    captures: list[tuple[WeatherEvent, datetime, EnsembleSnapshot, dict[str, OrderBookSnapshot], list[MetarObservation]]],
    model_variant: ModelVersionRecord,
    strip_uncertainty: bool,
    ens_history_by_station: dict[str, list[EnsembleSnapshot]],
    metar_history_by_station: dict[str, list[MetarObservation]],
    station_by_icao: dict[str, Any],
) -> list[ForecastEvalObservation]:
    engine = _build_prob_engine(model_variant)
    rolling_bias_cache: dict[tuple[str, Any, Any], list[DailyBiasObservation]] = {}
    observations: list[ForecastEvalObservation] = []

    for event, tick_time, raw_ens, books, station_metars in captures:
        ens = _strip_mos_uncertainty(raw_ens) if strip_uncertainty else raw_ens
        icao_ev = event.station.icao.upper()
        try:
            ev_tz = ZoneInfo(event.station.timezone)
        except Exception:
            ev_tz = timezone.utc
        tick_local_day = tick_time.astimezone(ev_tz).date()

        cache_key = (icao_ev, event.local_date, tick_local_day)
        if cache_key not in rolling_bias_cache:
            rolling_bias_cache[cache_key] = build_daily_bias_observations_from_history(
                station=event.station,
                polarity=event.polarity,
                remark_tenths_enabled=event.remark_tenths_enabled,
                ensembles=[
                    e for e in ens_history_by_station.get(icao_ev, ())
                    if _ensure_utc(e.ingested_at_utc) < tick_time
                ],
                metars=[
                    m for m in metar_history_by_station.get(icao_ev, ())
                    if _metar_available_at_utc(m) < tick_time
                ],
                before_local_date=event.local_date,
                window_days=engine.bias_window_days,
                decision_time_utc=tick_time,
                use_regional_nwp_weights=engine.use_regional_nwp_weights,
                regional_nwp_weights=engine.regional_nwp_weights,
                use_shadow_phys_ai=engine.use_shadow_phys_ai,
                regional_family_weights=engine.regional_family_weights,
                shadow_model_weights=engine.shadow_model_weights,
            )
        bias_obs = rolling_bias_cache[cache_key]

        global_bias_obs: list[DailyBiasObservation] = []
        seen_gk: set[tuple[str, Any]] = set()
        for other_icao, other_station in station_by_icao.items():
            try:
                o_tz = ZoneInfo(other_station.timezone)
            except Exception:
                o_tz = timezone.utc
            o_day = tick_time.astimezone(o_tz).date()
            ok = (other_icao, event.local_date, o_day)
            if ok not in rolling_bias_cache:
                rolling_bias_cache[ok] = build_daily_bias_observations_from_history(
                    station=other_station,
                    polarity=event.polarity,
                    remark_tenths_enabled=event.remark_tenths_enabled,
                    ensembles=[
                        e for e in ens_history_by_station.get(other_icao, ())
                        if _ensure_utc(e.ingested_at_utc) < tick_time
                    ],
                    metars=[
                        m for m in metar_history_by_station.get(other_icao, ())
                        if _metar_available_at_utc(m) < tick_time
                    ],
                    before_local_date=event.local_date,
                    window_days=engine.bias_window_days,
                    decision_time_utc=tick_time,
                    use_regional_nwp_weights=engine.use_regional_nwp_weights,
                    regional_nwp_weights=engine.regional_nwp_weights,
                    use_shadow_phys_ai=engine.use_shadow_phys_ai,
                    regional_family_weights=engine.regional_family_weights,
                    shadow_model_weights=engine.shadow_model_weights,
                )
            for b_item in rolling_bias_cache[ok]:
                gk = (other_icao, b_item.local_date)
                if gk not in seen_gk:
                    seen_gk.add(gk)
                    global_bias_obs.append(b_item)

        try:
            snap = engine.compute_probabilities(
                station=event.station,
                event=event,
                ensemble=ens,
                recent_bias_obs=bias_obs,
                intraday_metars=station_metars,
                clock=VirtualClock(tick_time),
                model_version=model_variant.model_version,
                strict_temporal=True,
                global_bias_obs=global_bias_obs,
            )
        except (ValueError, ZoneInfoNotFoundError):
            continue
        observations.append(
            ForecastEvalObservation(
                event=event,
                prob_snapshot=snap,
                books=books,
                captured_at_utc=tick_time,
                metar_count_local_day=0,
            )
        )
    return observations


async def run_contour1_ablation(
    *,
    event_list: list[WeatherEvent],
    variants: list[tuple[str, ModelVersionRecord, list[EnsembleSnapshot]]],
    fixed_ensembles: list[EnsembleSnapshot],
    all_ensembles: list[EnsembleSnapshot],
    all_metars: list[MetarObservation],
    prior_ensembles: list[EnsembleSnapshot],
    prior_metars: list[MetarObservation],
    book_scan: Any,
    store: ParquetArchiveStore,
    start_utc: datetime,
    resolved_start: datetime,
    resolved_end: datetime,
    event_ids: set[str],
) -> None:
    t_c1 = time.perf_counter()
    events_sorted = sorted(event_list, key=lambda e: e.event_id)
    ensembles_sorted = sorted(all_ensembles, key=lambda e: (_ensure_utc(e.ingested_at_utc), e.event_id))
    metars_sorted = sorted(
        all_metars,
        key=lambda m: (
            _metar_available_at_utc(m),
            _ensure_utc(m.ingested_at_utc),
            _ensure_utc(m.observed_at_utc),
            m.station_icao,
            m.raw_report,
        ),
    )

    raw_stamps: set[datetime] = {_ensure_utc(ts) + timedelta(milliseconds=1) for ts in book_scan.unique_timestamps}
    for e in ensembles_sorted:
        raw_stamps.add(_ensure_utc(e.ingested_at_utc) + timedelta(milliseconds=1))
    for m in metars_sorted:
        raw_stamps.add(_metar_available_at_utc(m) + timedelta(milliseconds=1))
    ticks = _coalesce_replay_ticks(raw_stamps)

    event_tz_by_id: dict[str, Any] = {}
    events_by_icao: dict[str, list[str]] = {}
    station_by_icao: dict[str, Any] = {}
    for ev in events_sorted:
        station_by_icao[ev.station.icao.upper()] = ev.station
        events_by_icao.setdefault(ev.station.icao.upper(), []).append(ev.event_id)
        try:
            event_tz_by_id[ev.event_id] = ZoneInfo(ev.station.timezone)
        except Exception:
            event_tz_by_id[ev.event_id] = timezone.utc
    close_by_event = {e.event_id: settlement_close_utc(e) for e in events_sorted}

    winning_idx_by_event: dict[str, int] = {}
    for event in events_sorted:
        close_utc = close_by_event[event.event_id]
        if resolved_end < close_utc:
            continue
        ev_tz = event_tz_by_id[event.event_id]
        local_day_start_utc = datetime(
            event.local_date.year, event.local_date.month, event.local_date.day, 0, 0, tzinfo=ev_tz
        ).astimezone(timezone.utc)
        if start_utc > local_day_start_utc + timedelta(hours=2):
            continue
        win_idx = _resolve_winning_bucket_index(event, metars_sorted, resolved_end)
        if win_idx is not None:
            winning_idx_by_event[event.event_id] = win_idx

    settled_ids = set(winning_idx_by_event.keys())
    settled_events = [ev for ev in events_sorted if ev.event_id in settled_ids]
    max_settled_close = max((close_by_event[ev_id] for ev_id in settled_ids), default=resolved_end)

    # Single streaming pass over orderbook chunks to capture premarket snapshots ONCE
    latest_books: dict[str, dict[str, OrderBookSnapshot]] = {}
    latest_ensembles: dict[str, EnsembleSnapshot] = {}
    latest_ensembles_by_station: dict[str, EnsembleSnapshot] = {}
    metars_by_station: dict[str, list[MetarObservation]] = {}
    ens_history_by_station: dict[str, list[EnsembleSnapshot]] = {}
    metar_history_by_station: dict[str, list[MetarObservation]] = {}
    for pe in prior_ensembles:
        ens_history_by_station.setdefault(pe.station_icao.upper(), []).append(pe)
    for pm in prior_metars:
        metar_history_by_station.setdefault(pm.station_icao.upper(), []).append(pm)

    cap_premarket: dict[str, tuple[WeatherEvent, datetime, EnsembleSnapshot, dict[str, OrderBookSnapshot], list[MetarObservation]]] = {}
    cap_earliest: dict[str, tuple[WeatherEvent, datetime, EnsembleSnapshot, dict[str, OrderBookSnapshot], list[MetarObservation]]] = {}
    cap_model_only: dict[str, tuple[WeatherEvent, datetime, EnsembleSnapshot, dict[str, OrderBookSnapshot], list[MetarObservation]]] = {}

    chunk_iter = iter(
        store.iter_orderbook_tick_chunks(
            ticks=ticks,
            file_ranges=book_scan.file_ranges,
            start_utc=resolved_start,
            end_utc=max_settled_close,
            event_ids=settled_ids or None,
        )
    )
    chunk_i1 = 0
    chunk_books: list[OrderBookSnapshot] = []
    book_idx = 0
    ens_idx = 0
    metar_idx = 0

    for tick_pos, tick_time in enumerate(ticks):
        if tick_time >= max_settled_close:
            break
        while tick_pos >= chunk_i1:
            _ci0, chunk_i1, chunk_books = next(chunk_iter)
            book_idx = 0
        dirty_events: set[str] = set()

        while book_idx < len(chunk_books) and _ensure_utc(chunk_books[book_idx].ingested_at_utc) < tick_time:
            b = chunk_books[book_idx]
            latest_books.setdefault(b.event_id, {})[b.bucket_id] = b
            dirty_events.add(b.event_id)
            book_idx += 1

        while ens_idx < len(ensembles_sorted) and _ensure_utc(ensembles_sorted[ens_idx].ingested_at_utc) < tick_time:
            e = ensembles_sorted[ens_idx]
            latest_ensembles[e.event_id] = e
            icao_up = e.station_icao.upper()
            latest_ensembles_by_station[icao_up] = e
            ens_history_by_station.setdefault(icao_up, []).append(e)
            dirty_events.add(e.event_id)
            for ev_id in events_by_icao.get(icao_up, ()):
                dirty_events.add(ev_id)
            ens_idx += 1

        while metar_idx < len(metars_sorted) and _metar_available_at_utc(metars_sorted[metar_idx]) < tick_time:
            m = metars_sorted[metar_idx]
            icao_m = m.station_icao.upper()
            metars_by_station.setdefault(icao_m, []).append(m)
            metar_history_by_station.setdefault(icao_m, []).append(m)
            for ev_id in events_by_icao.get(icao_m, ()):
                dirty_events.add(ev_id)
            metar_idx += 1

        for event in settled_events:
            ev_id = event.event_id
            if ev_id not in dirty_events or tick_time >= close_by_event[ev_id]:
                continue
            event_books = latest_books.get(ev_id)
            if not event_books:
                continue
            ev_tz = event_tz_by_id[ev_id]
            icao_ev = event.station.icao.upper()
            ens = _select_freshest_ensemble(
                event,
                latest_ensembles.get(ev_id),
                latest_ensembles_by_station.get(icao_ev),
                ev_tz,
            )
            if ens is None:
                continue
            station_metars = [
                m for m in metars_by_station.get(icao_ev, ()) if _ensure_utc(m.observed_at_utc) < tick_time
            ]
            local_day_metars = sum(
                1
                for m in station_metars
                if m.is_routine
                and not m.raw_report.strip().upper().startswith("SPECI")
                and _ensure_utc(m.observed_at_utc).astimezone(ev_tz).date() == event.local_date
            )
            if local_day_metars == 0 and ev_id not in cap_model_only:
                cap_model_only[ev_id] = (event, tick_time, ens, dict(event_books), list(station_metars))
            need_pre = local_day_metars == 0 and ev_id not in cap_premarket
            need_earliest = ev_id not in cap_earliest
            if (need_pre or need_earliest) and extract_market_probs(event, event_books) is not None:
                snap_cap = (event, tick_time, ens, dict(event_books), list(station_metars))
                if need_pre:
                    cap_premarket[ev_id] = snap_cap
                if need_earliest:
                    cap_earliest[ev_id] = snap_cap

    captures = [
        cap_premarket.get(ev.event_id) or cap_earliest.get(ev.event_id) or cap_model_only.get(ev.event_id)
        for ev in settled_events
    ]
    premarket_captures = [c for c in captures if c is not None]
    clean_stations = {
        ev.station.icao.upper()
        for ev in settled_events
        if ev.station.icao.upper() not in _STALE_MOSMIX_FIXED_ICAOS
    }
    print(
        f"\n=== FAST CONTOUR 1 MOS ABLATION (Window={resolved_start.date()}..{resolved_end.date()}, "
        f"settled={len(winning_idx_by_event)}, captures={len(premarket_captures)}, scan={time.perf_counter()-t_c1:.1f}s) ===",
        flush=True,
    )

    obs_by_label: dict[str, list[ForecastEvalObservation]] = {}
    for label, model_variant, ens_feed in variants:
        obs_list = _eval_variant_observations(
            captures=premarket_captures,
            model_variant=model_variant,
            strip_uncertainty=(ens_feed is fixed_ensembles),
            ens_history_by_station=ens_history_by_station,
            metar_history_by_station=metar_history_by_station,
            station_by_icao=station_by_icao,
        )
        obs_by_label[label] = obs_list
        m_all = compute_brain_slice_metrics(
            label="premarket",
            observations=obs_list,
            winning_idx_by_event=winning_idx_by_event,
            train_end_utc=model_variant.train_end_utc,
        )
        m_clean = compute_brain_slice_metrics(
            label="premarket_clean",
            observations=obs_list,
            winning_idx_by_event=winning_idx_by_event,
            train_end_utc=model_variant.train_end_utc,
            allowed_stations=clean_stations,
        )
        se_all = _paired_dll_se(obs_list, winning_idx_by_event)
        se_clean = _paired_dll_se(obs_list, winning_idx_by_event, clean_stations)
        print(
            f"[{label:<20}] ALL ({m_all.market_sample_count}/{m_all.sample_count}): "
            f"LL={_fmt(m_all.model_log_loss)} dLL={_fmt(m_all.delta_log_loss, signed=True)}±{_fmt(se_all)} "
            f"RPS={_fmt(m_all.model_rps)} dRPS={_fmt(m_all.delta_rps, signed=True)} "
            f"BSS={_fmt(m_all.brier_skill_score, signed=True)} TailECE={_fmt(m_all.model_tail_ece)} "
            f"PIT={_fmt(m_all.pit_mean, 3)}/{_fmt(m_all.pit_std, 3)} [{_tail_bins_str(m_all)}] | "
            f"CLEAN ({m_clean.market_sample_count}/{m_clean.sample_count}): "
            f"dLL={_fmt(m_clean.delta_log_loss, signed=True)}±{_fmt(se_clean)} "
            f"TailECE={_fmt(m_clean.model_tail_ece)}",
            flush=True,
        )

    print("\n--- REGIONAL BREAKDOWN (US / EU / ASIA_OTHER) ---", flush=True)
    key_labels = ("1_v2_no_anchors", "2_v2_fixed_030", "6_v2_dynamic_ettt", "8_v3_candidate", "9_v4_phys_ai")
    for reg in ("US", "EU", "ASIA_OTHER"):
        reg_icaos = {
            ev.station.icao.upper() for ev in settled_events if region_of_station(ev.station) == reg
        }
        reg_clean_icaos = reg_icaos - _STALE_MOSMIX_FIXED_ICAOS
        print(f"Region {reg}:", flush=True)
        for lbl in key_labels:
            if lbl not in obs_by_label:
                continue
            rm = compute_brain_slice_metrics(
                label=f"{reg}_{lbl}",
                observations=obs_by_label[lbl],
                winning_idx_by_event=winning_idx_by_event,
                allowed_stations=reg_icaos,
            )
            rm_c = compute_brain_slice_metrics(
                label=f"{reg}_clean_{lbl}",
                observations=obs_by_label[lbl],
                winning_idx_by_event=winning_idx_by_event,
                allowed_stations=reg_clean_icaos,
            )
            se_r = _paired_dll_se(obs_by_label[lbl], winning_idx_by_event, reg_icaos)
            se_rc = _paired_dll_se(obs_by_label[lbl], winning_idx_by_event, reg_clean_icaos)
            print(
                f"  {lbl:<20} all({rm.market_sample_count}/{rm.sample_count}): "
                f"dLL={_fmt(rm.delta_log_loss, signed=True)}±{_fmt(se_r)} TailECE={_fmt(rm.model_tail_ece)} | "
                f"clean({rm_c.market_sample_count}/{rm_c.sample_count}): "
                f"dLL={_fmt(rm_c.delta_log_loss, signed=True)}±{_fmt(se_rc)}",
                flush=True,
            )


async def main(*, start_utc_raw: str, strategy_version: str, contour1_only: bool = False) -> None:
    t0 = time.perf_counter()
    resolved_start = _ensure_utc(datetime.fromisoformat(start_utc_raw))

    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    store = ParquetArchiveStore(ROOT / "data" / "archive")
    store.compact_completed_partitions(
        before_date_utc=datetime.now(timezone.utc).date(),
        min_age_minutes=30.0,
    )
    try:
        models = {m.model_version: m for m in await db.list_model_versions()}
        if "emos-student-t-v2" not in models:
            raise RuntimeError("emos-student-t-v2 must be registered in weather_quant.db")
        v2_rec = models["emos-student-t-v2"]
        v3_rec = models.get("emos-student-t-v3")
        v4_rec = models.get("emos-phys-ai-v4")

        strategies = {**_builtin_strategy_map(), **{s.strategy_version: s for s in await db.list_strategy_versions()}}
        strat_rec = strategies.get(strategy_version)
        if strat_rec is None:
            raise ValueError(f"Unknown strategy_version: {strategy_version!r} (available: {sorted(strategies)})")

        event_list = await db.list_weather_events(active_only=False)
        event_ids = {e.event_id for e in event_list}
    finally:
        await db.close()

    print(f"Scanning Parquet archive ONCE (>= {resolved_start.isoformat()})...", flush=True)
    book_scan, all_ensembles, all_metars, prior_ensembles, prior_metars, start_utc, resolved_end = (
        load_replay_archive_inputs(
            archive_store=store,
            events=event_list,
            model_rec=v2_rec,
            dataset_start_utc=resolved_start,
            dataset_end_utc=None,
            load_prior_history=True,
        )
    )
    fixed_ensembles = [_strip_mos_uncertainty(e) for e in all_ensembles]

    mos_covered_count = sum(
        1
        for e in all_ensembles
        if isinstance(e.metadata, dict)
        and (e.metadata.get("mosmix_high_c") is not None or e.metadata.get("mos_anchors_by_date"))
    )
    print(
        f"Scanned in {time.perf_counter()-t0:.1f}s: books={book_scan.row_count:,}, "
        f"ensembles={len(all_ensembles):,} (with_mos={mos_covered_count:,}), metars={len(all_metars):,} "
        f"| strategy={strat_rec.strategy_version}",
        flush=True,
    )

    v2_cfg = dict(v2_rec.config_json or {})
    variants: list[tuple[str, ModelVersionRecord, list[EnsembleSnapshot]]] = [
        (
            "1_v2_no_anchors",
            v2_rec.model_copy(
                update={
                    "model_version": "ablate-v2-no-anchors",
                    "config_json": {**v2_cfg, "mos_anchor_weight": 0.0},
                }
            ),
            all_ensembles,
        ),
        (
            "2_v2_fixed_030",
            v2_rec.model_copy(
                update={
                    "model_version": "ablate-v2-fixed-030",
                    "config_json": {**v2_cfg, "mos_anchor_weight": 0.30},
                }
            ),
            fixed_ensembles,
        ),
        (
            "3_v2_fixed_050",
            v2_rec.model_copy(
                update={
                    "model_version": "ablate-v2-fixed-050",
                    "config_json": {**v2_cfg, "mos_anchor_weight": 0.50},
                }
            ),
            fixed_ensembles,
        ),
        (
            "4_v2_fixed_070",
            v2_rec.model_copy(
                update={
                    "model_version": "ablate-v2-fixed-070",
                    "config_json": {**v2_cfg, "mos_anchor_weight": 0.70},
                }
            ),
            fixed_ensembles,
        ),
        (
            "5_v2_fixed_100",
            v2_rec.model_copy(
                update={
                    "model_version": "ablate-v2-fixed-100",
                    "config_json": {**v2_cfg, "mos_anchor_weight": 1.00},
                }
            ),
            fixed_ensembles,
        ),
        (
            "6_v2_dynamic_ettt",
            v2_rec.model_copy(
                update={
                    "model_version": "ablate-v2-dynamic-ettt",
                    "config_json": {**v2_cfg, "mos_anchor_weight": 0.30},
                }
            ),
            all_ensembles,
        ),
        (
            "7_v2_dual_basis",
            v2_rec.model_copy(
                update={
                    "model_version": "ablate-v2-dual-basis",
                    "config_json": {
                        **v2_cfg,
                        "mos_anchor_weight": 0.30,
                        "align_warmstart_bias_basis": True,
                    },
                }
            ),
            all_ensembles,
        ),
    ]
    if v3_rec is not None:
        variants.append(("8_v3_candidate", v3_rec, all_ensembles))
    if v4_rec is not None:
        variants.append(("9_v4_phys_ai", v4_rec, all_ensembles))

    if contour1_only:
        await run_contour1_ablation(
            event_list=event_list,
            variants=variants,
            fixed_ensembles=fixed_ensembles,
            all_ensembles=all_ensembles,
            all_metars=all_metars,
            prior_ensembles=prior_ensembles,
            prior_metars=prior_metars,
            book_scan=book_scan,
            store=store,
            start_utc=start_utc,
            resolved_start=resolved_start,
            resolved_end=resolved_end,
            event_ids=event_ids,
        )
        return

    print(
        f"\n=== CONTOUR 1 MOS ABLATION (Strategy={strat_rec.strategy_version}, "
        f"Window={resolved_start.date()}..{resolved_end.date()}) ===",
        flush=True,
    )
    for label, model_variant, ens_feed in variants:
        tr = time.perf_counter()
        last_pct = [0]

        def _prog(p: dict[str, Any], _lbl: str = label, _tr: float = tr) -> None:
            pct = int(p.get("pct", 0))
            if pct >= last_pct[0] + 25 or pct >= 99:
                last_pct[0] = pct
                print(f"  [{_lbl}] {pct}% ({p.get('label', '')}) elapsed={time.perf_counter()-_tr:.1f}s", flush=True)

        res = await execute_replay_isolated(
            events=event_list,
            model_rec=model_variant,
            strategy_rec=strat_rec,
            ensembles=ens_feed,
            metars=all_metars,
            dataset_start_utc=start_utc,
            dataset_end_utc=resolved_end,
            decision_times=None,
            strict_temporal=True,
            mos_model=None,
            recent_bias_by_station=None,
            prior_ensembles=prior_ensembles,
            prior_metars=prior_metars,
            progress_cb=_prog,
            prob_cache=None,
            book_scan=book_scan,
            book_chunk_iter_fn=lambda t: store.iter_orderbook_tick_chunks(
                ticks=t,
                file_ranges=book_scan.file_ranges,
                start_utc=resolved_start,
                end_utc=None,
                event_ids=event_ids or None,
            ),
        )
        s = res.summary
        d = s.diagnostics or {}
        pm = d.get("premarket", {})
        ent = d.get("decision_entry", {})
        st = d.get("strategy", {})
        gates = d.get("gates", {})
        print(
            f"\n[{label}] ({time.perf_counter()-tr:.1f}s) | gates={gates.get('reasons')}\n"
            f"  CONTOUR 1 Premarket ({pm.get('market_sample_count')}/{pm.get('sample_count')}): "
            f"LL={pm.get('model_log_loss')} (dLL={pm.get('delta_log_loss')}) "
            f"RPS={pm.get('model_rps')} (dRPS={pm.get('delta_rps')}) "
            f"BSS={pm.get('brier_skill_score')} TailECE={pm.get('model_tail_ece')} "
            f"PIT={pm.get('pit_mean')}/{pm.get('pit_std')}\n"
            f"  CONTOUR 1 Entry     ({ent.get('market_sample_count')}/{ent.get('sample_count')}): "
            f"dLL={ent.get('delta_log_loss')} PIT={ent.get('pit_mean')}/{ent.get('pit_std')}\n"
            f"  CONTOUR 2 ({strat_rec.strategy_version}): "
            f"TRADES={s.trade_count} fill={s.fill_rate*100:.1f}% PnL=${s.net_pnl_usd:+.2f} "
            f"DD={st.get('max_drawdown_pct'):.2f}% Sharpe={s.sharpe_ratio:+.3f} "
            f"MakerCLV30={st.get('maker_clv_30m')} TakerDrift30={st.get('taker_midpoint_drift_30m')}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ablate MOS anchors, dual-basis, and emos-student-t-v3.")
    parser.add_argument("--start-utc", default=DEFAULT_START_UTC, help="ISO-8601 UTC start (default: 2026-11-27T15:00Z).")
    parser.add_argument(
        "--strategy",
        default=DEFAULT_STRATEGY,
        help=f"Strategy version for Contour 2 check (default: {DEFAULT_STRATEGY}).",
    )
    parser.add_argument(
        "--contour1-only",
        action="store_true",
        help="Run fast Contour 1 premarket/regional/clean-station ablation (~10s after scan) without full Replay.",
    )
    args = parser.parse_args()
    asyncio.run(
        main(
            start_utc_raw=args.start_utc,
            strategy_version=args.strategy,
            contour1_only=args.contour1_only,
        )
    )
