"""Register emos-phys-ai-v4.1 (Tier 1 patch) and run A/B live Parquet comparison vs v4.

Defaults to fast Contour-1 A/B evaluation across Premarket and Intraday slices
(``Premarket``, ``Intraday All``, ``Intraday >6h``, ``Intraday <=6h``); pass
``--full-replay`` for full Contour-1 + Contour-2 isolated replay, ``--activate``
to promote ``emos-phys-ai-v4.1`` as the active model version, or ``--skip-replay``
for DB registration only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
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
    Polarity,
    StrategyVersionRecord,
    WeatherEvent,
)
from weather_quant.ml.quantile_mos import register_model_version
from weather_quant.probability.engine import (
    DailyBiasObservation,
    EnsembleProbabilityEngine,
    build_daily_bias_observations_from_history,
)
from weather_quant.probability.student_t_emos import (
    DEFAULT_REGIONAL_DEBIASED_HET_VAR,
    DEFAULT_REGIONAL_FAMILY_HET_VAR,
    DEFAULT_REGIONAL_FAMILY_WEIGHTS,
    DEFAULT_REGIONAL_NWP_WEIGHTS,
    DEFAULT_SHADOW_MODEL_WEIGHTS,
)
from weather_quant.replay.metrics import (
    BrainSliceMetrics,
    ForecastEvalObservation,
    compute_brain_slice_metrics,
    extract_market_probs,
)
from weather_quant.replay.runner import (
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
MODEL_VERSION_V4_1 = "emos-phys-ai-v4.1"


def build_v4_1_config() -> dict[str, Any]:
    """Return canonical Tier 1 configuration for emos-phys-ai-v4.1."""
    return {
        "distribution_mode": "student_t_cdf",
        "student_t_df": 6.0,
        "bias_window_days": 60,
        "bias_half_life_days": 10.0,
        "scale_half_life_days": 21.0,
        "use_regional_nwp_weights": True,
        "use_shadow_phys_ai": True,
        "use_family_variance": True,
        "align_warmstart_bias_basis": True,
        "use_robust_t_bias": True,
        "use_per_family_debias": True,
        "use_horizon_sigma_scaling": True,
        "horizon_sigma_ref_hours": 36.0,
        "horizon_sigma_floor": 0.92,
        "ai_ensemble_spread_weight": 0.25,
        "use_premarket_minutely_15": True,
        "use_censored_max": True,
        "use_intraday_nowcast": True,
        "use_v4_1_censored_max": True,
        "mos_anchor_weight": 0.15,
        "regional_nwp_weights": {k: list(v) for k, v in DEFAULT_REGIONAL_NWP_WEIGHTS.items()},
        "regional_family_weights": {k: list(v) for k, v in DEFAULT_REGIONAL_FAMILY_WEIGHTS.items()},
        "shadow_model_weights": dict(DEFAULT_SHADOW_MODEL_WEIGHTS),
        "regional_het_var": {k: list(v) for k, v in DEFAULT_REGIONAL_DEBIASED_HET_VAR.items()},
        "regional_family_het_var": {k: list(v) for k, v in DEFAULT_REGIONAL_FAMILY_HET_VAR.items()},
        "warmstart_bias_path": "data/models/emos_phys_ai_v4_warmstart_2026-11-24.json",
    }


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


def _fmt(val: float | None, digits: int = 4, signed: bool = False) -> str:
    if val is None:
        return "   n/a"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(val)


def _estimate_hours_to_peak(
    event: WeatherEvent,
    ensemble: EnsembleSnapshot,
    tick_time: datetime,
    ev_tz: timezone | ZoneInfo,
) -> float:
    day_idx = [
        idx
        for idx, ts in enumerate(ensemble.hourly_timestamps_utc)
        if _ensure_utc(ts).astimezone(ev_tz).date() == event.local_date
    ]
    if not day_idx or not ensemble.member_temps_c:
        return 12.0
    means = []
    for idx in day_idx:
        vals = [float(t[idx]) for t in ensemble.member_temps_c if len(t) > idx]
        means.append(sum(vals) / len(vals) if vals else 0.0)
    ext_pos = (
        max(range(len(means)), key=lambda i: means[i])
        if event.polarity == Polarity.HIGHEST
        else min(range(len(means)), key=lambda i: means[i])
    )
    peak_utc = _ensure_utc(ensemble.hourly_timestamps_utc[day_idx[ext_pos]])
    return (peak_utc - tick_time).total_seconds() / 3600.0


def _eval_model_on_captures(
    *,
    captures: Sequence[
        tuple[WeatherEvent, datetime, EnsembleSnapshot, dict[str, OrderBookSnapshot], list[MetarObservation], int, float]
    ],
    model_rec: ModelVersionRecord,
    ens_history_by_station: dict[str, list[EnsembleSnapshot]],
    metar_history_by_station: dict[str, list[MetarObservation]],
    station_by_icao: dict[str, Any],
) -> list[tuple[ForecastEvalObservation, int, float]]:
    engine = EnsembleProbabilityEngine.from_model_config(model_rec.config_json)
    rolling_bias_cache: dict[tuple[str, str, Any, Any], list[DailyBiasObservation]] = {}
    out: list[tuple[ForecastEvalObservation, int, float]] = []

    for event, tick_time, ens, books, station_metars, local_day_metars, hours_to_peak in captures:
        icao_ev = event.station.icao.upper()
        try:
            ev_tz: timezone | ZoneInfo = ZoneInfo(event.station.timezone)
        except Exception:
            ev_tz = timezone.utc
        tick_local_day = tick_time.astimezone(ev_tz).date()

        cache_key = (icao_ev, event.polarity.value, event.local_date, tick_local_day)
        if cache_key not in rolling_bias_cache:
            rolling_bias_cache[cache_key] = build_daily_bias_observations_from_history(
                station=event.station,
                polarity=event.polarity,
                remark_tenths_enabled=event.remark_tenths_enabled,
                ensembles=[
                    e for e in ens_history_by_station.get(icao_ev, ()) if _ensure_utc(e.ingested_at_utc) < tick_time
                ],
                metars=[
                    m for m in metar_history_by_station.get(icao_ev, ()) if _metar_available_at_utc(m) < tick_time
                ],
                before_local_date=event.local_date,
                window_days=engine.bias_window_days,
                decision_time_utc=tick_time,
                use_regional_nwp_weights=engine.use_regional_nwp_weights,
                regional_nwp_weights=engine.regional_nwp_weights,
                use_shadow_phys_ai=engine.use_shadow_phys_ai,
                regional_family_weights=engine.regional_family_weights,
                shadow_model_weights=engine.shadow_model_weights,
                use_family_variance=engine.use_family_variance,
                regional_het_var=engine.regional_het_var,
                regional_family_het_var=engine.regional_family_het_var,
                select_freshest_premarket=engine.use_freshest_premarket_bias,
            )
        bias_obs = rolling_bias_cache[cache_key]

        global_bias_obs: list[DailyBiasObservation] = []
        seen_gk: set[tuple[str, Any]] = set()
        for other_icao, other_station in station_by_icao.items():
            try:
                o_tz: timezone | ZoneInfo = ZoneInfo(other_station.timezone)
            except Exception:
                o_tz = timezone.utc
            o_day = tick_time.astimezone(o_tz).date()
            ok = (other_icao, event.polarity.value, event.local_date, o_day)
            if ok not in rolling_bias_cache:
                rolling_bias_cache[ok] = build_daily_bias_observations_from_history(
                    station=other_station,
                    polarity=event.polarity,
                    remark_tenths_enabled=event.remark_tenths_enabled,
                    ensembles=[
                        e for e in ens_history_by_station.get(other_icao, ()) if _ensure_utc(e.ingested_at_utc) < tick_time
                    ],
                    metars=[
                        m for m in metar_history_by_station.get(other_icao, ()) if _metar_available_at_utc(m) < tick_time
                    ],
                    before_local_date=event.local_date,
                    window_days=engine.bias_window_days,
                    decision_time_utc=tick_time,
                    use_regional_nwp_weights=engine.use_regional_nwp_weights,
                    regional_nwp_weights=engine.regional_nwp_weights,
                    use_shadow_phys_ai=engine.use_shadow_phys_ai,
                    regional_family_weights=engine.regional_family_weights,
                    shadow_model_weights=engine.shadow_model_weights,
                    use_family_variance=engine.use_family_variance,
                    regional_het_var=engine.regional_het_var,
                    regional_family_het_var=engine.regional_family_het_var,
                    select_freshest_premarket=engine.use_freshest_premarket_bias,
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
                model_version=model_rec.model_version,
                strict_temporal=True,
                global_bias_obs=global_bias_obs,
            )
        except (ValueError, ZoneInfoNotFoundError):
            continue

        out.append(
            (
                ForecastEvalObservation(
                    event=event,
                    prob_snapshot=snap,
                    books=books,
                    captured_at_utc=tick_time,
                    metar_count_local_day=local_day_metars,
                ),
                local_day_metars,
                hours_to_peak,
            )
        )
    return out


def _print_slice_line(model_label: str, slice_name: str, m: BrainSliceMetrics) -> None:
    pit = f"{_fmt(m.pit_mean, 3)}/{_fmt(m.pit_std, 3)}"
    print(
        f"  {model_label:<18} | {slice_name:<15} n={m.market_sample_count:4d}/{m.sample_count:4d} "
        f"dLL={_fmt(m.delta_log_loss, signed=True)} LL={_fmt(m.model_log_loss)} "
        f"Brier={_fmt(m.model_brier)} RPS={_fmt(m.model_rps)} "
        f"TailB={_fmt(m.model_tail_brier)} TailECE={_fmt(m.model_tail_ece)} PIT={pit}",
        flush=True,
    )


def _run_fast_contour1_ab(
    *,
    models_to_eval: list[tuple[str, ModelVersionRecord]],
    event_list: list[WeatherEvent],
    all_ensembles: list[EnsembleSnapshot],
    all_metars: list[MetarObservation],
    prior_ensembles: list[EnsembleSnapshot],
    prior_metars: list[MetarObservation],
    book_scan: Any,
    store: ParquetArchiveStore,
    start_utc: datetime,
    resolved_start: datetime,
    resolved_end: datetime,
) -> None:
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
    ticks = _coalesce_replay_ticks(raw_stamps, max_uncoalesced=200, min_step=timedelta(minutes=30))

    event_tz_by_id: dict[str, timezone | ZoneInfo] = {}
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

    premarket_caps: dict[
        str,
        tuple[WeatherEvent, datetime, EnsembleSnapshot, dict[str, OrderBookSnapshot], list[MetarObservation], int, float],
    ] = {}
    intraday_caps: list[
        tuple[WeatherEvent, datetime, EnsembleSnapshot, dict[str, OrderBookSnapshot], list[MetarObservation], int, float]
    ] = []
    last_intraday_ts: dict[str, datetime] = {}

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
            if not event_books or extract_market_probs(event, event_books) is None:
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
            hours_to_peak = _estimate_hours_to_peak(event, ens, tick_time, ev_tz)
            if local_day_metars == 0:
                premarket_caps[ev_id] = (
                    event,
                    tick_time,
                    ens,
                    dict(event_books),
                    list(station_metars),
                    0,
                    hours_to_peak,
                )
            else:
                prev_ts = last_intraday_ts.get(ev_id)
                if prev_ts is None or (tick_time - prev_ts) >= timedelta(hours=1):
                    last_intraday_ts[ev_id] = tick_time
                    intraday_caps.append(
                        (
                            event,
                            tick_time,
                            ens,
                            dict(event_books),
                            list(station_metars),
                            local_day_metars,
                            hours_to_peak,
                        )
                    )

    all_captures = [premarket_caps[ev.event_id] for ev in settled_events if ev.event_id in premarket_caps] + intraday_caps
    print(
        f"\n=== FAST CONTOUR-1 A/B SCORECARD ({resolved_start.date()}..{resolved_end.date()}, "
        f"settled_events={len(settled_events)}, premarket={len(premarket_caps)}, intraday={len(intraday_caps)}) ===",
        flush=True,
    )

    metrics_by_model: dict[str, dict[str, BrainSliceMetrics]] = {}
    for label, model_rec in models_to_eval:
        te = time.perf_counter()
        scored = _eval_model_on_captures(
            captures=all_captures,
            model_rec=model_rec,
            ens_history_by_station=ens_history_by_station,
            metar_history_by_station=metar_history_by_station,
            station_by_icao=station_by_icao,
        )
        pm_obs = [obs for obs, mc, _ in scored if mc == 0]
        in_all_obs = [obs for obs, mc, _ in scored if mc >= 1]
        in_early_obs = [obs for obs, mc, htp in scored if mc >= 1 and htp > 6.0]
        in_peak_obs = [obs for obs, mc, htp in scored if mc >= 1 and htp <= 6.0]

        slices = {
            "Premarket": compute_brain_slice_metrics(
                label="premarket",
                observations=pm_obs,
                winning_idx_by_event=winning_idx_by_event,
                train_end_utc=model_rec.train_end_utc,
            ),
            "Intraday All": compute_brain_slice_metrics(
                label="intraday_all",
                observations=in_all_obs,
                winning_idx_by_event=winning_idx_by_event,
                train_end_utc=model_rec.train_end_utc,
            ),
            "Intraday >6h": compute_brain_slice_metrics(
                label="intraday_early_gt6h",
                observations=in_early_obs,
                winning_idx_by_event=winning_idx_by_event,
                train_end_utc=model_rec.train_end_utc,
            ),
            "Intraday <=6h": compute_brain_slice_metrics(
                label="intraday_peak_le6h",
                observations=in_peak_obs,
                winning_idx_by_event=winning_idx_by_event,
                train_end_utc=model_rec.train_end_utc,
            ),
        }
        metrics_by_model[label] = slices
        print(f"\n[{label}] ({time.perf_counter() - te:.1f}s)", flush=True)
        for s_name in ("Premarket", "Intraday All", "Intraday >6h", "Intraday <=6h"):
            _print_slice_line(label, s_name, slices[s_name])

    if "emos-phys-ai-v4" in metrics_by_model and MODEL_VERSION_V4_1 in metrics_by_model:
        print("\n=== DELTA (emos-phys-ai-v4.1 minus emos-phys-ai-v4) ===", flush=True)
        for s_name in ("Premarket", "Intraday All", "Intraday >6h", "Intraday <=6h"):
            m4 = metrics_by_model["emos-phys-ai-v4"][s_name]
            m41 = metrics_by_model[MODEL_VERSION_V4_1][s_name]
            d_dll = (
                (m41.delta_log_loss - m4.delta_log_loss)
                if (m41.delta_log_loss is not None and m4.delta_log_loss is not None)
                else None
            )
            d_ll = (
                (m41.model_log_loss - m4.model_log_loss)
                if (m41.model_log_loss is not None and m4.model_log_loss is not None)
                else None
            )
            d_brier = (
                (m41.model_brier - m4.model_brier)
                if (m41.model_brier is not None and m4.model_brier is not None)
                else None
            )
            d_tb = (
                (m41.model_tail_brier - m4.model_tail_brier)
                if (m41.model_tail_brier is not None and m4.model_tail_brier is not None)
                else None
            )
            print(
                f"  {s_name:<15} | d(dLL)={_fmt(d_dll, signed=True)} (higher=better) "
                f"d(LL)={_fmt(d_ll, signed=True)} d(Brier)={_fmt(d_brier, signed=True)} "
                f"d(TailBrier)={_fmt(d_tb, signed=True)}",
                flush=True,
            )


async def run_registration_and_ab(
    *,
    activate: bool,
    skip_replay: bool,
    full_replay: bool,
    start_utc_raw: str,
    strategy_version: str,
) -> None:
    resolved_start = datetime.fromisoformat(start_utc_raw.replace("Z", "+00:00"))
    if resolved_start.tzinfo is None:
        resolved_start = resolved_start.replace(tzinfo=timezone.utc)
    else:
        resolved_start = resolved_start.astimezone(timezone.utc)

    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    try:
        existing = {m.model_version: m for m in await db.list_model_versions()}
        v41_cfg = build_v4_1_config()
        v41_desc = (
            "Tier 1 emos-phys-ai-v4.1: per-family debiasing + Student-t(nu=6) hl=10d, "
            "horizon sigma(hours_to_peak, floor=0.92), 82-member AI spread, premarket HRRR 15m, "
            "mos_anchor=0.15, CensoredMax t(6)+obs_noise+30m EU/Asia grid"
        )
        v41_rec = ModelVersionRecord(
            model_version=MODEL_VERSION_V4_1,
            model_type="emos_student_t",
            description=v41_desc,
            feature_schema_hash=MODEL_VERSION_V4_1,
            train_start_utc=datetime(2025, 11, 26, 0, 0, tzinfo=timezone.utc),
            train_end_utc=datetime(2026, 11, 24, 23, 59, 59, tzinfo=timezone.utc),
            brier_score=None,
            pinball_loss=None,
            config_json=v41_cfg,
            is_active=False,
            created_at_utc=datetime.now(timezone.utc),
        )
        if MODEL_VERSION_V4_1 in existing:
            await db.conn.execute(
                "UPDATE model_versions SET config_json = ?, description = ? WHERE model_version = ?",
                (json.dumps(v41_cfg), v41_desc, MODEL_VERSION_V4_1),
            )
            if activate:
                await db.conn.execute("UPDATE model_versions SET is_active = 0")
                await db.conn.execute(
                    "UPDATE model_versions SET is_active = 1 WHERE model_version = ?",
                    (MODEL_VERSION_V4_1,),
                )
            await db.conn.commit()
            print(f"Updated '{MODEL_VERSION_V4_1}' (activate={activate}).", flush=True)
            v41_rec = existing[MODEL_VERSION_V4_1].model_copy(
                update={
                    "config_json": v41_cfg,
                    "description": v41_desc,
                    "is_active": True if activate else existing[MODEL_VERSION_V4_1].is_active,
                }
            )
        else:
            await register_model_version(db, v41_rec, activate=activate)
            print(f"Registered '{MODEL_VERSION_V4_1}' (is_active={activate}).", flush=True)

        if skip_replay:
            return

        v4_rec = existing.get("emos-phys-ai-v4")
        strategies = {
            **_builtin_strategy_map(),
            **{s.strategy_version: s for s in await db.list_strategy_versions()},
        }
        strat_rec = strategies.get(strategy_version)
        if strat_rec is None:
            raise ValueError(f"Unknown strategy_version: {strategy_version!r}")
        event_list = await db.list_weather_events(active_only=False)
        event_ids = {e.event_id for e in event_list}
    finally:
        await db.close()

    models_to_eval: list[tuple[str, ModelVersionRecord]] = []
    if v4_rec is not None:
        models_to_eval.append(("emos-phys-ai-v4", v4_rec))
    models_to_eval.append((MODEL_VERSION_V4_1, v41_rec))

    store = ParquetArchiveStore(ROOT / "data" / "archive")
    store.compact_completed_partitions(
        before_date_utc=datetime.now(timezone.utc).date(),
        min_age_minutes=30.0,
    )
    t0 = time.perf_counter()
    print(f"Scanning Parquet archive (>= {resolved_start.isoformat()})...", flush=True)
    book_scan, all_ensembles, all_metars, prior_ensembles, prior_metars, start_utc, resolved_end = (
        load_replay_archive_inputs(
            archive_store=store,
            events=event_list,
            model_rec=v41_rec,
            dataset_start_utc=resolved_start,
            dataset_end_utc=None,
            load_prior_history=True,
        )
    )
    print(
        f"Loaded archive in {time.perf_counter() - t0:.1f}s: "
        f"books={book_scan.row_count:,}, ensembles={len(all_ensembles):,}, metars={len(all_metars):,} "
        f"| strategy={strat_rec.strategy_version}",
        flush=True,
    )

    if not full_replay:
        _run_fast_contour1_ab(
            models_to_eval=models_to_eval,
            event_list=event_list,
            all_ensembles=all_ensembles,
            all_metars=all_metars,
            prior_ensembles=prior_ensembles,
            prior_metars=prior_metars,
            book_scan=book_scan,
            store=store,
            start_utc=start_utc,
            resolved_start=resolved_start,
            resolved_end=resolved_end,
        )
        return

    print(f"\n=== FULL LIVE PARQUET A/B REPLAY ({resolved_start.date()}..{resolved_end.date()}) ===", flush=True)
    for label, model_rec in models_to_eval:
        tr = time.perf_counter()
        last_pct = [0]

        def _prog(p: dict[str, Any], _lbl: str = label, _tr: float = tr, _lp: list[int] = last_pct) -> None:
            pct = int(p.get("pct", 0))
            if pct >= _lp[0] + 10 or pct >= 99:
                _lp[0] = pct
                print(f"  [{_lbl}] {pct}% ({p.get('label', '')}) elapsed={time.perf_counter() - _tr:.1f}s", flush=True)

        res = await execute_replay_isolated(
            events=event_list,
            model_rec=model_rec,
            strategy_rec=strat_rec,
            ensembles=all_ensembles,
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
            f"\n[{label}] ({time.perf_counter() - tr:.1f}s) gates={gates.get('reasons')}\n"
            f"  Premarket ({pm.get('market_sample_count')}/{pm.get('sample_count')}): "
            f"dLL={_fmt(pm.get('delta_log_loss'), signed=True)} "
            f"LL={_fmt(pm.get('model_log_loss'))} "
            f"Brier={_fmt(pm.get('model_brier'))} "
            f"RPS={_fmt(pm.get('model_rps'))} "
            f"TailBrier={_fmt(pm.get('model_tail_brier'))}\n"
            f"  Entry     ({ent.get('market_sample_count')}/{ent.get('sample_count')}): "
            f"dLL={_fmt(ent.get('delta_log_loss'), signed=True)} "
            f"LL={_fmt(ent.get('model_log_loss'))} "
            f"Brier={_fmt(ent.get('model_brier'))} "
            f"RPS={_fmt(ent.get('model_rps'))} "
            f"TailBrier={_fmt(ent.get('model_tail_brier'))}\n"
            f"  Overall   : "
            f"Brier={_fmt(s.brier_score)} LogLoss={_fmt(s.log_loss)} "
            f"Trades={s.trade_count} Fill={s.fill_rate * 100:.1f}% "
            f"PnL=${s.net_pnl_usd:+.2f} DD={_fmt(st.get('max_drawdown_pct'), digits=2)}% "
            f"MakerCLV30={_fmt(st.get('maker_clv_30m'), signed=True)}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Register emos-phys-ai-v4.1 and run A/B Parquet comparison vs v4.")
    parser.add_argument("--activate", action="store_true", help="Promote emos-phys-ai-v4.1 to active.")
    parser.add_argument("--skip-replay", action="store_true", help="Register/update DB row only without evaluation.")
    parser.add_argument("--full-replay", action="store_true", help="Run full Contour-1+2 replay instead of fast Contour-1.")
    parser.add_argument("--start-utc", default=DEFAULT_START_UTC, help="ISO-8601 UTC start for Parquet scan.")
    parser.add_argument("--strategy", default=DEFAULT_STRATEGY, help=f"Strategy version (default: {DEFAULT_STRATEGY}).")
    args = parser.parse_args()
    asyncio.run(
        run_registration_and_ab(
            activate=args.activate,
            skip_replay=args.skip_replay,
            full_replay=args.full_replay,
            start_utc_raw=args.start_utc,
            strategy_version=args.strategy,
        )
    )


if __name__ == "__main__":
    main()
