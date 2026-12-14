"""Fast leak-free multi-horizon Brain-Only evaluator (Contour 1 + Direct NWP source audit).

Reads SQLite strictly read-only and scans Parquet orderbook midpoints once into a local
JSON cache so model ablations across 19+ days run in seconds with minimal CPU/RAM.

Usage:
    python scripts/research/eval_brain_only.py --start-date 2026-12-02 --end-date 2026-12-13
    python scripts/research/eval_brain_only.py --start-date 2026-12-09 --end-date 2026-12-13 --audit-dnwp
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import pickle
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(WORKTREE_ROOT / "backend" / "src"))

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    EnsembleSnapshot,
    MetarObservation,
    ModelVersionRecord,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.probability.engine import (
    DailyBiasObservation,
    EnsembleProbabilityEngine,
    bucket_distance,
    bucket_effective_bounds,
    build_daily_bias_observations_from_history,
    round_half_away,
    to_event_unit,
)
from weather_quant.probability.student_t_emos import (
    _parse_shadow_ts,
    extract_shadow_model_extremes_c,
    region_of_station,
)
from weather_quant.replay.metrics import compute_daily_block_bootstrap_ci

_PROB_FLOOR = 1e-4
_LOP_WEIGHTS = (0.10, 0.15, 0.25, 0.40, 0.60, 1.00)


def _resolve_main_data_dir() -> Path:
    """Resolve the shared read-only data/ directory (works both in main repo and .worktrees/*)."""
    cand = WORKTREE_ROOT / "data"
    if (cand / "weather_quant.db").exists():
        return cand
    # Inside .worktrees/<name>/ -> two levels up is main repo
    parent_cand = WORKTREE_ROOT.parents[1] / "data"
    if (parent_cand / "weather_quant.db").exists():
        return parent_cand
    raise FileNotFoundError(f"Could not locate data/weather_quant.db near {WORKTREE_ROOT}")


def load_events_and_models_ro(db_path: Path) -> tuple[list[WeatherEvent], dict[str, ModelVersionRecord]]:
    """Load WeatherEvents and ModelVersionRecords strictly read-only from SQLite."""
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    cur = conn.cursor()

    events: list[WeatherEvent] = []
    for row in cur.execute(
        """
        SELECT event_id, slug, title, url, station_json, local_date, polarity,
               remark_tenths_enabled, unit, buckets_json, fees_enabled, fee_type,
               taker_base_fee_bps, maker_base_fee_bps, neg_risk, active, discovered_at_utc
        FROM weather_events
        ORDER BY local_date, event_id
        """
    ).fetchall():
        station = Station.model_validate(json.loads(row[4]))
        buckets = [Bucket.model_validate(b) for b in json.loads(row[9])]
        events.append(
            WeatherEvent(
                event_id=row[0],
                slug=row[1],
                title=row[2],
                url=row[3],
                station=station,
                local_date=date.fromisoformat(row[5]),
                polarity=Polarity(row[6]),
                remark_tenths_enabled=bool(row[7]),
                unit=row[8],
                buckets=buckets,
                fees_enabled=bool(row[10]),
                fee_type=row[11],
                taker_base_fee_bps=int(row[12] or 0),
                maker_base_fee_bps=int(row[13] or 0),
                neg_risk=bool(row[14]),
                active=bool(row[15]),
                discovered_at_utc=datetime.fromisoformat(row[16]),
            )
        )

    models: dict[str, ModelVersionRecord] = {}
    for row in cur.execute(
        """
        SELECT model_version, model_type, description, feature_schema_hash,
               train_start_utc, train_end_utc, brier_score, pinball_loss,
               config_json, is_active, created_at_utc
        FROM model_versions
        """
    ).fetchall():
        models[row[0]] = ModelVersionRecord(
            model_version=row[0],
            model_type=row[1] or "emos",
            description=row[2] or "",
            feature_schema_hash=row[3] or "",
            train_start_utc=datetime.fromisoformat(row[4]) if row[4] else None,
            train_end_utc=datetime.fromisoformat(row[5]) if row[5] else None,
            brier_score=float(row[6]) if row[6] is not None else None,
            pinball_loss=float(row[7]) if row[7] is not None else None,
            config_json=json.loads(row[8]) if row[8] else {},
            is_active=bool(row[9]),
            created_at_utc=datetime.fromisoformat(row[10]),
        )

    conn.close()
    return events, models


def _local_day_start_utc(event: WeatherEvent) -> datetime:
    tz = ZoneInfo(event.station.timezone)
    return datetime(
        event.local_date.year, event.local_date.month, event.local_date.day, 0, 0, tzinfo=tz
    ).astimezone(timezone.utc)


def _resolve_winning_bucket_id(event: WeatherEvent, extreme_c: float) -> str | None:
    if not event.buckets:
        return None
    extreme_unit = to_event_unit(extreme_c, event.unit)
    bounds = [bucket_effective_bounds(b) for b in event.buckets]
    is_integer = any(b[2] for b in bounds)
    test_val = float(round_half_away(extreme_unit)) if is_integer else extreme_unit
    for idx, (low, high, _) in enumerate(bounds):
        if low <= test_val < high:
            return event.buckets[idx].bucket_id
    best_i = min(range(len(bounds)), key=lambda i: bucket_distance(test_val, bounds[i][0], bounds[i][1]))
    return event.buckets[best_i].bucket_id


def resolve_settled_truth(
    events: Sequence[WeatherEvent],
    metars_by_station: Mapping[str, list[MetarObservation]],
) -> dict[str, tuple[str, float]]:
    """Return {event_id: (winning_bucket_id, actual_extreme_c)} for events with full-day Routine METAR."""
    truth: dict[str, tuple[str, float]] = {}
    for ev in events:
        tz = ZoneInfo(ev.station.timezone)
        icao = ev.station.icao.strip().upper()
        day_obs: list[MetarObservation] = []
        hours_seen: set[int] = set()
        for m in metars_by_station.get(icao, ()):
            if not m.is_routine or m.raw_report.strip().upper().startswith("SPECI"):
                continue
            loc = m.observed_at_utc.astimezone(tz)
            if loc.date() == ev.local_date:
                day_obs.append(m)
                hours_seen.add(loc.hour)
        # Require substantial routine coverage (>= 18 distinct local hours) so truth is complete
        if len(hours_seen) < 18:
            continue
        temps = [
            EnsembleProbabilityEngine.obs_settlement_temp_c(m, ev.remark_tenths_enabled)
            for m in day_obs
        ]
        if not temps:
            continue
        ext_c = max(temps) if ev.polarity == Polarity.HIGHEST else min(temps)
        win_id = _resolve_winning_bucket_id(ev, ext_c)
        if win_id is not None:
            truth[ev.event_id] = (win_id, ext_c)
    return truth


def extract_or_load_market_horizon_cache(
    *,
    archive_dir: Path,
    events: Sequence[WeatherEvent],
    horizons_hours: Sequence[float],
    cache_path: Path,
) -> dict[str, dict[str, dict[str, float]]]:
    """Extract normalized CLOB midpoint distributions per (event_id, horizon_key) strictly prior to target ts.

    Returns ``{event_id: {f"h{h}": {bucket_id: norm_prob}}}``.
    """
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("version") == 1:
                data = cached.get("markets")
                if isinstance(data, dict):
                    return data
        except Exception:
            pass

    target_ts_by_event: dict[str, dict[str, float]] = {}
    min_ts = float("inf")
    max_ts = float("-inf")
    event_ids: set[str] = set()
    for ev in events:
        d0_utc = _local_day_start_utc(ev)
        ev_targets: dict[str, float] = {}
        for h in horizons_hours:
            t_u = d0_utc - timedelta(hours=float(h))
            ts_f = t_u.timestamp()
            ev_targets[f"h{h:g}"] = ts_f
            min_ts = min(min_ts, ts_f - 7200.0)
            max_ts = max(max_ts, ts_f)
        target_ts_by_event[ev.event_id] = ev_targets
        event_ids.add(ev.event_id)

    # Track latest midpoint before each target_ts: best[(event_id, hkey)][bucket_id] = (ts, mid)
    best: dict[tuple[str, str], dict[str, tuple[float, float]]] = defaultdict(dict)

    ob_root = archive_dir / "orderbook"
    part_files = sorted(ob_root.rglob("*.parquet"))
    for pfile in part_files:
        # Coarse date filter from parent dt=YYYY-MM-DD
        dt_dir = pfile.parent.name
        if dt_dir.startswith("dt="):
            try:
                d_part = date.fromisoformat(dt_dir[3:])
                p_start = datetime(d_part.year, d_part.month, d_part.day, tzinfo=timezone.utc).timestamp()
                p_end = p_start + 86400.0
                if p_end < min_ts or p_start > max_ts:
                    continue
            except ValueError:
                pass
        try:
            table = pq.read_table(
                pfile,
                columns=["event_id", "bucket_id", "midpoint", "best_bid", "best_ask", "ingested_at_utc", "is_stale"],
            )
        except Exception:
            continue
        eids = table.column("event_id").to_pylist()
        bids_col = table.column("bucket_id").to_pylist()
        mids = table.column("midpoint").to_pylist()
        bbids = table.column("best_bid").to_pylist()
        basks = table.column("best_ask").to_pylist()
        tss = table.column("ingested_at_utc").to_pylist()
        stales = table.column("is_stale").to_pylist()

        for eid, bid, mid, bbid, bask, raw_ts, is_st in zip(eids, bids_col, mids, bbids, basks, tss, stales):
            if eid not in event_ids or is_st:
                continue
            if mid is None or bbid is None or bask is None:
                continue
            if (bask - bbid) > 0.25:
                continue
            if isinstance(raw_ts, datetime):
                ts_f = raw_ts.timestamp() if raw_ts.tzinfo else raw_ts.replace(tzinfo=timezone.utc).timestamp()
            else:
                dt_p = _parse_shadow_ts(str(raw_ts))
                if dt_p is None:
                    continue
                ts_f = dt_p.timestamp()

            ev_targets = target_ts_by_event.get(eid)
            if not ev_targets:
                continue
            for hkey, t_lim in ev_targets.items():
                if t_lim - 7200.0 <= ts_f < t_lim:
                    bmap = best[(eid, hkey)]
                    prev = bmap.get(bid)
                    if prev is None or ts_f > prev[0]:
                        bmap[bid] = (ts_f, float(mid))

    markets: dict[str, dict[str, dict[str, float]]] = {}
    ev_by_id = {e.event_id: e for e in events}
    for (eid, hkey), bmap in best.items():
        ev = ev_by_id.get(eid)
        if ev is None:
            continue
        # Require >= 60% of buckets covered with reasonable overround [0.80, 1.35]
        if len(bmap) < max(3, int(0.60 * len(ev.buckets))):
            continue
        raw_sum = sum(v[1] for v in bmap.values())
        if not (0.75 <= raw_sum <= 1.40):
            continue
        norm: dict[str, float] = {}
        for b in ev.buckets:
            raw_m = bmap.get(b.bucket_id, (0.0, _PROB_FLOOR))[1]
            norm[b.bucket_id] = max(_PROB_FLOOR, raw_m)
        s = sum(norm.values())
        norm = {k: v / s for k, v in norm.items()}
        markets.setdefault(eid, {})[hkey] = norm

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"version": 1, "markets": markets}), encoding="utf-8")
    return markets


def _segment_of(ev: WeatherEvent) -> str:
    reg = region_of_station(ev.station)
    if ev.polarity == Polarity.LOWEST:
        return "US_LOWEST" if reg == "US" else "INTL_LOWEST"
    if reg == "US":
        return "US_HIGHEST"
    if reg == "EU":
        return "EU_HIGHEST"
    return "ASIA_HIGHEST"


def _lop_probs(p_mod: dict[str, float], p_mkt: dict[str, float], w: float) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in p_mod:
        pm = max(_PROB_FLOOR, float(p_mod[k]))
        pk = max(_PROB_FLOOR, float(p_mkt.get(k, _PROB_FLOOR)))
        out[k] = (pm ** w) * (pk ** (1.0 - w))
    s = sum(out.values())
    return {k: v / s for k, v in out.items()}


def _mean_tstat(vals: Sequence[float]) -> tuple[float | None, float | None]:
    n = len(vals)
    if n == 0:
        return None, None
    mu = sum(vals) / n
    if n < 2:
        return mu, None
    var = sum((x - mu) ** 2 for x in vals) / (n - 1)
    se = math.sqrt(var / n) if var > 0 else 0.0
    t = (mu / se) if se > 1e-12 else None
    return mu, t


def evaluate_model_brain_only(
    *,
    model_rec: ModelVersionRecord,
    eval_events: Sequence[WeatherEvent],
    bias_events: Sequence[WeatherEvent],
    truth: Mapping[str, tuple[str, float]],
    markets: Mapping[str, Mapping[str, dict[str, float]]],
    ensembles_by_station: Mapping[str, list[EnsembleSnapshot]],
    metars_by_station: Mapping[str, list[MetarObservation]],
    horizons_hours: Sequence[float],
) -> dict[str, Any]:
    """Run leak-free multi-horizon Brain-Only evaluation for one ModelVersionRecord."""
    engine = EnsembleProbabilityEngine.from_model_config(model_rec.config_json)
    # Pre-sort ensembles and metars by timestamp for bisect
    ens_ts_by_st: dict[str, list[float]] = {
        ic: [e.ingested_at_utc.timestamp() for e in arr] for ic, arr in ensembles_by_station.items()
    }
    met_ts_by_st: dict[str, list[float]] = {
        ic: [m.observed_at_utc.timestamp() for m in arr] for ic, arr in metars_by_station.items()
    }
    station_by_icao: dict[str, Station] = {e.station.icao.strip().upper(): e.station for e in bias_events}

    # Cache causal bias observations per (icao, polarity, local_date) using exact production builder
    rolling_bias_cache: dict[tuple[str, str, date], list[DailyBiasObservation]] = {}

    def _get_bias(st: Station, pol: Polarity, ldate: date, rmk: bool, dec_time: datetime) -> list[DailyBiasObservation]:
        ic = st.icao.strip().upper()
        ck = (ic, pol.value, ldate)
        if ck not in rolling_bias_cache:
            dec_ts = dec_time.timestamp()
            e_arr = ensembles_by_station.get(ic, [])
            e_hi = bisect.bisect_left(ens_ts_by_st.get(ic, []), dec_ts)
            m_arr = metars_by_station.get(ic, [])
            m_hi = bisect.bisect_left(met_ts_by_st.get(ic, []), dec_ts)
            rolling_bias_cache[ck] = build_daily_bias_observations_from_history(
                station=st,
                polarity=pol,
                remark_tenths_enabled=rmk,
                ensembles=e_arr[:e_hi],
                metars=m_arr[:m_hi],
                before_local_date=ldate,
                window_days=engine.bias_window_days,
                decision_time_utc=dec_time,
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
        return rolling_bias_cache[ck]

    out_by_horizon: dict[str, Any] = {}
    for h in horizons_hours:
        hkey = f"h{h:g}"
        records: list[dict[str, Any]] = []
        for ev in eval_events:
            if ev.event_id not in truth:
                continue
            win_id, actual_c = truth[ev.event_id]
            d0_utc = _local_day_start_utc(ev)
            dec_time = d0_utc - timedelta(hours=float(h))
            dec_ts = dec_time.timestamp()
            icao = ev.station.icao.strip().upper()

            e_arr = ensembles_by_station.get(icao, [])
            e_tss = ens_ts_by_st.get(icao, [])
            idx = bisect.bisect_left(e_tss, dec_ts) - 1
            if idx < 0:
                continue
            ens = e_arr[idx]
            if ens.ingested_at_utc >= dec_time:
                continue

            m_arr = metars_by_station.get(icao, [])
            m_tss = met_ts_by_st.get(icao, [])
            m_hi = bisect.bisect_left(m_tss, dec_ts)
            m_lo = bisect.bisect_left(m_tss, dec_ts - 48 * 3600.0)
            recent_metars = m_arr[m_lo:m_hi]

            s_bias = _get_bias(ev.station, ev.polarity, ev.local_date, ev.remark_tenths_enabled, dec_time)
            g_bias: list[DailyBiasObservation] = []
            for other_ic, other_st in station_by_icao.items():
                if other_ic != icao:
                    g_bias.extend(_get_bias(other_st, ev.polarity, ev.local_date, ev.remark_tenths_enabled, dec_time))

            clock = VirtualClock(dec_time)
            try:
                snap = engine.compute_probabilities(
                    station=ev.station,
                    event=ev,
                    ensemble=ens,
                    recent_bias_obs=s_bias,
                    intraday_metars=recent_metars,
                    clock=clock,
                    model_version=model_rec.model_version,
                    strict_temporal=True,
                    global_bias_obs=g_bias,
                )
            except Exception:
                continue

            p_mod = {bp.bucket_id: max(_PROB_FLOOR, float(bp.fair_probability)) for bp in snap.buckets}
            s_m = sum(p_mod.values())
            p_mod = {k: v / s_m for k, v in p_mod.items()}

            pw = p_mod.get(win_id, _PROB_FLOOR)
            ll_mod = -math.log(max(_PROB_FLOOR, pw))
            brier_mod = sum(((1.0 if bid == win_id else 0.0) - p) ** 2 for bid, p in p_mod.items())
            # Implied mean temperature in C from finite bucket bounds
            ev_b_by_id = {b.bucket_id: b for b in ev.buckets}
            w_t_num = 0.0
            w_t_den = 0.0
            for bid, p_val in p_mod.items():
                bk = ev_b_by_id.get(bid)
                if bk is None:
                    continue
                lo_c, hi_c, _ = bucket_effective_bounds(bk)
                if math.isfinite(lo_c) and math.isfinite(hi_c):
                    mid_u = 0.5 * (lo_c + hi_c)
                    mid_c = (mid_u - 32.0) * 5.0 / 9.0 if ev.unit.upper() == "F" else mid_u
                    w_t_num += p_val * mid_c
                    w_t_den += p_val
            p50 = (w_t_num / w_t_den) if w_t_den > 0.25 else None
            err_c = (p50 - actual_c) if p50 is not None else None

            mkt_dist = markets.get(ev.event_id, {}).get(hkey)
            ll_mkt: float | None = None
            brier_mkt: float | None = None
            lop_dll: dict[str, float] = {}
            if mkt_dist is not None:
                mk_w = mkt_dist.get(win_id, _PROB_FLOOR)
                ll_mkt = -math.log(max(_PROB_FLOOR, mk_w))
                brier_mkt = sum(((1.0 if bid == win_id else 0.0) - mkt_dist.get(bid, _PROB_FLOOR)) ** 2 for bid in p_mod)
                for w in _LOP_WEIGHTS:
                    lp = _lop_probs(p_mod, mkt_dist, w)
                    ll_l = -math.log(max(_PROB_FLOOR, lp.get(win_id, _PROB_FLOOR)))
                    lop_dll[f"{w:.2f}"] = ll_mkt - ll_l

            records.append(
                {
                    "event_id": ev.event_id,
                    "local_date": ev.local_date.isoformat(),
                    "station_icao": icao,
                    "polarity": ev.polarity.value,
                    "segment": _segment_of(ev),
                    "ll_mod": ll_mod,
                    "brier_mod": brier_mod,
                    "catastrophe_5pct": 1 if pw < 0.05 else 0,
                    "err_c": err_c,
                    "ll_mkt": ll_mkt,
                    "brier_mkt": brier_mkt,
                    "lop_dll": lop_dll,
                }
            )

        def _summarize(sub: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(sub)
            if n == 0:
                return {"n": 0}
            ll_m = sum(r["ll_mod"] for r in sub) / n
            br_m = sum(r["brier_mod"] for r in sub) / n
            cats = sum(r["catastrophe_5pct"] for r in sub)
            errs = [r["err_c"] for r in sub if r["err_c"] is not None]
            mae = sum(abs(e) for e in errs) / len(errs) if errs else None
            bias = sum(errs) / len(errs) if errs else None

            mkt_sub = [r for r in sub if r["ll_mkt"] is not None]
            n_mkt = len(mkt_sub)
            res: dict[str, Any] = {
                "n": n,
                "n_mkt": n_mkt,
                "model_ll": round(ll_m, 4),
                "model_brier": round(br_m, 4),
                "catastrophes_5pct": cats,
                "mae_c": round(mae, 3) if mae is not None else None,
                "bias_c": round(bias, 3) if bias is not None else None,
            }
            if n_mkt > 0:
                dlls = [r["ll_mkt"] - r["ll_mod"] for r in mkt_sub]
                mu_dll, t_dll = _mean_tstat(dlls)
                br_mkt = sum(r["brier_mkt"] for r in mkt_sub) / n_mkt
                br_mod_m = sum(r["brier_mod"] for r in mkt_sub) / n_mkt
                bss = (1.0 - br_mod_m / br_mkt) if br_mkt > 1e-9 else None
                # Calendar-day block bootstrap on daily mean ΔLL
                by_day: dict[str, list[float]] = defaultdict(list)
                for r in mkt_sub:
                    by_day[r["local_date"]].append(r["ll_mkt"] - r["ll_mod"])
                day_means = [sum(v) / len(v) for _, v in sorted(by_day.items())]
                b_lo, b_hi, b_pos = compute_daily_block_bootstrap_ci(day_means)
                # Convert summed CI back to mean CI across days
                n_days = len(day_means)
                res.update(
                    {
                        "market_ll": round(sum(r["ll_mkt"] for r in mkt_sub) / n_mkt, 4),
                        "delta_ll": round(mu_dll, 4) if mu_dll is not None else None,
                        "delta_ll_t": round(t_dll, 2) if t_dll is not None else None,
                        "bss": round(bss, 4) if bss is not None else None,
                        "boot_day_dll_ci95": (
                            [round(b_lo / n_days, 4), round(b_hi / n_days, 4)]
                            if (b_lo is not None and b_hi is not None and n_days > 0)
                            else None
                        ),
                        "boot_prob_pos": b_pos,
                    }
                )
                lop_summary: dict[str, Any] = {}
                for w in _LOP_WEIGHTS:
                    wk = f"{w:.2f}"
                    lvals = [r["lop_dll"][wk] for r in mkt_sub if wk in r["lop_dll"]]
                    lm, lt = _mean_tstat(lvals)
                    lop_summary[wk] = {"dll": round(lm, 4) if lm is not None else None, "t": round(lt, 2) if lt is not None else None}
                res["lop_curve"] = lop_summary
            return res

        segs: dict[str, list[dict[str, Any]]] = {
            "ALL": records,
            "LOWEST": [r for r in records if r["polarity"] == "LOWEST"],
            "HIGHEST": [r for r in records if r["polarity"] == "HIGHEST"],
            "US_HIGHEST": [r for r in records if r["segment"] == "US_HIGHEST"],
            "US_LOWEST": [r for r in records if r["segment"] == "US_LOWEST"],
            "INTL_HIGHEST": [r for r in records if r["segment"] in ("EU_HIGHEST", "ASIA_HIGHEST")],
            "EU_HIGHEST": [r for r in records if r["segment"] == "EU_HIGHEST"],
            "ASIA_HIGHEST": [r for r in records if r["segment"] == "ASIA_HIGHEST"],
            "INTL_LOWEST": [r for r in records if r["segment"] == "INTL_LOWEST"],
        }
        out_by_horizon[hkey] = {k: _summarize(v) for k, v in segs.items()}

    return out_by_horizon


def audit_direct_nwp_sources(
    *,
    events: Sequence[WeatherEvent],
    truth: Mapping[str, tuple[str, float]],
    ensembles_by_station: Mapping[str, list[EnsembleSnapshot]],
    horizon_hours: float = 6.0,
) -> dict[str, Any]:
    """Benchmark raw MAE/Bias of every direct_nwp & shadow source vs Routine METAR truth."""
    ens_ts_by_st: dict[str, list[float]] = {
        ic: [e.ingested_at_utc.timestamp() for e in arr] for ic, arr in ensembles_by_station.items()
    }
    errs_by_source: dict[str, list[float]] = defaultdict(list)

    def _extract_hourly(entry: Any, ldate: date, tz: ZoneInfo, pol: Polarity) -> float | None:
        if not isinstance(entry, dict):
            return None
        ts_list = entry.get("hourly_timestamps_utc")
        vals = entry.get("hourly_c")
        if not isinstance(ts_list, list) or not isinstance(vals, list):
            return None
        day_vals: list[float] = []
        day_hrs: set[int] = set()
        for rts, rv in zip(ts_list, vals):
            dt = _parse_shadow_ts(str(rts))
            if dt is None:
                continue
            loc = dt.astimezone(tz)
            if loc.date() != ldate:
                continue
            try:
                fv = float(rv)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                day_vals.append(fv)
                day_hrs.add(loc.hour)
        core = {13, 14, 15, 16} if pol == Polarity.HIGHEST else {4, 5, 6, 7}
        if len(day_hrs & core) >= 3 and len(day_vals) >= (8 if pol == Polarity.HIGHEST else 12):
            return max(day_vals) if pol == Polarity.HIGHEST else min(day_vals)
        return None

    for ev in events:
        if ev.event_id not in truth:
            continue
        _, actual_c = truth[ev.event_id]
        icao = ev.station.icao.strip().upper()
        tz = ZoneInfo(ev.station.timezone)
        dec_ts = (_local_day_start_utc(ev) - timedelta(hours=horizon_hours)).timestamp()
        e_arr = ensembles_by_station.get(icao, [])
        e_tss = ens_ts_by_st.get(icao, [])
        idx = bisect.bisect_left(e_tss, dec_ts) - 1
        if idx < 0:
            continue
        ens = e_arr[idx]
        meta = ens.metadata if isinstance(ens.metadata, dict) else {}
        seg_tag = f"{region_of_station(ev.station)}_{ev.polarity.value}"

        # Old3 mean
        day_idx = [i for i, t in enumerate(ens.hourly_timestamps_utc) if t.astimezone(tz).date() == ev.local_date]
        if len(day_idx) >= 12:
            raw_ext = [
                (max(tr[i] for i in day_idx) if ev.polarity == Polarity.HIGHEST else min(tr[i] for i in day_idx))
                for tr in ens.member_temps_c
                if len(tr) > max(day_idx)
            ]
            if raw_ext:
                old3_m = sum(raw_ext) / len(raw_ext)
                errs_by_source[f"old3_raw|{seg_tag}"].append(old3_m - actual_c)

        # Open-Meteo shadow models
        sh_ext = extract_shadow_model_extremes_c(
            ens, ev.local_date, ev.station.timezone, ev.polarity, use_v4_6_aligned_calibration=True
        )
        for mname, val in sh_ext.items():
            errs_by_source[f"om:{mname}|{seg_tag}"].append(val - actual_c)

        # Direct NWP feeds
        dnwp = meta.get("direct_nwp")
        if isinstance(dnwp, dict):
            for key in (
                "nws_gridpoints_hourly",
                "nbm_direct_hourly",
                "hrrr_direct_hourly",
                "hrrr_subh_direct_15m",
                "ecmwf_aifs_direct_hourly",
                "national_local_hourly",
            ):
                val = _extract_hourly(dnwp.get(key), ev.local_date, tz, ev.polarity)
                if val is not None:
                    errs_by_source[f"dnwp:{key}|{seg_tag}"].append(val - actual_c)
            wfo = dnwp.get("nws_wfo_minmax")
            if isinstance(wfo, dict):
                fld = "max_c_by_date" if ev.polarity == Polarity.HIGHEST else "min_c_by_date"
                raw_v = (wfo.get(fld) or {}).get(ev.local_date.isoformat())
                if raw_v is not None:
                    try:
                        errs_by_source[f"dnwp:nws_wfo_minmax|{seg_tag}"].append(float(raw_v) - actual_c)
                    except (TypeError, ValueError):
                        pass

    summary: dict[str, Any] = {}
    for key, errs in sorted(errs_by_source.items()):
        if len(errs) < 5:
            continue
        mae = sum(abs(e) for e in errs) / len(errs)
        rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
        bias = sum(errs) / len(errs)
        summary[key] = {"n": len(errs), "mae_c": round(mae, 3), "rmse_c": round(rmse, 3), "bias_c": round(bias, 3)}
    return summary


def build_contour1_candidates(base_rec: ModelVersionRecord) -> list[ModelVersionRecord]:
    """Build in-memory Contour 1 ablation candidates strictly on top of v4.6.2 (zero DB edits)."""
    base_cfg = dict(base_rec.config_json or {})
    djf_season_map = {"DJF": 1.0712, "MAM": 0.9869, "JJA": 0.8726, "SON": 0.9077}

    def _mk(name: str, overrides: dict[str, Any]) -> ModelVersionRecord:
        return base_rec.model_copy(
            update={"model_version": name, "config_json": {**base_cfg, **overrides}, "is_active": False}
        )

    return [
        base_rec,
        _mk("v4.6.2+d1v2", {"use_d1_boundary_v2": True}),
        _mk(
            "v4.6.2+djf_tau",
            {"bucket_temperature_scale_by_season": djf_season_map, "mos_sigma_shrink_strength": 0.0},
        ),
        _mk("v4.6.2+dnwp_slots", {"use_clean_direct_nwp_slots": True}),
        _mk("v4.6.2+dnwp_anchor", {"use_direct_nwp_anchor": True}),
        _mk(
            "v4.6.2+d1v2+djf+dnwp_anchor",
            {
                "use_d1_boundary_v2": True,
                "bucket_temperature_scale_by_season": djf_season_map,
                "mos_sigma_shrink_strength": 0.0,
                "use_direct_nwp_anchor": True,
            },
        ),
        _mk(
            "v4.6.2+d1v2+djf+dnwp_all",
            {
                "use_d1_boundary_v2": True,
                "bucket_temperature_scale_by_season": djf_season_map,
                "mos_sigma_shrink_strength": 0.0,
                "use_clean_direct_nwp_slots": True,
                "use_direct_nwp_anchor": True,
            },
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast multi-horizon Brain-Only evaluator")
    parser.add_argument("--start-date", default="2026-12-02")
    parser.add_argument("--end-date", default="2026-12-13")
    parser.add_argument("--horizons", default="24,12,6,1")
    parser.add_argument("--models", default="emos-phys-ai-v4.6.2")
    parser.add_argument("--suite", choices=("", "contour1"), default="")
    parser.add_argument("--audit-dnwp", action="store_true")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    t0 = time.perf_counter()
    data_dir = _resolve_main_data_dir()
    events_all, models_db = load_events_and_models_ro(data_dir / "weather_quant.db")

    d_start = date.fromisoformat(args.start_date)
    d_end = date.fromisoformat(args.end_date)
    events = [e for e in events_all if d_start <= e.local_date <= d_end]
    horizons = [float(x.strip()) for x in args.horizons.split(",") if x.strip()]

    archive = ParquetArchiveStore(data_dir / "archive")
    # Load ensembles & metars covering 7 days prior (warmstart covers 365d <= Nov 24) and cache pickle locally
    load_start = datetime(d_start.year, d_start.month, d_start.day, tzinfo=timezone.utc) - timedelta(days=7)
    load_end = datetime(d_end.year, d_end.month, d_end.day, 23, 59, 59, tzinfo=timezone.utc) + timedelta(days=2)

    scratch_dir = WORKTREE_ROOT / ".scratch" / "overnight-rd"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = scratch_dir / f"ens_met_{load_start.date()}_{d_end}.pkl"
    if pkl_path.exists():
        with pkl_path.open("rb") as fh:
            all_ens, all_met = pickle.load(fh)
    else:
        all_ens = archive.read_ensemble_snapshots(start_utc=load_start, end_utc=load_end)
        all_met = archive.read_metar_observations(start_utc=load_start, end_utc=load_end)
        with pkl_path.open("wb") as fh:
            pickle.dump((all_ens, all_met), fh, protocol=pickle.HIGHEST_PROTOCOL)

    ens_by_st: dict[str, list[EnsembleSnapshot]] = defaultdict(list)
    for e in all_ens:
        ens_by_st[e.station_icao.strip().upper()].append(e)
    for arr in ens_by_st.values():
        arr.sort(key=lambda x: x.ingested_at_utc)

    met_by_st: dict[str, list[MetarObservation]] = defaultdict(list)
    for m in all_met:
        met_by_st[m.station_icao.strip().upper()].append(m)
    for arr in met_by_st.values():
        arr.sort(key=lambda x: x.observed_at_utc)

    prior_events = [e for e in events_all if (d_start - timedelta(days=7)) <= e.local_date <= d_end]
    truth = resolve_settled_truth(prior_events, met_by_st)
    target_settled = [e for e in events if e.event_id in truth]

    cache_path = scratch_dir / f"brain_markets_{d_start}_{d_end}.json"
    markets = extract_or_load_market_horizon_cache(
        archive_dir=data_dir / "archive",
        events=target_settled,
        horizons_hours=horizons,
        cache_path=cache_path,
    )
    print(
        f"[brain-eval] Loaded {len(target_settled)} settled events ({d_start}..{d_end}), "
        f"ens={len(all_ens):,}, metars={len(all_met):,}, markets={len(markets)} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    report: dict[str, Any] = {
        "window": f"{d_start}..{d_end}",
        "settled_events": len(target_settled),
        "markets_covered": len(markets),
        "models": {},
    }

    if args.suite == "contour1":
        model_recs = build_contour1_candidates(models_db["emos-phys-ai-v4.6.2"])
    else:
        model_recs = [models_db[m.strip()] for m in args.models.split(",") if m.strip() and m.strip() in models_db]

    for mrec in model_recs:
        mv = mrec.model_version
        t1 = time.perf_counter()
        res = evaluate_model_brain_only(
            model_rec=mrec,
            eval_events=target_settled,
            bias_events=prior_events,
            truth=truth,
            markets=markets,
            ensembles_by_station=ens_by_st,
            metars_by_station=met_by_st,
            horizons_hours=horizons,
        )
        # Filter report display to target window? Wait: prior_events includes 14d prior!
        # Let's keep eval strictly on target_settled while bias uses prior_events.
        report["models"][mv] = res
        print(f"\n=== {mv} ({time.perf_counter()-t1:.1f}s) ===")
        for hk, segs in res.items():
            a = segs["ALL"]
            print(
                f"  [{hk:4s}] ALL(n={a['n']}/mkt={a.get('n_mkt',0)}): LL={a.get('model_ll')} mkt={a.get('market_ll')} "
                f"dLL={a.get('delta_ll')} (t={a.get('delta_ll_t')}, CI={a.get('boot_day_dll_ci95')}) "
                f"BSS={a.get('bss')} MAE={a.get('mae_c')}C Cats5%={a.get('catastrophes_5pct')}"
            )
            for sname in ("LOWEST", "INTL_HIGHEST", "US_HIGHEST"):
                s = segs[sname]
                if s.get("n_mkt", 0) > 0:
                    lop15 = (s.get("lop_curve") or {}).get("0.15", {})
                    print(
                        f"    {sname:12s}(n={s['n']:3d}/mkt={s['n_mkt']:3d}): dLL={s.get('delta_ll')} (t={s.get('delta_ll_t')}) "
                        f"LOP15={lop15.get('dll')} (t={lop15.get('t')}) MAE={s.get('mae_c')}C Bias={s.get('bias_c')}C Cats5%={s.get('catastrophes_5pct')}"
                    )

    if args.audit_dnwp:
        dnwp_audit = audit_direct_nwp_sources(
            events=target_settled,
            truth=truth,
            ensembles_by_station=ens_by_st,
            horizon_hours=6.0,
        )
        report["direct_nwp_audit"] = dnwp_audit
        print("\n=== Direct NWP & Shadow Source Accuracy (h=6h before local midnight) ===")
        for k, v in sorted(dnwp_audit.items(), key=lambda kv: (kv[0].split("|")[1], kv[1]["mae_c"])):
            print(f"  {k:48s}: n={v['n']:3d}, MAE={v['mae_c']:.3f}C, RMSE={v['rmse_c']:.3f}C, Bias={v['bias_c']:+.3f}C")

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[DONE] Saved report -> {out_p}")


if __name__ == "__main__":
    main()
