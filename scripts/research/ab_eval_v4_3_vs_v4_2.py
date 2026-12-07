"""Fast PyArrow A/B benchmark: emos-phys-ai-v4.3 vs emos-phys-ai-v4.2 vs Market on OOS Dec 2-5 archive.

Evaluates BOTH:
1. Premarket slices (FIRST_PREMARKET_TICK and LAST_PREMARKET_TICK before D0 METAR)
2. Intraday slices (Early morning 03:00-08:00 local where clear-sky cooling hurt v4.2, and Midday 10:00-14:00 local)
"""

from __future__ import annotations

import asyncio
import math
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.domain.clock import VirtualClock
from weather_quant.probability.engine import (
    EnsembleProbabilityEngine,
    build_daily_bias_observations_from_history,
    bucket_effective_bounds_c,
)
from weather_quant.probability.student_t_emos import region_of_station
from weather_quant.replay.metrics import _clip_and_normalize, _ordered_buckets
from weather_quant.replay.runner import (
    _ensure_utc,
    _metar_available_at_utc,
    _resolve_winning_bucket_index,
    _select_freshest_ensemble,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import settlement_close_utc


def _try_extract_q(ev, state):
    ordered = _ordered_buckets(ev)
    if len(ordered) < 2 or len(state) < len(ordered):
        return None
    raw_mids = []
    two_sided = 0
    for b in ordered:
        yt = state.get(b.token_id)
        if yt is None:
            return None
        bid, ask, mid, st = yt
        if st:
            return None
        has_bid = bid is not None and math.isfinite(bid) and bid > 0.0
        has_ask = ask is not None and math.isfinite(ask) and 0.0 < ask < 1.0
        if has_bid and has_ask:
            if (ask - bid) > 0.25 + 1e-9:
                return None
            raw_mids.append(0.5 * (bid + ask))
            two_sided += 1
        elif has_ask:
            if ask <= 0.12 + 1e-9:
                raw_mids.append(0.5 * ask)
            else:
                return None
        elif has_bid:
            raw_mids.append(bid)
        elif mid is not None and math.isfinite(mid) and 0.0 < mid < 1.0:
            raw_mids.append(float(mid))
        else:
            return None
    if two_sided < 1:
        return None
    s = sum(raw_mids)
    if s < 0.75 or s > 1.35:
        return None
    return _clip_and_normalize(raw_mids)


async def main() -> None:
    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    events = await db.list_weather_events(active_only=False)
    models = {m.model_version: m for m in await db.list_model_versions()}
    await db.close()

    store = ParquetArchiveStore(ROOT / "data" / "archive")
    metars = store.read_metar_observations()
    # Fast bias history via station_day (6h buckets after P0) + full-resolution Dec 2..5 ensembles
    start_dec2 = datetime(2026, 12, 2, 11, 30, tzinfo=timezone.utc)
    hist_ensembles = store.read_latest_ensemble_snapshots(dedupe_by="station_day", keep="latest")
    recent_ensembles = store.read_ensemble_snapshots(
        start_utc=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
        dedupe_by_station_fetch=True,
    )

    metars_by_icao = defaultdict(list)
    for m in metars:
        if m.is_routine and not m.raw_report.strip().upper().startswith("SPECI"):
            metars_by_icao[m.station_icao.upper()].append(m)
    for k in metars_by_icao:
        metars_by_icao[k].sort(key=_metar_available_at_utc)

    ens_by_icao = defaultdict(list)
    for e in recent_ensembles:
        ens_by_icao[e.station_icao.upper()].append(e)
    hist_ens_by_icao = defaultdict(list)
    for e in hist_ensembles:
        hist_ens_by_icao[e.station_icao.upper()].append(e)

    end_utc = max(_metar_available_at_utc(m) for m in metars)
    print(f"Loaded metars={len(metars)}, recent_ens={len(recent_ensembles)}, hist_ens={len(hist_ensembles)}", flush=True)

    target_evs = {}
    yes_tokens = set()
    for ev in events:
        close_u = settlement_close_utc(ev)
        if end_utc < close_u or start_dec2 > close_u:
            continue
        tz = ZoneInfo(ev.station.timezone)
        w_idx = _resolve_winning_bucket_index(ev, metars_by_icao[ev.station.icao.upper()], end_utc)
        if w_idx is None:
            continue
        target_evs[ev.event_id] = (ev, w_idx, tz)
        for b in ev.buckets:
            yes_tokens.add(b.token_id)

    ob_files = [
        f
        for f in sorted((ROOT / "data" / "archive").rglob("*.parquet"))
        if "orderbook" in str(f)
        and any(d in str(f) for d in ("2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05"))
    ]
    target_eids = list(target_evs.keys())
    tid_list = list(yes_tokens)
    ob_rows_by_ev = defaultdict(list)
    for f in ob_files:
        tbl = pq.read_table(
            f,
            columns=["event_id", "token_id", "best_bid", "best_ask", "midpoint", "ingested_at_utc", "is_stale"],
            filters=[("event_id", "in", target_eids), ("token_id", "in", tid_list)],
        )
        if tbl.num_rows == 0:
            continue
        for eid, tid, b_bid, b_ask, mid, ts, st in zip(
            tbl["event_id"].to_pylist(),
            tbl["token_id"].to_pylist(),
            tbl["best_bid"].to_pylist(),
            tbl["best_ask"].to_pylist(),
            tbl["midpoint"].to_pylist(),
            tbl["ingested_at_utc"].to_pylist(),
            tbl["is_stale"].to_pylist(),
        ):
            if start_dec2 <= ts <= end_utc:
                ob_rows_by_ev[eid].append((ts, tid, b_bid, b_ask, mid, st))
    for eid in ob_rows_by_ev:
        ob_rows_by_ev[eid].sort(key=lambda x: x[0])

    eng_v42 = EnsembleProbabilityEngine.from_model_config(models["emos-phys-ai-v4.2"].config_json)
    cand_ver = "emos-phys-ai-v4.3"
    print(f"Comparing emos-phys-ai-v4.2 vs {cand_ver}", flush=True)
    eng_v43 = EnsembleProbabilityEngine.from_model_config(models[cand_ver].config_json)
    bias_cache: dict[tuple, list] = {}

    slices: dict[str, list] = {
        "PM_LAST": [],
        "INTRADAY_MORNING": [],
        "INTRADAY_MIDDAY": [],
    }

    for eid, (ev, w_idx, tz) in target_evs.items():
        icao = ev.station.icao.upper()
        day_m = [
            m
            for m in metars_by_icao[icao]
            if _ensure_utc(m.observed_at_utc).astimezone(tz).date() == ev.local_date
            and _metar_available_at_utc(m) <= end_utc
        ]
        if not day_m:
            continue
        actual_c = (
            max(EnsembleProbabilityEngine.obs_settlement_temp_c(m, ev.remark_tenths_enabled) for m in day_m)
            if ev.polarity.value == "HIGHEST"
            else min(EnsembleProbabilityEngine.obs_settlement_temp_c(m, ev.remark_tenths_enabled) for m in day_m)
        )
        first_m_ts = min(_metar_available_at_utc(m) for m in day_m)
        morn_target = datetime(ev.local_date.year, ev.local_date.month, ev.local_date.day, 7, 30, tzinfo=tz).astimezone(timezone.utc)
        mid_target = datetime(ev.local_date.year, ev.local_date.month, ev.local_date.day, 12, 30, tzinfo=tz).astimezone(timezone.utc)

        state = {}
        pm_last = None
        morn_snap = None
        mid_snap = None
        for ts, tid, b_bid, b_ask, mid, st in ob_rows_by_ev.get(eid, []):
            state[tid] = (b_bid, b_ask, mid, st)
            q = _try_extract_q(ev, state)
            if q is None:
                continue
            if ts < first_m_ts:
                pm_last = (ts, q)
            elif ts <= morn_target:
                morn_snap = (ts, q)
            elif ts <= mid_target:
                mid_snap = (ts, q)
        if pm_last:
            slices["PM_LAST"].append((ev, w_idx, actual_c, tz, pm_last))
        if morn_snap:
            slices["INTRADAY_MORNING"].append((ev, w_idx, actual_c, tz, morn_snap))
        if mid_snap:
            slices["INTRADAY_MIDDAY"].append((ev, w_idx, actual_c, tz, mid_snap))

    for sname, items in slices.items():
        v42_lls, v43_lls, mkt_lls = [], [], []
        v42_maes, v43_maes, mkt_maes = [], [], []
        v42_pits, v43_pits = [], []
        reg_42, reg_43, pol_42, pol_43 = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        case_diffs = []

        for ev, w_idx, actual_c, tz, (bts, q) in items:
            icao = ev.station.icao.upper()
            cands = [s for s in ens_by_icao[icao] if _ensure_utc(s.ingested_at_utc) <= bts]
            if not cands:
                continue
            # Pick freshest full-day covering ensemble strictly <= bts (P0 rule!)
            snap = None
            for cand in reversed(cands):
                s_sel = _select_freshest_ensemble(ev, cand, None, tz)
                if s_sel is not None:
                    snap = s_sel
                    break
            if snap is None:
                continue

            dec_t = bts + timedelta(milliseconds=1)
            clock = VirtualClock(dec_t)
            intraday_m = [m for m in metars_by_icao[icao] if _metar_available_at_utc(m) < dec_t]

            def _eval(tag: str, eng: EnsembleProbabilityEngine):
                bk = (tag, icao, ev.polarity.value, ev.local_date)
                if bk not in bias_cache:
                    bias_cache[bk] = build_daily_bias_observations_from_history(
                        station=ev.station,
                        polarity=ev.polarity,
                        remark_tenths_enabled=ev.remark_tenths_enabled,
                        ensembles=[e for e in hist_ens_by_icao[icao] if _ensure_utc(e.ingested_at_utc) < dec_t],
                        metars=intraday_m,
                        before_local_date=ev.local_date,
                        window_days=eng.bias_window_days,
                        decision_time_utc=dec_t,
                        use_regional_nwp_weights=eng.use_regional_nwp_weights,
                        regional_nwp_weights=eng.regional_nwp_weights,
                        use_shadow_phys_ai=eng.use_shadow_phys_ai,
                        regional_family_weights=eng.regional_family_weights,
                        shadow_model_weights=eng.shadow_model_weights,
                        use_family_variance=eng.use_family_variance,
                        regional_het_var=eng.regional_het_var,
                        regional_family_het_var=eng.regional_family_het_var,
                        select_freshest_premarket=eng.use_freshest_premarket_bias,
                    )
                return eng.compute_probabilities(
                    station=ev.station,
                    event=ev,
                    ensemble=snap,
                    recent_bias_obs=bias_cache[bk],
                    intraday_metars=intraday_m,
                    clock=clock,
                    global_bias_obs=(),
                )

            p42_snap = _eval("v42", eng_v42)
            p43_snap = _eval("v43", eng_v43)

            ordered = _ordered_buckets(ev)
            win_bid = ev.buckets[w_idx].bucket_id
            ord_win = next(i for i, b in enumerate(ordered) if b.bucket_id == win_bid)

            def _to_ord(psnap):
                mp = {b.bucket_id: b.fair_probability for b in psnap.buckets}
                return _clip_and_normalize([mp[b.bucket_id] for b in ordered])

            p42 = _to_ord(p42_snap)
            p43 = _to_ord(p43_snap)
            ll42 = -math.log(p42[ord_win])
            ll43 = -math.log(p43[ord_win])
            llq = -math.log(q[ord_win])

            v42_lls.append(ll42)
            v43_lls.append(ll43)
            mkt_lls.append(llq)

            # Mid-bin PIT for discrete distribution
            pit42 = sum(p42[:ord_win]) + 0.5 * p42[ord_win]
            pit43 = sum(p43[:ord_win]) + 0.5 * p43[ord_win]
            v42_pits.append(pit42)
            v43_pits.append(pit43)

            bounds_ord = [bucket_effective_bounds_c(b, remark_tenths_enabled=ev.remark_tenths_enabled) for b in ordered]
            w_b = 1.11 if ev.unit == "F" else 1.0
            centers = [
                0.5 * (lo + hi) if (math.isfinite(lo) and math.isfinite(hi)) else (hi - 0.7 * w_b if math.isfinite(hi) else lo + 0.7 * w_b)
                for lo, hi, _ in bounds_ord
            ]
            v42_maes.append(abs(actual_c - sum(pi * ci for pi, ci in zip(p42, centers))))
            v43_maes.append(abs(actual_c - sum(pi * ci for pi, ci in zip(p43, centers))))
            mkt_maes.append(abs(actual_c - sum(qi * ci for qi, ci in zip(q, centers))))

            reg = region_of_station(ev.station)
            reg_42[reg].append(llq - ll42)
            reg_43[reg].append(llq - ll43)
            pol_42[ev.polarity.value].append(llq - ll42)
            pol_43[ev.polarity.value].append(llq - ll43)
            case_diffs.append((round(ll42 - ll43, 3), icao, str(ev.local_date), ev.polarity.value, round(ll42, 3), round(ll43, 3), round(llq, 3)))

        if not v42_lls:
            print(f"\n=== {sname}: no samples ===")
            continue
        m_ll = float(np.mean(mkt_lls))
        ll_42 = float(np.mean(v42_lls))
        ll_43 = float(np.mean(v43_lls))
        print(f"\n=== {sname} (n={len(v42_lls)}) ===")
        print(f"  Market LL = {m_ll:.4f} (MAE={np.mean(mkt_maes):.3f}C)")
        print(f"  v4.2   LL = {ll_42:.4f} (dLL={m_ll - ll_42:+.4f}) | MAE={np.mean(v42_maes):.3f}C | PIT={np.mean(v42_pits):.3f}")
        print(f"  v4.3   LL = {ll_43:.4f} (dLL={m_ll - ll_43:+.4f}) | MAE={np.mean(v43_maes):.3f}C | PIT={np.mean(v43_pits):.3f} | gain vs v4.2 = {ll_42 - ll_43:+.4f}")
        print("  Region dLL (v4.2 -> v4.3): " + ", ".join(
            f"{k}: {np.mean(reg_42[k]):+.4f} -> {np.mean(reg_43[k]):+.4f} (n={len(reg_42[k])})"
            for k in sorted(reg_42)
        ))
        print("  Polarity dLL (v4.2 -> v4.3): " + ", ".join(
            f"{k}: {np.mean(pol_42[k]):+.4f} -> {np.mean(pol_43[k]):+.4f} (n={len(pol_42[k])})"
            for k in sorted(pol_42)
        ))
        case_diffs.sort(reverse=True)
        print("  Top 5 Improvements (v4.2_LL - v4.3_LL):", case_diffs[:5])
        print("  Top 3 Regressions  (v4.2_LL - v4.3_LL):", case_diffs[-3:])


if __name__ == "__main__":
    asyncio.run(main())
