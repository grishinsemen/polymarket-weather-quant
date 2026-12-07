"""In-memory OOS Brain ablation on Dec 2-5: v4.2 vs v4.3 vs v4.4 candidate configs."""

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
sys.path.insert(0, str(ROOT / "scripts"))

from train_and_register_v4_4 import build_v4_4_config, fit_v4_4_parameters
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

    smw, rfw, rfhv, _ = fit_v4_4_parameters()

    candidates: dict[str, EnsembleProbabilityEngine] = {
        "v4.2": EnsembleProbabilityEngine.from_model_config(models["emos-phys-ai-v4.2"].config_json),
        "v4.3": EnsembleProbabilityEngine.from_model_config(models["emos-phys-ai-v4.3"].config_json),
        "v4.4_full(hz=1,mw=.2,sh=.15)": EnsembleProbabilityEngine.from_model_config(
            build_v4_4_config(smw, rfw, rfhv, use_horizon_family_weights=True, mos_anchor_weight=0.20, mos_sigma_shrink_strength=0.15)
        ),
        "v4.4_nosh(hz=1,mw=.2,sh=0)": EnsembleProbabilityEngine.from_model_config(
            build_v4_4_config(smw, rfw, rfhv, use_horizon_family_weights=True, mos_anchor_weight=0.20, mos_sigma_shrink_strength=0.0)
        ),
        "v4.4_nohz(hz=0,mw=.2,sh=0)": EnsembleProbabilityEngine.from_model_config(
            build_v4_4_config(smw, rfw, rfhv, use_horizon_family_weights=False, mos_anchor_weight=0.20, mos_sigma_shrink_strength=0.0)
        ),
    }

    store = ParquetArchiveStore(ROOT / "data" / "archive")
    metars = store.read_metar_observations()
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

    slices: dict[str, list] = {"PM_LAST": [], "INTRADAY_MORNING": [], "INTRADAY_MIDDAY": []}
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

    bias_cache: dict[tuple, list] = {}
    for sname, items in slices.items():
        lls = defaultdict(list)
        maes = defaultdict(list)
        pits = defaultdict(list)
        reg_dll = {k: defaultdict(list) for k in candidates}
        pol_dll = {k: defaultdict(list) for k in candidates}
        mkt_lls = []

        for ev, w_idx, actual_c, tz, (bts, q) in items:
            icao = ev.station.icao.upper()
            cands = [s for s in ens_by_icao[icao] if _ensure_utc(s.ingested_at_utc) <= bts]
            if not cands:
                continue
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
            ordered = _ordered_buckets(ev)
            win_bid = ev.buckets[w_idx].bucket_id
            ord_win = next(i for i, b in enumerate(ordered) if b.bucket_id == win_bid)
            bounds_ord = [bucket_effective_bounds_c(b, remark_tenths_enabled=ev.remark_tenths_enabled) for b in ordered]
            w_b = 1.11 if ev.unit == "F" else 1.0
            centers = [
                0.5 * (lo + hi) if (math.isfinite(lo) and math.isfinite(hi)) else (hi - 0.7 * w_b if math.isfinite(hi) else lo + 0.7 * w_b)
                for lo, hi, _ in bounds_ord
            ]
            llq = -math.log(q[ord_win])
            mkt_lls.append(llq)
            reg = region_of_station(ev.station)
            pol = ev.polarity.value

            for tag, eng in candidates.items():
                bk = ("v42" if tag == "v4.2" else ("v43" if tag == "v4.3" else "v44"), icao, pol, ev.local_date)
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
                psnap = eng.compute_probabilities(
                    station=ev.station,
                    event=ev,
                    ensemble=snap,
                    recent_bias_obs=bias_cache[bk],
                    intraday_metars=intraday_m,
                    clock=clock,
                    global_bias_obs=(),
                )
                mp = {b.bucket_id: b.fair_probability for b in psnap.buckets}
                p_ord = _clip_and_normalize([mp[b.bucket_id] for b in ordered])
                ll = -math.log(p_ord[ord_win])
                lls[tag].append(ll)
                pits[tag].append(sum(p_ord[:ord_win]) + 0.5 * p_ord[ord_win])
                maes[tag].append(abs(actual_c - sum(pi * ci for pi, ci in zip(p_ord, centers))))
                reg_dll[tag][reg].append(llq - ll)
                pol_dll[tag][pol].append(llq - ll)

        m_ll = float(np.mean(mkt_lls))
        print(f"\n=== {sname} (n={len(mkt_lls)}, Mkt LL={m_ll:.4f}) ===")
        for tag in candidates:
            ll_m = float(np.mean(lls[tag]))
            regs = ", ".join(f"{r}={np.mean(reg_dll[tag][r]):+.3f}" for r in sorted(reg_dll[tag]))
            pols = ", ".join(f"{p}={np.mean(pol_dll[tag][p]):+.3f}" for p in sorted(pol_dll[tag]))
            print(f"  {tag:28s}: LL={ll_m:.4f} (dLL={m_ll - ll_m:+.4f}) | MAE={np.mean(maes[tag]):.3f}C | PIT={np.mean(pits[tag]):.3f} | [{regs}] | [{pols}]")


if __name__ == "__main__":
    asyncio.run(main())
