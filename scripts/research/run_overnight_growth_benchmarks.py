"""Honest 5-minute (step_minutes=0) sub-bar benchmark for Overnight Growth Points 2, 3, 4 & 6.

Strictly read-only on data/weather_quant.db and data/cache/; writes isolated caches and
JSON results exclusively into .scratch/overnight-rd/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

WT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT_ROOT / "backend" / "src"))
sys.path.insert(0, str(WT_ROOT / "scripts" / "research"))

import eval_brain_only as ebo
from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.domain.models import ModelVersionRecord, StrategyVersionRecord
from weather_quant.replay.prob_cache import DiskProbabilityCache
from weather_quant.replay.runner import execute_replay_isolated, load_replay_archive_inputs
from weather_quant.strategy.engine import (
    v6_3_4_multi_kelly_strict_manifest,
    v6_3_6_multi_kelly_strict_manifest,
)

DJF_SEASON_TAU = {"DJF": 1.0712, "MAM": 0.9869, "JJA": 0.8726, "SON": 0.9077}


def build_candidates(
    models_db: dict[str, ModelVersionRecord],
    end_utc: datetime,
) -> list[tuple[ModelVersionRecord, StrategyVersionRecord]]:
    m_v462 = models_db["emos-phys-ai-v4.6.2"]
    m_v464 = models_db["emos-phys-ai-v4.6.4"]
    m_v465 = m_v462.model_copy(
        update={
            "model_version": "emos-phys-ai-v4.6.5-cand",
            "config_json": {
                **(m_v462.config_json or {}),
                "use_d1_boundary_v2": True,
                "bucket_temperature_scale_by_season": DJF_SEASON_TAU,
                "mos_sigma_shrink_strength": 0.0,
                "use_clean_direct_nwp_slots": True,
            },
            "is_active": False,
        }
    )

    s_v634 = v6_3_4_multi_kelly_strict_manifest(end_utc)
    s_v636 = v6_3_6_multi_kelly_strict_manifest(end_utc)

    def _s(base: StrategyVersionRecord, name: str, overrides: dict[str, Any]) -> StrategyVersionRecord:
        return base.model_copy(
            update={
                "strategy_version": name,
                "config_json": {**(base.config_json or {}), **overrides},
                "is_active": False,
            }
        )

    s_reprice = _s(
        s_v636,
        "v6.3.6-reprice-hyst",
        {"fix_reprice_pass_params": True, "exit_reprice_hysteresis_ticks": 3},
    )
    s_a1 = _s(
        s_reprice,
        "v6.3.6-A1-twosided",
        {"require_two_sided_buy_no": True, "max_buy_no_spread": 0.15},
    )
    s_a2 = _s(
        s_a1,
        "v6.3.6-A2-lead24h",
        {"max_premarket_lead_hours": 24.0},
    )
    s_a3 = _s(
        s_a1,
        "v6.3.6-A3-smartexit",
        {"early_exit_min_fair_floor": True, "early_exit_min_local_hour_highest": 9.0},
    )
    s_postpeak = _s(
        s_reprice,
        "v6.3.6-postpeak-lock",
        {
            "enable_buy_yes_post_peak_lock": True,
            "post_peak_highest_local_hour": 16.5,
            "post_peak_lowest_local_hour": 10.0,
            "post_peak_min_raw_prob": 0.78,
            "post_peak_min_price": 0.50,
            "post_peak_max_price": 0.88,
        },
    )
    s_cheap_flb = _s(
        s_a1,
        "v6.3.6-cheap-flb-no",
        {
            "enable_cheap_flb_buy_no": True,
            "cheap_flb_min_buy_no_price": 0.15,
            "cheap_flb_max_hours_to_peak": 12.0,
            "cheap_flb_min_edge": 0.08,
        },
    )

    return [
        (m_v462, s_v634),
        (m_v462, s_v636),
        (m_v462, s_reprice),
        (m_v462, s_a1),
        (m_v462, s_a2),
        (m_v462, s_a3),
        (m_v464, s_postpeak),
        (m_v462, s_cheap_flb),
        (m_v465, s_v634),
        (m_v465, s_reprice),
        (m_v465, s_a2),
    ]


def _fmt(v: float | None, d: int = 2, signed: bool = False) -> str:
    if v is None:
        return "n/a"
    return f"{v:{'+' if signed else ''}.{d}f}"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", choices=("dec9_13", "dec2_6"), required=True)
    args = parser.parse_args()

    if args.window == "dec9_13":
        start_utc = datetime.fromisoformat("2026-12-09T00:00:00+00:00")
        end_utc = datetime.fromisoformat("2026-12-13T14:50:00+00:00")
    else:
        start_utc = datetime.fromisoformat("2026-12-02T00:00:00+00:00")
        end_utc = datetime.fromisoformat("2026-12-06T17:10:19.233528+00:00")

    t0 = time.perf_counter()
    data_dir = ebo._resolve_main_data_dir()
    all_events, models_db = ebo.load_events_and_models_ro(data_dir / "weather_quant.db")
    base_v462 = models_db["emos-phys-ai-v4.6.2"]

    events = [e for e in all_events if e.local_date >= start_utc.date()]
    event_map = {e.event_id: e for e in events}
    event_ids = set(event_map.keys())

    archive = ParquetArchiveStore(data_dir / "archive")
    s_scan, s_ens, s_met, s_p_ens, s_p_met, s_rs, s_re = load_replay_archive_inputs(
        archive_store=archive,
        events=events,
        model_rec=base_v462,
        dataset_start_utc=start_utc,
        dataset_end_utc=end_utc,
        load_prior_history=True,
    )
    print(
        f"[{args.window}] Loaded archive ({s_rs.isoformat()} -> {s_re.isoformat()}) in {time.perf_counter()-t0:.1f}s "
        f"(books={s_scan.row_count:,}, ens={len(s_ens):,}, metars={len(s_met):,})",
        flush=True,
    )

    def _chunk_iter(ticks: list[datetime]) -> Any:
        return archive.iter_orderbook_tick_chunks(
            ticks=ticks,
            file_ranges=s_scan.file_ranges,
            start_utc=s_rs,
            end_utc=s_re,
            event_ids=event_ids,
            max_ticks_per_chunk=120,
            include_subbar_extremes=True,
        )

    scratch_dir = WT_ROOT / ".scratch" / "overnight-rd"
    prob_cache_dir = scratch_dir / "prob_cache"
    prob_cache_dir.mkdir(parents=True, exist_ok=True)
    shared_ro_cache_dir = data_dir / "cache" / "replay_probs"

    runs = build_candidates(models_db, end_utc)
    caches: dict[str, DiskProbabilityCache] = {}
    out_rows: list[dict[str, Any]] = []

    for model_rec, strat_rec in runs:
        mv = model_rec.model_version
        sv = strat_rec.strategy_version
        if mv not in caches:
            # Load read-only from main data/cache/replay_probs for v4.6.2/v4.6.4 if present, flush ONLY to worktree scratch
            dc = DiskProbabilityCache(model_rec, cache_dir=prob_cache_dir)
            loaded = dc.load()
            if loaded == 0 and mv in ("emos-phys-ai-v4.6.2", "emos-phys-ai-v4.6.4") and shared_ro_cache_dir.exists():
                ro_dc = DiskProbabilityCache(model_rec, cache_dir=shared_ro_cache_dir)
                ro_loaded = ro_dc.load()
                if ro_loaded > 0:
                    dc._store.update(ro_dc._store)
                    print(f"[{mv}] Seeded {ro_loaded:,} cached probs (read-only) from main cache", flush=True)
            elif loaded > 0:
                print(f"[{mv}] Loaded {loaded:,} cached probs from worktree scratch", flush=True)
            caches[mv] = dc
        disk_cache = caches[mv]

        ts = time.perf_counter()
        res = await execute_replay_isolated(
            events=events,
            model_rec=model_rec,
            strategy_rec=strat_rec,
            ensembles=s_ens,
            metars=s_met,
            dataset_start_utc=s_rs,
            dataset_end_utc=s_re,
            decision_times=None,
            strict_temporal=True,
            mos_model=None,
            recent_bias_by_station=None,
            prior_ensembles=s_p_ens,
            prior_metars=s_p_met,
            progress_cb=None,
            replay_mode="fast",
            prob_cache=disk_cache,
            book_scan=s_scan,
            book_chunk_iter_fn=_chunk_iter,
        )
        disk_cache.flush()

        s = res.summary
        diag = s.diagnostics or {}
        st = diag.get("strategy") or {}
        pre = diag.get("premarket") or {}
        dec = diag.get("decision_entry") or {}
        maker_yes = sum(1 for t in res.trade_log if t.side == "BUY" and t.outcome_side == "YES" and t.is_maker)
        maker_no = sum(1 for t in res.trade_log if t.side == "BUY" and t.outcome_side == "NO" and t.is_maker)
        by_pol: dict[str, int] = defaultdict(int)
        for tr in res.trade_log:
            if tr.side == "BUY":
                ev = event_map.get(tr.event_id)
                by_pol[ev.polarity.value if ev else "UNK"] += 1

        elapsed = time.perf_counter() - ts
        row = {
            "window": args.window,
            "model_version": mv,
            "strategy_version": sv,
            "elapsed_s": round(elapsed, 1),
            "net_pnl_usd": round(s.net_pnl_usd, 4),
            "settled_pnl_usd": st.get("settled_pnl_usd"),
            "open_unrealized_pnl_usd": st.get("open_unrealized_pnl_usd"),
            "settled_positions": st.get("settled_position_count"),
            "open_positions": st.get("open_position_count"),
            "bootstrap_ci95": [st.get("bootstrap_pnl_ci95_low"), st.get("bootstrap_pnl_ci95_high")],
            "bootstrap_prob_pos": st.get("bootstrap_prob_positive"),
            "max_drawdown_usd": round(s.max_drawdown_usd, 4),
            "sharpe_ratio": s.sharpe_ratio,
            "sortino_ratio": st.get("sortino_ratio"),
            "order_count": res.order_count,
            "trade_count": s.trade_count,
            "maker_buy_yes": maker_yes,
            "maker_buy_no": maker_no,
            "fill_rate": round(s.fill_rate, 6),
            "avg_clv": s.avg_clv,
            "maker_clv_30m": st.get("maker_clv_30m"),
            "pre_delta_ll": pre.get("delta_log_loss"),
            "pre_bss": pre.get("brier_skill_score"),
            "dec_delta_ll": dec.get("delta_log_loss"),
            "dec_bss": dec.get("brier_skill_score"),
            "profitable_stations": st.get("profitable_stations"),
            "total_traded_stations": st.get("total_traded_stations"),
            "buy_by_polarity": dict(by_pol),
        }
        out_rows.append(row)
        print(
            f"[{mv:24s} + {sv:22s}] ({elapsed:5.1f}s) "
            f"Net={_fmt(row['net_pnl_usd'],2,True)}$ (Set={_fmt(row['settled_pnl_usd'],2,True)}$ Open={_fmt(row['open_unrealized_pnl_usd'],2,True)}$) "
            f"DD={_fmt(row['max_drawdown_usd'],2)}$ Sh={_fmt(row['sharpe_ratio'],2,True)} "
            f"Ord={row['order_count']:4d} Trd={row['trade_count']:2d} (Y={maker_yes}/N={maker_no}) "
            f"MkCLV30={_fmt((row['maker_clv_30m'] or 0)*100 if row['maker_clv_30m'] is not None else None,2,True)}c "
            f"Pre_dLL={_fmt(row['pre_delta_ll'],4,True)} Dec_dLL={_fmt(row['dec_delta_ll'],4,True)} "
            f"St={row['profitable_stations']}/{row['total_traded_stations']}",
            flush=True,
        )

    out_path = scratch_dir / f"replay_5m_{args.window}.json"
    out_path.write_text(json.dumps(out_rows, indent=2), encoding="utf-8")
    print(f"[DONE] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
