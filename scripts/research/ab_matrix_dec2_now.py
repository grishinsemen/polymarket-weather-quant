"""Full Shadow-Era (2026-12-02 -> now) A/B Matrix Replay: (v4.4 vs v4.6) x (v6.1.2 vs v6.3.1 vs v6.3.2).

Uses DiskProbabilityCache + single-pass orderbook chunk caching per model process so all 3 strategies
run rapidly on identical archived ticks, and exports trade/station anatomy to JSON for deep analysis.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.replay.prob_cache import DiskProbabilityCache
from weather_quant.replay.runner import execute_replay_isolated, load_replay_archive_inputs
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    v6_1_2_multi_kelly_strict_manifest,
    v6_3_1_multi_kelly_strict_manifest,
    v6_3_2_multi_kelly_strict_manifest,
    v6_3_3_multi_kelly_strict_manifest,
    v6_3_4_multi_kelly_strict_manifest,
    v6_3_4a_multi_kelly_strict_manifest,
    v6_3_5_multi_kelly_strict_manifest,
    v6_3_6_multi_kelly_strict_manifest,
    v6_3_6a_multi_kelly_strict_manifest,
    v6_3_7_multi_kelly_strict_manifest,
    v6_3_8_multi_kelly_strict_manifest,
    v6_4_0_multi_kelly_strict_manifest,
    v6_4_1_multi_kelly_strict_manifest,
)


def _fmt(v: float | None, d: int = 4, signed: bool = False) -> str:
    if v is None:
        return "   n/a"
    return f"{v:{'+' if signed else ''}.{d}f}"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="", help="Single model version (legacy)")
    parser.add_argument("--models", default="", help="Comma-separated model versions sharing one archive scan")
    parser.add_argument("--start-utc", default="2026-12-02T00:00:00+00:00")
    parser.add_argument("--end-utc", required=True, help="Exact fixed UTC end timestamp for apple-to-apple parity")
    parser.add_argument("--replay-mode", choices=("fast", "full"), default="fast")
    parser.add_argument(
        "--step-minutes",
        type=int,
        default=0,
        help="Optional coarse decision tick spacing in minutes (e.g. 30 for ~6x faster replay while keeping sub-bar fills)",
    )
    parser.add_argument(
        "--strategies",
        default="v6.1.2,v6.3.2,v6.3.3",
        help="Comma-separated strategy short names or full versions",
    )
    parser.add_argument(
        "--out-prefix",
        default="ab_matrix_dec2_subbar",
        help="Filename prefix in data/cache/",
    )
    args = parser.parse_args()

    model_names = [m.strip() for m in (args.models or args.model).split(",") if m.strip()]
    if not model_names:
        raise ValueError("Pass --model or --models")

    t0 = time.perf_counter()
    start_utc = datetime.fromisoformat(args.start_utc)
    end_utc = datetime.fromisoformat(args.end_utc)

    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    models = {m.model_version: m for m in await db.list_model_versions()}
    all_events = await db.list_weather_events(active_only=False)
    await db.close()

    min_local_date = start_utc.date()
    events = [e for e in all_events if e.local_date >= min_local_date]
    event_map = {e.event_id: e for e in events}
    event_ids = set(event_map.keys())
    v633 = v6_3_3_multi_kelly_strict_manifest(end_utc)
    v634 = v6_3_4_multi_kelly_strict_manifest(end_utc)
    v634_no_intra_70 = v633.model_copy(
        update={
            "strategy_version": "kelly-multi-strict-v6.3.4-nointra70",
            "config_json": {**v633.config_json, "forbid_intraday_buy_no": True},
        }
    )
    v634_extra4c_75 = v633.model_copy(
        update={
            "strategy_version": "kelly-multi-strict-v6.3.4-extra4c75",
            "config_json": {
                **v633.config_json,
                "intraday_buy_no_extra_edge": 0.04,
                "lowest_premarket_max_buy_no_price": 0.75,
            },
        }
    )
    strat_catalog = {
        "v6.1.2": v6_1_2_multi_kelly_strict_manifest(end_utc),
        "kelly-multi-strict-v6.1.2": v6_1_2_multi_kelly_strict_manifest(end_utc),
        "v6.3.1": v6_3_1_multi_kelly_strict_manifest(end_utc),
        "kelly-multi-strict-v6.3.1": v6_3_1_multi_kelly_strict_manifest(end_utc),
        "v6.3.2": v6_3_2_multi_kelly_strict_manifest(end_utc),
        "kelly-multi-strict-v6.3.2": v6_3_2_multi_kelly_strict_manifest(end_utc),
        "v6.3.3": v633,
        "kelly-multi-strict-v6.3.3": v633,
        "v6.3.4": v634,
        "kelly-multi-strict-v6.3.4": v634,
        "v6.3.4a": v6_3_4a_multi_kelly_strict_manifest(end_utc),
        "kelly-multi-strict-v6.3.4a": v6_3_4a_multi_kelly_strict_manifest(end_utc),
        "v6.3.4-nointra70": v634_no_intra_70,
        "v6.3.4-extra4c75": v634_extra4c_75,
        "v6.3.5": v6_3_5_multi_kelly_strict_manifest(end_utc),
        "kelly-multi-strict-v6.3.5": v6_3_5_multi_kelly_strict_manifest(end_utc),
        "v6.3.6": v6_3_6_multi_kelly_strict_manifest(end_utc),
        "kelly-multi-strict-v6.3.6": v6_3_6_multi_kelly_strict_manifest(end_utc),
        "v6.3.6a": v6_3_6a_multi_kelly_strict_manifest(end_utc),
        "kelly-multi-strict-v6.3.6a": v6_3_6a_multi_kelly_strict_manifest(end_utc),
        "v6.3.7": v6_3_7_multi_kelly_strict_manifest(end_utc),
        "kelly-multi-strict-v6.3.7": v6_3_7_multi_kelly_strict_manifest(end_utc),
        "v6.3.8": v6_3_8_multi_kelly_strict_manifest(end_utc),
        "kelly-multi-strict-v6.3.8": v6_3_8_multi_kelly_strict_manifest(end_utc),
        "v6.4.0": v6_4_0_multi_kelly_strict_manifest(end_utc),
        "kelly-multi-strict-v6.4.0": v6_4_0_multi_kelly_strict_manifest(end_utc),
        "v6.4.1": v6_4_1_multi_kelly_strict_manifest(end_utc),
        "kelly-multi-strict-v6.4.1": v6_4_1_multi_kelly_strict_manifest(end_utc),
    }
    strats = [strat_catalog[s.strip()] for s in args.strategies.split(",") if s.strip()]

    archive = ParquetArchiveStore(ROOT / "data" / "archive")
    # Load shared archive inputs once (all candidates here share use_freshest_premarket_bias=True & 45d window)
    first_model = models[model_names[0]]
    s_scan, s_ens, s_met, s_p_ens, s_p_met, s_rs, s_re = load_replay_archive_inputs(
        archive_store=archive,
        events=events,
        model_rec=first_model,
        dataset_start_utc=start_utc,
        dataset_end_utc=end_utc,
        load_prior_history=True,
    )
    print(
        f"[shared] Loaded inputs ({s_rs.isoformat()} -> {s_re.isoformat()}) in {time.perf_counter()-t0:.1f}s "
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
            include_subbar_extremes=(args.replay_mode == "fast"),
        )

    decision_times: list[datetime] | None = None
    if args.step_minutes > 0:
        step_td = timedelta(minutes=args.step_minutes)
        data_max = s_re
        if s_scan.max_ingested_at_utc is not None and s_scan.max_ingested_at_utc > data_max:
            data_max = s_scan.max_ingested_at_utc
        for e in s_ens:
            if e.ingested_at_utc > data_max:
                data_max = e.ingested_at_utc
        for m in s_met:
            if m.ingested_at_utc > data_max:
                data_max = m.ingested_at_utc
            if m.observed_at_utc > data_max:
                data_max = m.observed_at_utc
        ticks_list: list[datetime] = []
        cur = s_rs
        while cur <= data_max:
            ticks_list.append(cur)
            cur = cur + step_td
        final_tick = data_max + timedelta(milliseconds=10)
        if not ticks_list or ticks_list[-1] <= data_max:
            ticks_list.append(final_tick)
        decision_times = ticks_list
        print(f"[shared] Using coarse decision_times: {len(decision_times)} ticks ({args.step_minutes}m cadence)", flush=True)

    for mv_name in model_names:
        model_rec = models[mv_name]
        disk_cache = DiskProbabilityCache(model_rec)
        loaded_cnt = disk_cache.load()
        if loaded_cnt:
            print(f"[{mv_name}] Loaded {loaded_cnt:,} cached probabilities from {disk_cache.cache_path.name}", flush=True)
        out_report: dict[str, Any] = {
            "model_version": mv_name,
            "dataset_start_utc": s_rs.isoformat(),
            "dataset_end_utc": s_re.isoformat(),
            "replay_mode": args.replay_mode,
            "strategies": {},
        }

        for strat_rec in strats:
            sv = strat_rec.strategy_version
            ts = time.perf_counter()
            last_pct = [0]

            def _prog(
                p: dict[str, Any],
                _mv: str = mv_name,
                _sv: str = sv,
                _ts: float = ts,
                _lp: list[int] = last_pct,
            ) -> None:
                pct = int(p.get("pct", 0))
                if pct >= _lp[0] + 25:
                    _lp[0] = pct
                    print(f"  [{_mv} + {_sv}] {pct}% ({time.perf_counter()-_ts:.1f}s)", flush=True)

            res = await execute_replay_isolated(
                events=events,
                model_rec=model_rec,
                strategy_rec=strat_rec,
                ensembles=s_ens,
                metars=s_met,
                dataset_start_utc=s_rs,
                dataset_end_utc=s_re,
                decision_times=decision_times,
                strict_temporal=True,
                mos_model=None,
                recent_bias_by_station=None,
                prior_ensembles=s_p_ens,
                prior_metars=s_p_met,
                progress_cb=_prog,
                replay_mode=args.replay_mode,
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

            maker_cnt = sum(1 for t in res.trade_log if t.side == "BUY" and t.is_maker)
            taker_cnt = sum(1 for t in res.trade_log if t.side == "BUY" and not t.is_maker)
            by_pol_vol: dict[str, float] = defaultdict(float)
            by_pol_cnt: dict[str, int] = defaultdict(int)
            by_icao_cnt: dict[str, int] = defaultdict(int)
            for tr in res.trade_log:
                if tr.side != "BUY":
                    continue
                ev = event_map.get(tr.event_id)
                pol_s = ev.polarity.value if ev is not None else "UNK"
                by_pol_vol[pol_s] += tr.fill_usd
                by_pol_cnt[pol_s] += 1
                by_icao_cnt[tr.station_icao] += 1

            elapsed = time.perf_counter() - ts
            print(
                f"=== RESULT [{mv_name} + {sv}] ({elapsed:.1f}s) ===\n"
                f"  PnL={s.net_pnl_usd:+7.2f}$ ({s.net_return_pct:+5.2f}%) | MaxDD={s.max_drawdown_usd:5.2f}$ | "
                f"Sharpe={_fmt(s.sharpe_ratio, 2)} | Sortino={_fmt(st.get('sortino_ratio'), 2)}\n"
                f"  Orders={res.order_count} | Fills={s.trade_count} (MakerBuy={maker_cnt}, TakerBuy={taker_cnt}, FillRate={s.fill_rate*100:.1f}%)\n"
                f"  AvgCLV={_fmt(s.avg_clv, 4, True)} | 30mCLV={_fmt(st.get('primary_clv_30m'), 4, True)} "
                f"(Maker30m={_fmt(st.get('maker_clv_30m'), 4, True)}, Taker30m={_fmt(st.get('taker_clv_30m'), 4, True)})\n"
                f"  Pre_dLL={_fmt(pre.get('delta_log_loss'), 4, True)} (BSS={_fmt(pre.get('brier_skill_score'), 3, True)}) | "
                f"Dec_dLL={_fmt(dec.get('delta_log_loss'), 4, True)} (BSS={_fmt(dec.get('brier_skill_score'), 3, True)})\n"
                f"  Stations={st.get('profitable_stations')}/{st.get('total_traded_stations')} | "
                f"Best={st.get('best_station')} | Worst={st.get('worst_station')}\n"
                f"  BuyByPolarity={dict(by_pol_cnt)} (${ {k: round(v,2) for k,v in by_pol_vol.items()} }) | "
                f"BuyByStation={dict(sorted(by_icao_cnt.items()))}",
                flush=True,
            )

            out_report["strategies"][sv] = {
                "summary": s.model_dump(mode="json"),
                "order_count": res.order_count,
                "filled_order_count": res.filled_order_count,
                "avg_expected_edge": res.avg_expected_edge,
                "avg_actual_edge": res.avg_actual_edge,
                "maker_buy_count": maker_cnt,
                "taker_buy_count": taker_cnt,
                "buy_by_polarity": dict(by_pol_cnt),
                "buy_usd_by_polarity": {k: round(v, 4) for k, v in by_pol_vol.items()},
                "buy_by_station": dict(sorted(by_icao_cnt.items())),
                "trades": [t.model_dump(mode="json") for t in res.trade_log],
            }

        out_dir = ROOT / "data" / "cache"
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_mv = mv_name.replace(".", "_")
        out_file = out_dir / f"{args.out_prefix}_{safe_mv}.json"
        out_file.write_text(json.dumps(out_report, indent=2), encoding="utf-8")
        print(f"[{mv_name}] Saved full report -> {out_file}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
