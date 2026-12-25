"""Fast multi-variant A/B runner over baked Replay Bundles (replays/bundles/).

Usage examples:
    .\\.venv\\Scripts\\python.exe replays\\run_baked_ab.py ^
      --bundles "replays/bundles/2026-12/*" ^
      --model emos-phys-ai-v4.6.2b ^
      --strategy kelly-multi-strict-v6.3.4b ^
      --preset base_vs_no_tp

    .\\.venv\\Scripts\\python.exe replays\\run_baked_ab.py ^
      --bundles "replays/bundles/2026-12/*" ^
      --model emos-phys-ai-v4.6.2b ^
      --strategy kelly-multi-strict-v6.3.4b ^
      --variants my_variants.json ^
      --out replays/results/my_ab.json
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import glob
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import aiosqlite
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

from weather_quant.domain.models import ModelVersionRecord, StrategyVersionRecord
from weather_quant.probability.manifests import builtin_opt_in_model_manifest
from weather_quant.replay.bundle_runner import (
    load_bundle_probs,
    load_replay_bundle,
    run_replay_on_bundle,
)
from weather_quant.replay.runner import ExperimentReplayResult
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    StrategyParams,
    default_strategy_manifest,
    v6_3_4_multi_kelly_strict_manifest,
    v6_3_4b_multi_kelly_strict_manifest,
    v6_3_multi_kelly_strict_manifest,
    v6_5_0_multi_kelly_strict_manifest,
    v6_5_1_multi_kelly_strict_manifest,
    v6_5_2_multi_kelly_strict_manifest,
    v6_5_3_multi_kelly_strict_manifest,
    v6_5_4_multi_kelly_strict_manifest,
    v6_5_5_multi_kelly_strict_manifest,
)

PRESETS: dict[str, list[dict[str, Any]]] = {
    "base_vs_no_tp": [
        {"name": "base", "overrides": {}},
        {"name": "no_tp", "overrides": {"profit_take_min_profit": 1.0}},
    ],
    "exit_stage1": [
        {"name": "base", "overrides": {}},
        {"name": "no_tp", "overrides": {"profit_take_min_profit": 1.0}},
        {
            "name": "tp_96c",
            "overrides": {
                "hold_to_expiry": False,
                "enable_dynamic_take_profit": True,
                "take_profit_min_price": 0.96,
            },
        },
    ],
}


def _resolve_bundles(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if not matches and Path(pat).is_dir():
            matches = [pat]
        for m in matches:
            p = Path(m).resolve()
            if p.is_dir() and (p / "manifest.json").exists() and p not in seen:
                seen.add(p)
                out.append(p)
    return out


async def _load_model_and_strategy_readonly(
    db_path: Path,
    model_version: str,
    strategy_version: str,
) -> tuple[ModelVersionRecord, StrategyVersionRecord]:
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    db = Database(str(db_path))
    conn = await aiosqlite.connect(uri, uri=True)
    conn.row_factory = aiosqlite.Row
    db._conn = conn
    try:
        models = {m.model_version: m for m in await db.list_model_versions()}
        model_rec = models.get(model_version) or builtin_opt_in_model_manifest(model_version, models)
        if model_rec is None:
            raise ValueError(f"Unknown model_version in DB: {model_version!r}")
        strategies = {s.strategy_version: s for s in await db.list_strategy_versions()}
        strat_rec = strategies.get(strategy_version)
        if strat_rec is None:
            builtins = {
                m.strategy_version: m
                for m in (
                    default_strategy_manifest(),
                    v6_3_multi_kelly_strict_manifest(),
                    v6_3_4_multi_kelly_strict_manifest(),
                    v6_3_4b_multi_kelly_strict_manifest(),
                    v6_5_0_multi_kelly_strict_manifest(),
                    v6_5_1_multi_kelly_strict_manifest(),
                    v6_5_2_multi_kelly_strict_manifest(),
                    v6_5_3_multi_kelly_strict_manifest(),
                    v6_5_4_multi_kelly_strict_manifest(),
                    v6_5_5_multi_kelly_strict_manifest(),
                )
            }
            strat_rec = builtins.get(strategy_version)
            if strat_rec is None:
                raise ValueError(f"Unknown strategy_version: {strategy_version!r}")
        return model_rec, strat_rec
    finally:
        await conn.close()
        db._conn = None


def _build_variant_manifest(
    name: str,
    base: StrategyVersionRecord,
    overrides: dict[str, Any],
) -> StrategyVersionRecord:
    top_fields = set(StrategyVersionRecord.model_fields.keys()) - {
        "strategy_version",
        "config_json",
        "created_at_utc",
        "is_active",
    }
    param_fields = set(StrategyParams.model_fields.keys()) | {"post_only", "phases"}
    top_updates: dict[str, Any] = {"strategy_version": f"{base.strategy_version}::{name}"}
    cfg = dict(base.config_json or {})
    for k, v in overrides.items():
        if k in top_fields:
            top_updates[k] = v
        elif k in param_fields:
            cfg[k] = v
        else:
            raise ValueError(f"Unknown override {k!r} for variant {name!r}")
    top_updates["config_json"] = cfg
    variant = base.model_copy(update=top_updates)
    StrategyParams.from_manifest(variant)
    return variant


def _extract_run_row(res: ExperimentReplayResult, elapsed_s: float) -> dict[str, Any]:
    s = res.summary
    d = s.diagnostics or {}
    st = d.get("strategy", {})
    buys = sum(1 for t in res.trade_log if t.side == "BUY")
    sells = sum(1 for t in res.trade_log if t.side == "SELL")
    settled_pnl = float(st.get("settled_pnl_usd", 0.0) or 0.0)
    mk_clv = st.get("maker_clv_30m")
    if mk_clv is None:
        mk_clv = st.get("primary_clv_30m")
    if mk_clv is None:
        mk_clv = s.avg_clv
    dd = float(s.max_drawdown_usd)
    ret_dd = (s.net_pnl_usd / dd) if dd > 1e-9 else None
    wins = sum(1 for t in res.trade_log if t.actual_edge is not None and t.actual_edge > 0)
    closed = sum(1 for t in res.trade_log if t.actual_edge is not None)
    wr = (wins / closed * 100.0) if closed > 0 else None
    return {
        "raw_pnl_usd": round(s.net_pnl_usd, 6),
        "settled_pnl_usd": round(settled_pnl, 6),
        "max_dd_usd": round(dd, 6),
        "ret_over_dd": round(ret_dd, 3) if ret_dd is not None else None,
        "sharpe": round(res.sharpe_ratio, 3),
        "buys": buys,
        "sells": sells,
        "trades": len(res.trade_log),
        "orders": res.order_count,
        "filled_orders": res.filled_order_count,
        "fill_rate": round(s.fill_rate, 4),
        "wr_pct": round(wr, 1) if wr is not None else None,
        "wins": wins,
        "closed": closed,
        "maker_clv_30m": round(float(mk_clv), 6) if mk_clv is not None else None,
        "avg_clv": round(s.avg_clv, 6),
        "elapsed_s": round(elapsed_s, 2),
    }


def _fmt_signed_usd(v: float) -> str:
    return f"{'+' if v >= 0 else '-'}${abs(v):.2f}"


def _fmt_opt(v: float | None, fmt: str) -> str:
    return "—" if v is None else format(v, fmt)


def _parse_utc_bound(raw: str) -> datetime:
    text = raw.strip()
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _bundle_dir_for_window(root: Path, start: datetime, end: datetime) -> Path:
    """Mirror of replays/bake_bundle.py folder naming: <root>/YYYY-MM/<start>_to_<end>."""
    return root / start.strftime("%Y-%m") / f"{start:%Y-%m-%d}_to_{end:%Y-%m-%d}"


def _probs_ready(bdir: Path, model_rec: ModelVersionRecord, verify_hash: bool) -> tuple[Any | None, str]:
    """Return (probs, status); status is ok / missing / stale / no_prior."""
    try:
        probs = load_bundle_probs(bdir, model_rec, verify_config_hash=verify_hash)
    except FileNotFoundError:
        return None, "missing"
    except ValueError:
        return None, "stale"
    if getattr(probs, "prior_ensembles_lite", None) is None:
        return None, "no_prior"
    return probs, "ok"


def _run_bake_cli(cli_args: list[str]) -> None:
    """Run replays/bake_bundle.py in a child process (frees its RAM when done)."""
    cmd = [sys.executable, str(ROOT / "replays" / "bake_bundle.py"), *cli_args]
    print("[auto-bake] " + " ".join(cmd[1:]), flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT))
    if rc != 0:
        raise SystemExit(f"[auto-bake] bake_bundle.py failed with exit code {rc}")


def _window_dirs(start: str, end: str, chunk_days: int, root: Path) -> list[Path]:
    cur = _parse_utc_bound(start)
    stop = _parse_utc_bound(end)
    out: list[Path] = []
    while cur < stop:
        nxt = min(stop, cur + timedelta(days=max(1, chunk_days)))
        out.append(_bundle_dir_for_window(root, cur, nxt))
        cur = nxt
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast multi-variant A/B runner over baked bundles.")
    parser.add_argument("--db", default=str(ROOT / "data" / "weather_quant.db"), help="Path to SQLite DB (read-only).")
    parser.add_argument("--bundles", nargs="*", default=[], help="Bundle directories or globs.")
    parser.add_argument("--start", help="With --auto-bake: window start (YYYY-MM-DD); bundles are derived from --start/--end.")
    parser.add_argument("--end", help="With --auto-bake: window end (YYYY-MM-DD).")
    parser.add_argument("--chunk-days", type=int, default=5, help="Chunk size for --start/--end windows (default 5).")
    parser.add_argument("--bundles-root", default=str(ROOT / "replays" / "bundles"), help="Root folder of baked bundles.")
    parser.add_argument(
        "--auto-bake",
        action="store_true",
        help="Check replays/bundles/ first: bake missing 5-day segments and add only the missing/stale model layer "
        "(existing orderbook layers are never rebuilt).",
    )
    parser.add_argument("--model", required=True, help="Model version baked into the bundles.")
    parser.add_argument("--strategy", required=True, help="Base strategy version from DB or builtins.")
    parser.add_argument("--variants", help="JSON file with list of {name, overrides} objects.")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="base_vs_no_tp", help="Built-in variant matrix.")
    parser.add_argument(
        "--stale-feed-seconds",
        type=float,
        default=900.0,
        help="Replay-only stale_feed_seconds override (default 900 to match unified Dec Parquet archive cadence; "
        "pass 0 to keep the strategy manifest value without altering LIVE 30s).",
    )
    parser.add_argument("--eval-premarket", action="store_true", help="Compute Contour 1 premarket market slice (slower).")
    parser.add_argument("--skip-config-hash", action="store_true", help="Skip SHA-256 model config hash check.")
    parser.add_argument("--out", help="Optional path to save JSON report.")
    args = parser.parse_args()

    bundles_root = Path(args.bundles_root)
    if bool(args.start) != bool(args.end):
        parser.error("--start and --end must be given together")
    if not args.bundles and not args.start:
        parser.error("provide --bundles and/or --start/--end")

    # 1) Missing segments: bake the whole 5-day chunk (market layer + this model).
    if args.start:
        win_dirs = _window_dirs(args.start, args.end, args.chunk_days, bundles_root)
        missing = [d for d in win_dirs if not (d / "manifest.json").exists()]
        if missing and not args.auto_bake:
            raise SystemExit(
                "Missing bundle segments (re-run with --auto-bake): " + ", ".join(d.name for d in missing)
            )
        for d in missing:
            s, e = d.name.split("_to_")
            _run_bake_cli(["--db", args.db, "--start", s, "--end", e, "--models", args.model, "--output-root", str(bundles_root)])
        bundle_dirs = [d.resolve() for d in win_dirs]
    else:
        bundle_dirs = _resolve_bundles(args.bundles)
        if not bundle_dirs:
            raise SystemExit(f"No valid replay bundles matched: {args.bundles}")

    if args.variants:
        raw_vars = json.loads(Path(args.variants).read_text(encoding="utf-8-sig"))
        if isinstance(raw_vars, dict) and "variants" in raw_vars:
            raw_vars = raw_vars["variants"]
        variant_specs: list[dict[str, Any]] = list(raw_vars)
    else:
        variant_specs = PRESETS[args.preset]

    model_rec, base_strat = asyncio.run(
        _load_model_and_strategy_readonly(Path(args.db), args.model, args.strategy)
    )
    variants = []
    for spec in variant_specs:
        ov = dict(spec.get("overrides") or {})
        if args.stale_feed_seconds and args.stale_feed_seconds > 0 and "stale_feed_seconds" not in ov:
            ov["stale_feed_seconds"] = float(args.stale_feed_seconds)
        variants.append((str(spec["name"]), _build_variant_manifest(str(spec["name"]), base_strat, ov)))
    eff_stale_label = f"{args.stale_feed_seconds:g}s" if args.stale_feed_seconds and args.stale_feed_seconds > 0 else f"manifest({base_strat.stale_feed_seconds}s)"

    # 2) Existing segments: ensure this model's probability layer is present, fresh and complete.
    single_probs: Any | None = None
    for bdir in bundle_dirs:
        probs, status = _probs_ready(bdir, model_rec, not args.skip_config_hash)
        print(f"[check] {bdir.name} | probs_{args.model}: {status}")
        if status != "ok":
            if not args.auto_bake:
                raise SystemExit(
                    f"Bundle {bdir.name}: probability layer for {args.model} is {status}. "
                    "Re-run with --auto-bake or: python replays/bake_bundle.py "
                    f'--bundles "{bdir}" --add-model {args.model}'
                )
            _run_bake_cli(["--db", args.db, "--bundles", str(bdir), "--add-model", args.model])
            probs, status = _probs_ready(bdir, model_rec, not args.skip_config_hash)
            if status != "ok":
                raise SystemExit(f"Bundle {bdir.name}: probs still {status} after auto-bake")
        if len(bundle_dirs) == 1:
            single_probs = probs
        else:
            del probs  # keep RAM flat across multi-bundle runs

    t_all = time.perf_counter()
    by_bundle: dict[str, dict[str, dict[str, Any]]] = {}
    agg: dict[str, dict[str, Any]] = {
        name: {
            "raw_pnl_usd": 0.0,
            "settled_pnl_usd": 0.0,
            "max_dd_usd": 0.0,
            "buys": 0,
            "sells": 0,
            "orders": 0,
            "filled_orders": 0,
            "wins": 0,
            "closed": 0,
            "clv_vals": [],
            "sharpe_vals": [],
            "elapsed_s": 0.0,
        }
        for name, _ in variants
    }

    for bdir in bundle_dirs:
        t_load = time.perf_counter()
        bundle = load_replay_bundle(bdir, load_subbar=True)
        probs = (
            single_probs
            if single_probs is not None
            else load_bundle_probs(bdir, model_rec, verify_config_hash=not args.skip_config_hash)
        )
        single_probs = None
        load_s = time.perf_counter() - t_load
        print(
            f"\n[bundle] {bdir.name} | ticks={len(bundle.ticks)} | "
            f"5m={bundle.books_5m.row_count} | sub={bundle.books_subbar.row_count} | "
            f"probs={len(probs)} | load={load_s:.2f}s"
        )
        by_bundle[bdir.name] = {}

        for v_name, v_manifest in variants:
            t0 = time.perf_counter()
            res = asyncio.run(
                run_replay_on_bundle(
                    bundle=bundle,
                    model_rec=model_rec,
                    strategy_rec=v_manifest,
                    probs=probs,
                    record_audit=False,
                    eval_premarket_forecasts=args.eval_premarket,
                )
            )
            elapsed_s = time.perf_counter() - t0
            row = _extract_run_row(res, elapsed_s)
            by_bundle[bdir.name][v_name] = row

            a = agg[v_name]
            a["raw_pnl_usd"] += row["raw_pnl_usd"]
            a["settled_pnl_usd"] += row["settled_pnl_usd"]
            a["max_dd_usd"] = max(a["max_dd_usd"], row["max_dd_usd"])
            a["buys"] += row["buys"]
            a["sells"] += row["sells"]
            a["orders"] += row["orders"]
            a["filled_orders"] += row["filled_orders"]
            a["wins"] += row["wins"]
            a["closed"] += row["closed"]
            if row["maker_clv_30m"] is not None:
                a["clv_vals"].append(row["maker_clv_30m"])
            a["sharpe_vals"].append(row["sharpe"])
            a["elapsed_s"] += elapsed_s

            print(
                f"  {v_name:<18} | RawPnL {_fmt_signed_usd(row['raw_pnl_usd']):>8} | "
                f"Settled {_fmt_signed_usd(row['settled_pnl_usd']):>8} | "
                f"DD ${row['max_dd_usd']:6.2f} | "
                f"Buys={row['buys']:>3}, Sells={row['sells']:>3} | "
                f"CLV {_fmt_opt(row['maker_clv_30m'], '+.4f'):>7} | {elapsed_s:5.2f}s"
            )

        del bundle, probs
        gc.collect()
        pa.default_memory_pool().release_unused()

    total_s = time.perf_counter() - t_all
    print("\n" + "=" * 108)
    print(f"BAKED A/B SUMMARY | model={model_rec.model_version} | base={base_strat.strategy_version} | stale={eff_stale_label} | bundles={len(bundle_dirs)} | wall={total_s:.1f}s")
    print("=" * 108)
    print(f"{'Variant':<18} {'RawPnL':>9} {'Settled':>9} {'MaxDD':>8} {'Ret/DD':>7} {'Sharpe':>7} {'Buys':>5} {'Sells':>5} {'WR%':>6} {'MkCLV30':>8} {'Fill%':>6} {'Time':>6}")
    print("-" * 108)

    summary_rows: dict[str, dict[str, Any]] = {}
    for v_name, _ in variants:
        a = agg[v_name]
        ret_dd = (a["raw_pnl_usd"] / a["max_dd_usd"]) if a["max_dd_usd"] > 1e-9 else None
        avg_sh = sum(a["sharpe_vals"]) / len(a["sharpe_vals"]) if a["sharpe_vals"] else 0.0
        avg_clv = sum(a["clv_vals"]) / len(a["clv_vals"]) if a["clv_vals"] else None
        wr = (a["wins"] / a["closed"] * 100.0) if a["closed"] > 0 else None
        fill_pct = (a["filled_orders"] / a["orders"] * 100.0) if a["orders"] > 0 else 0.0
        summary_rows[v_name] = {
            "raw_pnl_usd": round(a["raw_pnl_usd"], 6),
            "settled_pnl_usd": round(a["settled_pnl_usd"], 6),
            "max_dd_usd": round(a["max_dd_usd"], 6),
            "ret_over_dd": round(ret_dd, 3) if ret_dd is not None else None,
            "avg_sharpe": round(avg_sh, 3),
            "buys": a["buys"],
            "sells": a["sells"],
            "wr_pct": round(wr, 1) if wr is not None else None,
            "maker_clv_30m": round(avg_clv, 6) if avg_clv is not None else None,
            "fill_pct": round(fill_pct, 1),
            "elapsed_s": round(a["elapsed_s"], 2),
        }
        print(
            f"{v_name:<18} {_fmt_signed_usd(a['raw_pnl_usd']):>9} {_fmt_signed_usd(a['settled_pnl_usd']):>9} "
            f"${a['max_dd_usd']:>7.2f} {_fmt_opt(ret_dd, '+.2f'):>7} {avg_sh:>+7.2f} "
            f"{a['buys']:>5d} {a['sells']:>5d} {_fmt_opt(wr, '.1f'):>6} "
            f"{_fmt_opt(avg_clv, '+.4f'):>8} {fill_pct:>5.1f}% {a['elapsed_s']:>5.1f}s"
        )

    out_path = Path(args.out) if args.out else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_version": model_rec.model_version,
            "base_strategy_version": base_strat.strategy_version,
            "stale_feed_seconds": eff_stale_label,
            "bundles": [p.name for p in bundle_dirs],
            "total_wall_s": round(total_s, 2),
            "summary": summary_rows,
            "by_bundle": by_bundle,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

