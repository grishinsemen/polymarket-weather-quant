"""Bake reusable 5-day 5m Replay Bundles under replays/bundles/YYYY-MM/<start>_to_<end>/.

Usage examples:
    # Bake one 5-day chunk (market + model probabilities; reuses data/cache/replay_probs/)
    .\\.venv\\Scripts\\python.exe replays\\bake_bundle.py --start 2026-12-02 --end 2026-12-07 --models emos-phys-ai-v4.6.2b

    # Slice and bake consecutive 5-day chunks with RAM cleanup between chunks
    .\\.venv\\Scripts\\python.exe replays\\bake_bundle.py --start 2026-12-02 --end 2026-12-17 --chunk-days 5 --models emos-phys-ai-v4.6.2b

    # Add ONLY a new model's probabilities into existing bundles (orderbooks untouched)
    .\\.venv\\Scripts\\python.exe replays\\bake_bundle.py --bundles "replays/bundles/2026-12/*" --add-model emos-phys-ai-v4.6.2c
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import glob
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import aiosqlite
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.domain.models import ModelVersionRecord, WeatherEvent
from weather_quant.probability.manifests import builtin_opt_in_model_manifest
from weather_quant.ml.quantile_mos import load_mos_provider_for_version
from weather_quant.replay.bundle_runner import bake_bundle_probs, bake_replay_bundle
from weather_quant.replay.prob_cache import DEFAULT_PROB_CACHE_DIR
from weather_quant.replay.runner import load_replay_archive_inputs
from weather_quant.storage.database import Database


def _parse_utc_bound(raw: str) -> datetime:
    text = raw.strip()
    if len(text) == 10:
        d = date.fromisoformat(text)
        return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _bundle_dir_for_window(output_root: Path, start_utc: datetime, end_utc: datetime) -> Path:
    ym = start_utc.strftime("%Y-%m")
    name = f"{start_utc.strftime('%Y-%m-%d')}_to_{end_utc.strftime('%Y-%m-%d')}"
    return output_root / ym / name


async def _load_db_metadata_readonly(
    db_path: Path,
    model_names: list[str],
    *,
    need_events: bool,
) -> tuple[list[WeatherEvent], dict[str, tuple[ModelVersionRecord, object | None]]]:
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    db = Database(str(db_path))
    conn = await aiosqlite.connect(uri, uri=True)
    conn.row_factory = aiosqlite.Row
    db._conn = conn
    try:
        all_models = {m.model_version: m for m in await db.list_model_versions()}
        resolved_models: dict[str, tuple[ModelVersionRecord, object | None]] = {}
        for mv in model_names:
            rec = all_models.get(mv) or builtin_opt_in_model_manifest(mv, all_models)
            if rec is None:
                raise ValueError(f"Unknown model_version in DB: {mv!r}")
            provider = await load_mos_provider_for_version(db, mv)
            mos_model = provider.mos_model if provider is not None else None
            resolved_models[mv] = (rec, mos_model)
        events = await db.list_weather_events(active_only=False) if need_events else []
        return events, resolved_models
    finally:
        await conn.close()
        db._conn = None


def _resolve_bundle_globs(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if not matches:
            p = Path(pat)
            if p.is_dir():
                matches = [str(p)]
        for m in matches:
            p = Path(m).resolve()
            if p.is_dir() and (p / "manifest.json").exists() and p not in seen:
                seen.add(p)
                out.append(p)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Bake reusable 5m Replay Bundles.")
    parser.add_argument("--db", default=str(ROOT / "data" / "weather_quant.db"), help="Path to SQLite DB (opened read-only).")
    parser.add_argument("--archive-dir", default=str(ROOT / "data" / "archive"), help="Path to Parquet archive dir.")
    parser.add_argument("--output-root", default=str(ROOT / "replays" / "bundles"), help="Root directory for baked bundles.")
    parser.add_argument("--prob-cache-dir", default=str(ROOT / DEFAULT_PROB_CACHE_DIR), help="Path to existing replay_probs cache.")
    parser.add_argument("--start", help="Start UTC date/datetime (YYYY-MM-DD or ISO8601).")
    parser.add_argument("--end", help="End UTC date/datetime (YYYY-MM-DD or ISO8601).")
    parser.add_argument("--chunk-days", type=int, default=0, help="If >0, slice [start, end) into N-day chunks.")
    parser.add_argument("--bundle-name", help="Optional explicit folder name for a single chunk.")
    parser.add_argument("--models", nargs="*", default=[], help="Model versions to bake alongside market layers.")
    parser.add_argument("--bundles", nargs="*", default=[], help="Existing bundle dirs/globs for --add-model.")
    parser.add_argument("--add-model", help="Add probabilities for a single model to existing --bundles.")
    parser.add_argument("--subbar-mode", choices=("extremes", "all"), default="extremes", help="Sub-bar rows to store.")
    parser.add_argument("--tick-step-seconds", type=int, default=300, help="Replay bar spacing in seconds (default 300 = 5m).")
    parser.add_argument("--max-ticks-per-chunk", type=int, default=180, help="Chunk size while streaming raw Parquet files.")
    parser.add_argument("--no-prob-cache", action="store_true", help="Do not read or write data/cache/replay_probs.")
    parser.add_argument("--no-flush-prob-cache", action="store_true", help="Read existing prob_cache without modifying it.")
    args = parser.parse_args()

    db_path = Path(args.db)
    archive_store = ParquetArchiveStore(Path(args.archive_dir))
    output_root = Path(args.output_root)
    prob_cache_dir = Path(args.prob_cache_dir)

    if args.add_model:
        if not args.bundles:
            parser.error("--add-model requires --bundles")
        bundle_dirs = _resolve_bundle_globs(args.bundles)
        if not bundle_dirs:
            raise SystemExit(f"No valid replay bundles matched: {args.bundles}")
        _, resolved_models = asyncio.run(
            _load_db_metadata_readonly(db_path, [args.add_model], need_events=False)
        )
        model_rec, mos_model = resolved_models[args.add_model]
        for bdir in bundle_dirs:
            t0 = time.perf_counter()
            rep = bake_bundle_probs(
                bdir,
                model_rec,
                mos_model=mos_model,
                archive_store=archive_store,
                strict_temporal=True,
                prob_cache_dir=prob_cache_dir,
                reuse_disk_cache=not args.no_prob_cache,
                flush_disk_cache=(not args.no_prob_cache and not args.no_flush_prob_cache),
                progress_fn=lambda msg: print(msg, flush=True),
            )
            dt = time.perf_counter() - t0
            print(
                f"[add-model] {bdir.name} | {rep['model_version']} | "
                f"keys={rep['keys']} (cache_hits={rep['cache_hits']}, computed={rep['computed']}) | {dt:.1f}s",
                flush=True,
            )
            gc.collect()
            pa.default_memory_pool().release_unused()
        return 0

    if not args.start or not args.end:
        parser.error("Provide --start and --end (or --bundles with --add-model).")

    total_start = _parse_utc_bound(args.start)
    total_end = _parse_utc_bound(args.end)
    if total_end <= total_start:
        raise SystemExit("--end must be strictly after --start")

    windows: list[tuple[datetime, datetime]] = []
    if args.chunk_days and args.chunk_days > 0:
        cur = total_start
        step = timedelta(days=int(args.chunk_days))
        while cur < total_end:
            nxt = min(total_end, cur + step)
            windows.append((cur, nxt))
            cur = nxt
    else:
        windows.append((total_start, total_end))

    events, resolved_models = asyncio.run(
        _load_db_metadata_readonly(db_path, list(args.models), need_events=True)
    )
    model_pairs = [resolved_models[mv] for mv in args.models]
    # Use widest bias_window_days across requested models when loading prior history
    bias_ref_model = (
        max(
            (pair[0] for pair in model_pairs),
            key=lambda m: int((m.config_json or {}).get("bias_window_days", (m.config_json or {}).get("bias_days", 45))),
        )
        if model_pairs
        else ModelVersionRecord(
            model_version="market-only",
            model_type="baseline",
            description="Market-only bundle bake reference",
            feature_schema_hash="none",
            config_json={"bias_window_days": 60},
            created_at_utc=total_start,
        )
    )

    for w_start, w_end in windows:
        t0 = time.perf_counter()
        if args.bundle_name and len(windows) == 1:
            out_dir = output_root / w_start.strftime("%Y-%m") / args.bundle_name
        else:
            out_dir = _bundle_dir_for_window(output_root, w_start, w_end)

        # Restrict events tightly to those potentially active around [w_start, w_end]
        pad_lo = (w_start - timedelta(days=2)).date()
        pad_hi = (w_end + timedelta(days=2)).date()
        window_events = [e for e in events if pad_lo <= e.local_date <= pad_hi]

        print(f"[bake] {out_dir.name} | window={w_start.isoformat()}..{w_end.isoformat()} | events={len(window_events)}", flush=True)
        book_scan, ensembles, metars, prior_ens, prior_met, resolved_start, resolved_end = load_replay_archive_inputs(
            archive_store=archive_store,
            events=window_events,
            model_rec=bias_ref_model,
            dataset_start_utc=w_start,
            dataset_end_utc=w_end,
            load_prior_history=True,
        )
        manifest = bake_replay_bundle(
            output_dir=out_dir,
            events=window_events,
            ensembles=ensembles,
            metars=metars,
            prior_ensembles=prior_ens,
            prior_metars=prior_met,
            dataset_start_utc=resolved_start,
            dataset_end_utc=resolved_end,
            archive_store=archive_store,
            book_scan=book_scan,
            tick_step_seconds=args.tick_step_seconds,
            subbar_mode=args.subbar_mode,
            models=model_pairs,  # type: ignore[arg-type]
            strict_temporal=True,
            prob_cache_dir=prob_cache_dir,
            reuse_disk_cache=not args.no_prob_cache,
            flush_disk_cache=(not args.no_prob_cache and not args.no_flush_prob_cache),
            max_ticks_per_chunk=args.max_ticks_per_chunk,
            progress_fn=lambda msg: print(msg, flush=True),
        )
        dt = time.perf_counter() - t0
        disk_mb = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file()) / (1024 * 1024)
        print(
            f"[done] {out_dir} | ticks={manifest['tick_count']} | "
            f"5m_rows={manifest['books_5m_rows']} | sub_rows={manifest['books_subbar_rows']} "
            f"(raw={manifest['book_scan_row_count']}) | size={disk_mb:.1f} MB | {dt:.1f}s",
            flush=True,
        )
        for rep in manifest.get("model_reports", []):
            print(
                f"       prob {rep['model_version']}: keys={rep['keys']} "
                f"(cache_hits={rep['cache_hits']}, computed={rep['computed']})",
                flush=True,
            )
        del book_scan, ensembles, metars, prior_ens, prior_met, manifest
        gc.collect()
        pa.default_memory_pool().release_unused()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
