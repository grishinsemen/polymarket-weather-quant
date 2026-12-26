"""Live traffic-light pre-flight checker: one glance, one light per component.

Run:  .\\.venv\\Scripts\\python.exe scripts\\live_health.py

Green  = healthy and actually feeding the active brain
Yellow = late / degraded coverage / elevated memory
Red    = missing, broken, wrong collection, or silent fallback risk
Read-only: never writes to the DB or archive.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "weather_quant.db"
ARCHIVE = ROOT / "data" / "archive"
API = "http://127.0.0.1:8000/api/health"

# ---- per-feed "normal" refresh windows (green inside window, yellow up to 2x) ----
H = timedelta(hours=1)
M = timedelta(minutes=1)
WINDOWS = {
    "Order books (CLOB)": 10 * M,
    "METAR": 45 * M,
    "Open-Meteo ensemble (ECMWF/GFS/ICON)": 8 * H,
    "Shadow models (phys/AI)": 8 * H,
    "WeatherNext 3 (Earth Engine)": 3 * H,
    "MOSMIX": 8 * H,
    "TAF anchor": 8 * H,
    "Brain probabilities (active model)": 30 * M,
    "Strategy cycle (active strategy)": 60 * M,
}
WN3_INIT_GREEN_AGE = 14 * H
WN3_INIT_YELLOW_AGE = 24 * H
DIRECT_NWP_DEFAULT_WINDOW = 12 * H  # fallback for newly added direct_nwp feeds
DIRECT_NWP_WINDOWS: dict[str, timedelta] = {
    # 1-hourly US feeds (HRRR, NBM, NWS) and active local hourly feed
    "hrrr_direct_hourly": 4 * H,
    "hrrr_s3_cycle": 4 * H,
    "hrrr_subh_direct_15m": 4 * H,
    "hrrr_subh_s3_cycle": 4 * H,
    "nbm_direct_hourly": 4 * H,
    "nbm_s3_cycle": 4 * H,
    "nbm_v51_minmax": 4 * H,
    "nws_gridpoints_hourly": 4 * H,
    "nws_wfo_minmax": 4 * H,
    "national_local_hourly": 4 * H,
    # 3-hourly regional feeds (ICON-D2, ICON-CH1, RRFS)
    "dwd_icon_d2_cycle": 6 * H,
    "meteoswiss_icon_ch1_hourly": 6 * H,
    "rrfs_s3_cycle": 6 * H,
    "rrfs_direct_tmax_hourly": 6 * H,
    "rrfs_direct_tmin_hourly": 6 * H,
    # 6-hourly / ~8h feeds
    "ecmwf_aifs_direct_cycle": 8 * H,
    "ecmwf_aifs_direct_hourly": 8 * H,
    "metno_locationforecast_hourly": 8 * H,
    # 12-hourly global feeds & event-driven intraday lead
    "ecmwf_ifs_direct_mn2t3": 12 * H,
    "ecmwf_ifs_direct_mx2t3": 12 * H,
    "ecmwf_ifs_extremes_cycle": 12 * H,
    "intraday_lead_0p1c": 12 * H,
}
WN3_REQUIRED_COLLECTION = "weathernext_3_0_0_0p05deg"


def _direct_nwp_window(key: str) -> timedelta:
    return DIRECT_NWP_WINDOWS.get(key, DIRECT_NWP_DEFAULT_WINDOW)

GREEN, YELLOW, RED, GRAY, CYAN, BOLD, RESET = (
    "\033[92m",
    "\033[93m",
    "\033[91m",
    "\033[90m",
    "\033[96m",
    "\033[1m",
    "\033[0m",
)
BADGES = {
    GREEN: f"{GREEN}[ OK ]{RESET}",
    YELLOW: f"{YELLOW}[WARN]{RESET}",
    RED: f"{RED}[FAIL]{RESET}",
    GRAY: f"{GRAY}[ -- ]{RESET}",
}
WIDTH = 76
DOT = "\u25cf"


def _setup_windows_console() -> bool:
    """Enable VT colors, UTF-8, and Consolas TrueType font on Win32 conhost.
    Returns True if Unicode bullets (●) and box-drawing chars are safe to render."""
    if os.name != "nt":
        return True
    if os.environ.get("WT_SESSION") or os.environ.get("TERM_PROGRAM") or os.environ.get("VSCODE_PID"):
        os.system("")
        return True
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleOutputCP(65001)
        h_out = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        if not h_out or h_out == -1:
            return True
        mode = ctypes.c_ulong()
        if not kernel32.GetConsoleMode(h_out, ctypes.byref(mode)):
            return True  # redirected / ConPTY / pipe
        kernel32.SetConsoleMode(h_out, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING

        class _COORD(ctypes.Structure):
            _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]

        class _CONSOLE_FONT_INFOEX(ctypes.Structure):
            _fields_ = [
                ("cbSize", ctypes.c_ulong),
                ("nFont", ctypes.c_ulong),
                ("dwFontSize", _COORD),
                ("FontFamily", ctypes.c_uint),
                ("FontWeight", ctypes.c_uint),
                ("FaceName", ctypes.c_wchar * 32),
            ]

        info = _CONSOLE_FONT_INFOEX()
        info.cbSize = ctypes.sizeof(info)
        if kernel32.GetCurrentConsoleFontEx(h_out, False, ctypes.byref(info)):
            cur = info.FaceName.lower()
            if any(f in cur for f in ("consolas", "jetbrains", "cascadia")):
                return True
            info.nFont = 0
            info.dwFontSize = _COORD(0, max(16, int(info.dwFontSize.Y or 16)))
            info.FontFamily = 54  # FF_MODERN | TMPF_TRUETYPE | TMPF_VECTOR | TMPF_FIXED_PITCH
            info.FontWeight = 400
            info.FaceName = "Consolas"
            if kernel32.SetCurrentConsoleFontEx(h_out, False, ctypes.byref(info)):
                verify = _CONSOLE_FONT_INFOEX()
                verify.cbSize = ctypes.sizeof(verify)
                if kernel32.GetCurrentConsoleFontEx(h_out, False, ctypes.byref(verify)):
                    return "consolas" in verify.FaceName.lower()
        return False
    except Exception:
        return False


def _badge(colour: str, unicode_ok: bool) -> str:
    if unicode_ok:
        return f"{colour}{DOT}{RESET}"
    return BADGES.get(colour, f"{GRAY}[ ?? ]{RESET}")


def _section(title: str, unicode_ok: bool) -> str:
    dash = "\u2500" if unicode_ok else "-"
    prefix = f"  {dash * 2} {title} "
    fill = dash * max(0, WIDTH - len(prefix))
    return f"{GRAY}{prefix}{fill}{RESET}"


def _print_row(name: str, colour: str, detail: str, unicode_ok: bool) -> None:
    badge = _badge(colour, unicode_ok)
    gap = "  "
    suffix = f"  {colour}({detail}){RESET}" if detail else ""
    print(f"  {badge}{gap}{name}{suffix}")


def _utc(s):
    if s is None:
        return None
    if isinstance(s, datetime):
        return s if s.tzinfo else s.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _fmt_age(td: timedelta) -> str:
    secs = max(0, int(td.total_seconds()))
    if secs < 120:
        return f"{secs}s"
    mins = secs // 60
    if mins < 120:
        return f"{mins}m"
    return f"{mins / 60:.1f}h"


def light(latest: datetime | None, window: timedelta, now: datetime) -> tuple[str, str]:
    if latest is None:
        return RED, "no data"
    age = now - latest
    if age <= window:
        return GREEN, ""
    if age <= 2 * window:
        return YELLOW, f"late {_fmt_age(age)}"
    return RED, f"stale {_fmt_age(age)}"


def _worst(a: tuple[str, str], b: tuple[str, str]) -> tuple[str, str]:
    rank = {GREEN: 0, GRAY: 1, YELLOW: 2, RED: 3}
    c1, r1 = a
    c2, r2 = b
    if rank.get(c2, 0) > rank.get(c1, 0):
        return c2, r2
    if rank.get(c2, 0) == rank.get(c1, 0) and r1 and r2 and r1 != r2:
        return c1, f"{r1}; {r2}"
    return c1, r1 or r2


def _coverage_status(fresh_count: int, expected_count: int, label: str = "stations") -> tuple[str, str]:
    if expected_count <= 0:
        return GREEN, ""
    ratio = fresh_count / expected_count
    if ratio >= 0.75:
        return GREEN, ""
    if ratio >= 0.40:
        return YELLOW, f"{fresh_count}/{expected_count} {label}"
    return RED, f"{fresh_count}/{expected_count} {label}"


def _db() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True, timeout=10)


def _scalar(cur, sql, args=()):
    row = cur.execute(sql, args).fetchone()
    return row[0] if row else None


def _uvicorn_rss_gb() -> float | None:
    try:
        import psutil

        mem = max(
            (
                p.memory_info().rss
                for p in psutil.process_iter(["name", "cmdline"])
                if "uvicorn" in " ".join(p.info.get("cmdline") or [])
            ),
            default=None,
        )
        return mem / 1024**3 if mem is not None else None
    except Exception:
        pass

    if os.name == "nt":
        try:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'weather_quant\\.api\\.app' } "
                    "| Measure-Object -Property WorkingSetSize -Maximum).Maximum",
                ],
                capture_output=True,
                text=True,
                timeout=8,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            raw = proc.stdout.strip()
            if proc.returncode == 0 and raw:
                return float(raw) / 1024**3
        except Exception:
            return None
    return None


def _recent_ensemble_rows(now: datetime):
    """Yield (station_icao, fetched_at, metadata dict) from the last 3 UTC day partitions."""
    import pyarrow.parquet as pq

    root = ARCHIVE / "ensemble"
    days = sorted([p for p in root.glob("dt=*") if p.is_dir()])[-3:]
    cutoff = now - timedelta(hours=48)
    for d in days:
        for f in sorted(d.rglob("*.parquet")):
            try:
                tbl = pq.read_table(
                    f,
                    columns=["station_icao", "fetched_at_utc", "ingested_at_utc", "metadata_json"],
                )
            except Exception:
                continue
            for r in tbl.to_pylist():
                ts = _utc(r.get("ingested_at_utc") or r.get("fetched_at_utc"))
                if ts is None or ts < cutoff:
                    continue
                md = r["metadata_json"]
                try:
                    md = json.loads(md) if isinstance(md, str) else (md or {})
                except Exception:
                    md = {}
                yield str(r.get("station_icao") or "").upper(), ts, md


def _check_orderbooks(now: datetime) -> tuple[str, str]:
    import pyarrow.parquet as pq

    ob_root = ARCHIVE / "orderbook"
    days = sorted([p for p in ob_root.glob("dt=*") if p.is_dir()])
    if not days:
        return RED, "no archive"
    files = sorted(days[-1].rglob("*.parquet"))
    if not files:
        return RED, "empty day dir"
    latest_file = max(files, key=lambda p: p.stat().st_mtime)
    tbl = pq.read_table(latest_file, columns=["ingested_at_utc", "is_stale"])
    if tbl.num_rows == 0:
        return RED, "empty snapshot"
    timestamps = [_utc(v) for v in tbl.column("ingested_at_utc").to_pylist()]
    t_ob = max((t for t in timestamps if t is not None), default=None)
    st = light(t_ob, WINDOWS["Order books (CLOB)"], now)
    stale_flags = [bool(v) for v in tbl.column("is_stale").to_pylist() if v is not None]
    if stale_flags:
        stale_ratio = sum(stale_flags) / len(stale_flags)
        if stale_ratio > 0.50:
            st = _worst(st, (RED, f"{int(stale_ratio * 100)}% stale books"))
        elif stale_ratio > 0.20:
            st = _worst(st, (YELLOW, f"{int(stale_ratio * 100)}% stale books"))
    return st


def check_all() -> tuple[list[tuple[str, str, str]], str, str]:
    now = datetime.now(timezone.utc)
    out: list[tuple[str, str, str]] = []
    model = ""
    strat = ""

    # 0. Backend API alive
    api_ok = False
    for _ in range(2):
        try:
            with urllib.request.urlopen(API, timeout=10) as r:
                payload = json.loads(r.read().decode("utf-8"))
                api_ok = payload.get("status") == "ok"
            break
        except Exception:
            continue
    out.append(("Backend API", GREEN if api_ok else RED, "" if api_ok else "unreachable"))

    # 1. DB-based checks & active brain requirements
    active_stations: set[str] = set()
    params: dict = {}
    model = ""
    strat = ""
    try:
        conn = _db()
        cur = conn.cursor()
        paused = _scalar(cur, "SELECT value FROM strategy_state WHERE key='operator_paused'")
        pause_ok = str(paused) in ("0", "None")
        out.append(("Operator pause OFF", GREEN if pause_ok else RED, "" if pause_ok else "PAUSED"))

        row = cur.execute(
            "SELECT model_version, config_json FROM model_versions WHERE is_active=1"
        ).fetchone()
        model = str(row[0]) if row else ""
        if row and row[1]:
            try:
                params = json.loads(row[1]) if isinstance(row[1], str) else (row[1] or {})
            except Exception:
                params = {}
        strat = str(_scalar(cur, "SELECT strategy_version FROM strategy_versions WHERE is_active=1") or "")

        # Warmstart files required by the active brain
        missing_files: list[str] = []
        ws_path = params.get("warmstart_bias_path")
        if ws_path and not (ROOT / str(ws_path)).is_file():
            missing_files.append(Path(str(ws_path)).name)
        wn3_required = bool(params.get("enable_wn3_gee_overlay"))
        if wn3_required:
            wn3_ws = params.get("wn3_gee_warmstart_path")
            if not wn3_ws or not (ROOT / str(wn3_ws)).is_file():
                missing_files.append(Path(str(wn3_ws or "wn3_warmstart")).name)
        out.append((
            "Active brain warmstarts",
            RED if missing_files else GREEN,
            f"missing: {', '.join(missing_files)}" if missing_files else "",
        ))

        active_stations = {
            str(r[0]).upper()
            for r in cur.execute("SELECT DISTINCT station_icao FROM weather_events WHERE active=1").fetchall()
            if r[0]
        }

        t_pred = _utc(_scalar(cur, "SELECT MAX(computed_at_utc) FROM predictions WHERE model_version=?", (model,)))
        pred_st = light(t_pred, WINDOWS["Brain probabilities (active model)"], now)
        pred_stations = _scalar(
            cur,
            "SELECT COUNT(DISTINCT station_icao) FROM predictions WHERE model_version=? AND computed_at_utc>=?",
            (model, (now - 2 * H).isoformat()),
        ) or 0
        if active_stations and pred_stations > 0:
            pred_st = _worst(pred_st, _coverage_status(int(pred_stations), len(active_stations)))
        out.append(("Brain probabilities (active model)", *pred_st))

        t_aud = _utc(_scalar(cur, "SELECT MAX(created_at_utc) FROM strategy_audit_log WHERE strategy_version=?", (strat,)))
        out.append(("Strategy cycle (active strategy)", *light(t_aud, WINDOWS["Strategy cycle (active strategy)"], now)))

        # Routine METAR only (per domain rule: ignore SPECI)
        t_metar_obs = _utc(_scalar(cur, "SELECT MAX(observed_at_utc) FROM metar_observations WHERE is_routine=1"))
        metar_st = light(t_metar_obs, WINDOWS["METAR"], now)
        if active_stations:
            metar_3h = _scalar(
                cur,
                "SELECT COUNT(DISTINCT station_icao) FROM metar_observations "
                "WHERE is_routine=1 AND observed_at_utc>=?",
                ((now - 3 * H).isoformat(),),
            ) or 0
            metar_st = _worst(metar_st, _coverage_status(int(metar_3h), len(active_stations)))
        out.append(("METAR (routine)", *metar_st))
        conn.close()
    except Exception as exc:
        wn3_required = False
        out.append(("Database readable", RED, f"{type(exc).__name__}: {str(exc)[:60]}"))

    # 2. Order book archive (timestamp + stale ratio, not just file mtime)
    try:
        out.append(("Order books (CLOB)", *_check_orderbooks(now)))
    except Exception as exc:
        out.append(("Order books (CLOB)", RED, f"{type(exc).__name__}: {str(exc)[:60]}"))

    # 3. Feeds embedded in ensemble snapshots (freshness + content + station coverage)
    latest: dict[str, datetime | None] = {
        "Open-Meteo ensemble (ECMWF/GFS/ICON)": None,
        "Shadow models (phys/AI)": None,
        "WeatherNext 3 (Earth Engine)": None,
        "MOSMIX": None,
        "TAF anchor": None,
    }
    seen_stations: dict[str, set[str]] = {k: set() for k in latest}
    fresh_stations: dict[str, set[str]] = {k: set() for k in latest}

    wn3_latest_init: datetime | None = None
    wn3_bad_col_stations: set[str] = set()
    wn3_empty_stations: set[str] = set()
    wn3_fresh_cutoff = now - WINDOWS["WeatherNext 3 (Earth Engine)"]

    direct_latest: dict[str, datetime] = {}
    direct_seen_stations: dict[str, set[str]] = {}
    direct_fresh_stations: dict[str, set[str]] = {}
    direct_errors: dict[str, int] = {}

    def _bump(key: str, st_icao: str, ts: datetime | None):
        if st_icao:
            seen_stations[key].add(st_icao)
        if ts is not None and (latest[key] is None or ts > latest[key]):
            latest[key] = ts
        if ts is not None and st_icao and (now - ts) <= WINDOWS[key]:
            fresh_stations[key].add(st_icao)

    try:
        for st_icao, ts, md in _recent_ensemble_rows(now):
            _bump("Open-Meteo ensemble (ECMWF/GFS/ICON)", st_icao, ts)

            sm = md.get("shadow_models")
            if isinstance(sm, dict) and (sm.get("highres") or sm.get("ensembles")):
                sm_ts = _utc(sm.get("fetched_at_utc")) or ts
                _bump("Shadow models (phys/AI)", st_icao, sm_ts)

            if md.get("mosmix_high_c") is not None or md.get("mosmix_extreme_c") is not None:
                _bump("MOSMIX", st_icao, ts)
            if md.get("taf_high_c") is not None or md.get("taf_extreme_c") is not None:
                _bump("TAF anchor", st_icao, ts)

            wn3 = md.get("weathernext3_gee")
            if isinstance(wn3, dict) and wn3:
                cid = str(wn3.get("collection_id") or "")
                fts = _utc(wn3.get("fetched_at_utc"))
                has_temps = bool(wn3.get("hourly_temp_c") or wn3.get("daily_extremes_c"))
                init_dt = _utc(wn3.get("init_time_utc"))
                if WN3_REQUIRED_COLLECTION not in cid:
                    if st_icao and fts and fts >= wn3_fresh_cutoff:
                        wn3_bad_col_stations.add(st_icao)
                elif not has_temps:
                    if st_icao and fts and fts >= wn3_fresh_cutoff:
                        wn3_empty_stations.add(st_icao)
                elif fts is not None:
                    _bump("WeatherNext 3 (Earth Engine)", st_icao, fts)
                    if init_dt is not None and (wn3_latest_init is None or init_dt > wn3_latest_init):
                        wn3_latest_init = init_dt

            for k, v in (md.get("direct_nwp") or {}).items():
                if st_icao:
                    direct_seen_stations.setdefault(k, set()).add(st_icao)
                else:
                    direct_seen_stations.setdefault(k, set())
                if not isinstance(v, dict):
                    continue
                if v.get("error"):
                    direct_errors[k] = direct_errors.get(k, 0) + 1
                fts = _utc(v.get("fetched_at_utc"))
                if fts is not None:
                    if k not in direct_latest or fts > direct_latest[k]:
                        direct_latest[k] = fts
                    if st_icao and (now - fts) <= _direct_nwp_window(k):
                        direct_fresh_stations.setdefault(k, set()).add(st_icao)

        shadow_required = bool(params.get("use_shadow_phys_ai", True))
        for name in latest:
            st = light(latest[name], WINDOWS[name], now)
            expected = len(active_stations) if (
                name in ("Open-Meteo ensemble (ECMWF/GFS/ICON)", "WeatherNext 3 (Earth Engine)")
                and active_stations
            ) else len(seen_stations[name])
            st = _worst(st, _coverage_status(len(fresh_stations[name]), expected))

            if name == "WeatherNext 3 (Earth Engine)":
                if wn3_bad_col_stations:
                    st = _worst(st, (RED, f"wrong collection ({len(wn3_bad_col_stations)} st)"))
                if wn3_empty_stations:
                    st = _worst(st, (RED, f"empty payload ({len(wn3_empty_stations)} st)"))
                if wn3_latest_init is not None:
                    init_age = now - wn3_latest_init
                    if init_age > WN3_INIT_YELLOW_AGE:
                        st = _worst(st, (RED, f"init {_fmt_age(init_age)} old"))
                    elif init_age > WN3_INIT_GREEN_AGE:
                        st = _worst(st, (YELLOW, f"init {_fmt_age(init_age)} old"))
                if not wn3_required and st[0] == RED:
                    st = (GRAY, "not enabled in active model")
            elif name == "Shadow models (phys/AI)" and not shadow_required and st[0] == RED:
                st = (GRAY, "not enabled in active model")

            out.append((name, *st))

        for k in sorted(direct_seen_stations):
            st = light(direct_latest.get(k), _direct_nwp_window(k), now)
            expected = len(direct_seen_stations[k])
            if expected > 0:
                st = _worst(st, _coverage_status(len(direct_fresh_stations.get(k, set())), expected))
            if direct_errors.get(k):
                st = _worst(st, (YELLOW, f"{direct_errors[k]} errors"))
            out.append((f"Direct NWP: {k}", *st))
    except Exception as exc:
        out.append(("Ensemble archive readable", RED, f"{type(exc).__name__}: {str(exc)[:60]}"))

    # 4. Process memory (psutil if available, else Win32_Process on Windows)
    gb = _uvicorn_rss_gb()
    if gb is None:
        out.append(("Backend memory", GRAY, "not running"))
    elif gb < 4:
        out.append(("Backend memory", GREEN, ""))
    elif gb < 7:
        out.append(("Backend memory", YELLOW, f"{gb:.1f} GB"))
    else:
        out.append(("Backend memory", RED, f"{gb:.1f} GB"))

    return out, model, strat


def main() -> int:
    unicode_ok = _setup_windows_console()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    rows, model, strat = check_all()

    core_names = {
        "Backend API",
        "Operator pause OFF",
        "Active brain warmstarts",
        "Brain probabilities (active model)",
        "Strategy cycle (active strategy)",
        "Database readable",
    }
    sys_names = {"Backend memory"}

    core_rows = [r for r in rows if r[0] in core_names]
    nwp_rows = [r for r in rows if r[0].startswith("Direct NWP: ")]
    sys_rows = [r for r in rows if r[0] in sys_names]
    feed_rows = [
        r for r in rows
        if r[0] not in core_names and r[0] not in sys_names and not r[0].startswith("Direct NWP: ")
    ]

    bar = ("\u2501" if unicode_ok else "=") * (WIDTH - 2)
    thin = ("\u2500" if unicode_ok else "-") * (WIDTH - 2)
    print()
    print(f"  {CYAN}{bar}{RESET}")
    print(f"   {BOLD}PRE-FLIGHT CHECK{RESET}   {model or '?'}")
    print(f"   {GRAY}Strategy{RESET}           {strat or '?'}")
    print(f"  {CYAN}{bar}{RESET}")

    print()
    print(_section("CORE", unicode_ok))
    for name, colour, detail in core_rows:
        _print_row(name, colour, detail, unicode_ok)

    print()
    print(_section("LIVE FEEDS", unicode_ok))
    for name, colour, detail in feed_rows:
        _print_row(name, colour, detail, unicode_ok)

    if nwp_rows:
        nwp_ok_list = [(n.replace("Direct NWP: ", "", 1), c, d) for n, c, d in nwp_rows if c == GREEN and not d]
        nwp_bad_list = [(n.replace("Direct NWP: ", "", 1), c, d) for n, c, d in nwp_rows if c != GREEN or d]
        print()
        print(_section(f"DIRECT NWP ({len(nwp_ok_list)}/{len(nwp_rows)} OK)", unicode_ok))
        for name, colour, detail in nwp_bad_list:
            _print_row(name, colour, detail, unicode_ok)
        half = (len(nwp_ok_list) + 1) // 2
        left_col = nwp_ok_list[:half]
        right_col = nwp_ok_list[half:]
        col_w = 31 if unicode_ok else 30
        for i in range(len(left_col)):
            ln, lc, _ = left_col[i]
            line = f"  {_badge(lc, unicode_ok)}  {ln:<{col_w}}"
            if i < len(right_col):
                rn, rc, _ = right_col[i]
                line += f" {_badge(rc, unicode_ok)}  {rn}"
            print(line)

    print()
    print(_section("SYSTEM", unicode_ok))
    for name, colour, detail in sys_rows:
        _print_row(name, colour, detail, unicode_ok)

    reds = [n for n, c, _ in rows if c == RED]
    yellows = [n for n, c, _ in rows if c == YELLOW]
    greens = [n for n, c, _ in rows if c == GREEN]
    grays = [n for n, c, _ in rows if c == GRAY]

    print()
    print(f"  {GRAY}{thin}{RESET}")
    if not reds and not yellows:
        extra = f"  |  {len(grays)} N/A" if grays else ""
        print(f"  {_badge(GREEN, unicode_ok)}  {GREEN}ALL GREEN{RESET}  {GRAY}({len(greens)} OK{extra}){RESET}")
    else:
        status_colour = RED if reds else YELLOW
        badge = _badge(status_colour, unicode_ok)
        summary = f"{len(reds)} FAIL  |  {len(yellows)} WARN  |  {len(greens)} OK"
        print(f"  {badge}  {summary}")
        if reds:
            print(f"     {RED}FAIL:{RESET} {', '.join(reds)}")
        if yellows:
            print(f"     {YELLOW}WARN:{RESET} {', '.join(yellows)}")
    print(f"  {GRAY}{thin}{RESET}")
    print()
    return 1 if reds else 0


if __name__ == "__main__":
    raise SystemExit(main())
