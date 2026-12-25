"""Streamlit-free core for the unified ACBL results API.

Cache-first reads of club-results/<club_id>/details/<session_id>.data.json,
with Playwright fetches of my.acbl.org when the cache misses or refresh=True.
Tournament history and sessions use the official ACBL API. Fully augmented
postmortems resolve from historical monoliths, then an API-owned parquet cache,
then a headless live build.
Does not import the downloader CLI (it uses a process-global browser and
os._exit). Playwright helpers come from mlBridge.mlBridgeAcblLib.
"""

from __future__ import annotations

import io
import contextlib
import contextvars
import json
import uuid
import itertools
import functools
import math
import os
import pathlib
import re
import sys
import threading
import time
import unicodedata
from datetime import date, datetime
from difflib import SequenceMatcher
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import polars as pl
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from rapidfuzz import fuzz

_APP_DIR = pathlib.Path(__file__).resolve().parent
_SRC_DIR = _APP_DIR.parent
load_dotenv(_SRC_DIR / "postmortem-acbl" / ".env")
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from mlBridge.mlBridgeAcblLib import (  # noqa: E402
    _goto_with_diagnostics,
    _run_in_thread_with_new_loop,
    acbl_sync_playwright,
    create_acbl_browser_context,
    wait_through_acbl_challenge,
    create_club_dfs,
    get_club_results_details_data_playwright,
    parse_acbl_events_from_html,
    resolve_acbl_browser_profile_dir,
)
from mlBridge.mlBridgeAcblPostmortemLib import (  # noqa: E402
    NoReport,
    build_club_postmortem,
    build_tournament_postmortem,
    why_no_club_report,
    why_no_report_for_type,
    why_no_stored_report,
)

from mlBridge.mlBridgeApiCommon import run_duckdb_sql  # noqa: E402
import acbl_both_ways as both_ways  # noqa: E402
from acbl_results_columns import postmortem_view, session_view  # noqa: E402

ACBL_ORIGIN = "https://my.acbl.org"
DEFAULT_ROW_LIMIT = 200
MAX_ROW_LIMIT = 2000
NAV_SLEEP_SECONDS = 2.0
# Live pagination depth when parquet history already covers the past: only the
# boundary gap (games newer than the last stage-1b run) needs scraping.
GAP_SCRAPE_LIMIT = 50
CLOUDFLARE_HINT = (
    "my.acbl.org is behind Cloudflare. The fetch keeps a visible Chrome "
    "window open, refreshes every 30 seconds, and waits up to six hours. "
    "Complete the check in that window if it stays up. Or open the page in "
    "a normal browser and POST the HTML to /handoff."
)
# A page the user's browser loaded. Prefer it over a headless refetch so a
# Cloudflare block does not throw away the listing they just retrieved.
HANDOFF_TTL_S = 6 * 60 * 60
HANDOFF_MAX_CHARS = 12_000_000
HANDOFF_MAX_TOTAL_BYTES = 500_000_000  # all handed-over pages together
HANDOFF_SOURCE = "browser handoff"
# An error with this hint is the answer: there is no report for this game, and the text says why.
NO_REPORT_HINT = "unavailable_reason="
_HANDOFF_URL_RE = re.compile(
    r"^https://my\.acbl\.org/club-results/(?:(?P<kind>my-results|details)/)?(?P<id>[1-9][0-9]{0,11})/?$",
    re.IGNORECASE,
)

_CHATBOT_CACHE = _SRC_DIR / "postmortem-acbl" / "club-results"
_LOCAL_CACHE = _APP_DIR / "club-results"


def _default_cache_dir() -> pathlib.Path:
    env = os.environ.get("ACBL_CLUB_CACHE_DIR")
    if env:
        return pathlib.Path(env)
    if _CHATBOT_CACHE.is_dir():
        return _CHATBOT_CACHE
    return _LOCAL_CACHE


CACHE_DIR = _default_cache_dir()

# Master archive maintained by acbl_all.bat stage 1a (acbl_club_download_to_json.py):
# same <club>/details/<session>.data.json layout, ~1.3M sessions. Live scrapes are
# written here so stage 1a skips them later. Never enumerated wholesale; access is
# by direct path or per-club glob only.
ARCHIVE_CACHE_DIR = pathlib.Path(
    os.environ.get("ACBL_CLUB_ARCHIVE_DIR", "e:/bridge/data/acbl/club-results")
)
# Stage 1b outputs (acbl_club_json_to_sql.py): five normalized relationship
# tables support listings/lookups. Historical postmortems use the cleaned and
# fully augmented Stage 3c monolith instead of rebuilding from raw entities.
PARQUET_DIR = pathlib.Path(
    os.environ.get("ACBL_CLUB_PARQUET_DIR", "e:/bridge/data/acbl/club_results_parquet")
)
_AUGMENTED_FILENAME = "acbl_club_board_results_augmented.parquet"
_TOURNAMENT_AUGMENTED_FILENAME = (
    "acbl_tournament_board_results_augmented.parquet")


def _default_augmented_parquet_file() -> pathlib.Path:
    env = os.environ.get("ACBL_CLUB_AUGMENTED_PARQUET")
    if env:
        return pathlib.Path(env)
    deployed = PARQUET_DIR / _AUGMENTED_FILENAME
    if deployed.is_file():
        return deployed
    return pathlib.Path("e:/bridge/data/acbl") / _AUGMENTED_FILENAME


AUGMENTED_PARQUET_FILE = _default_augmented_parquet_file()


def _default_tournament_augmented_parquet_file() -> pathlib.Path:
    env = os.environ.get("ACBL_TOURNAMENT_AUGMENTED_PARQUET")
    if env:
        return pathlib.Path(env)
    deployed = PARQUET_DIR / _TOURNAMENT_AUGMENTED_FILENAME
    if deployed.is_file():
        return deployed
    return pathlib.Path("e:/bridge/data/acbl") / _TOURNAMENT_AUGMENTED_FILENAME


TOURNAMENT_AUGMENTED_PARQUET_FILE = (
    _default_tournament_augmented_parquet_file())
POSTMORTEM_CACHE_DIR = pathlib.Path(
    os.environ.get(
        "ACBL_POSTMORTEM_API_CACHE_DIR",
        str(CACHE_DIR / "_postmortems"),
    )
)
TOURNAMENT_CACHE_DIR = pathlib.Path(
    os.environ.get(
        "ACBL_TOURNAMENT_CACHE_DIR",
        str(CACHE_DIR / "_tournaments"),
    )
)
ACBL_API_KEY = os.environ.get("ACBL_API_KEY", "").strip()
# ACBL will not renew the expired tournament token (2026-11-28): once the API
# rejects it (401/403), later calls fail at once and tournament lists come
# from history until the process restarts. ACBL_TOURNAMENT_API=off skips it.
_TOURNAMENT_API_REJECTED: Optional[str] = (
    "ACBL_TOURNAMENT_API=off" if os.environ.get("ACBL_TOURNAMENT_API", "").strip().lower() == "off" else None
)
SINGLE_DUMMY_SAMPLE_COUNT = int(
    os.environ.get("ACBL_SINGLE_DUMMY_SAMPLE_COUNT", "40"))

# Ensure the cache dir exists up front: CACHE_ROOTS is fixed at import, and a
# missing dir would otherwise be excluded from reads even after writes create it.
CACHE_DIR.mkdir(parents=True, exist_ok=True)
POSTMORTEM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
TOURNAMENT_CACHE_DIR.mkdir(parents=True, exist_ok=True)

CACHE_ROOTS: List[pathlib.Path] = [
    root for root in (CACHE_DIR, ARCHIVE_CACHE_DIR) if root.is_dir()
] or [CACHE_DIR]
# Write scrapes into the archive so stage 1a skips them -- but only when it is
# writable. In production the archive is a read-only mount of the OneDrive
# "recent slice" (see src/acbl-pipeline/u.bat), so writes go to the local cache instead.
WRITE_CACHE_DIR = (
    ARCHIVE_CACHE_DIR
    if ARCHIVE_CACHE_DIR.is_dir() and os.access(str(ARCHIVE_CACHE_DIR), os.W_OK)
    else CACHE_DIR
)

_PLAYER_INFO_CANDIDATES = (
    os.environ.get("ACBL_PLAYER_INFO_PARQUET"),
    str(_SRC_DIR / "bridgestats-acbl" / "data" / "acbl_player_info.parquet"),
    str(_APP_DIR / "data" / "acbl_player_info.parquet"),
)

_SCRAPE_LOCK = threading.Lock()
# One live my.acbl.org fetch at a time. A fetch stuck on ACBL's Cloudflare check
# waits for a human for up to six hours; a request waits this long for the
# browser and then answers from the caches (refresh_failed) instead of queueing.
SCRAPE_LOCK_WAIT_S = float(os.environ.get("ACBL_SCRAPE_LOCK_WAIT_S", "10"))
# A request with the header X-ACBL-History-Only: 1 (the MCP tools' backends send
# it) is answered from saved history only: no my.acbl.org page, no tournament API.
# The server's middleware sets this for the request.
HISTORY_ONLY_HEADER = "X-ACBL-History-Only"
HISTORY_ONLY: "contextvars.ContextVar[bool]" = contextvars.ContextVar("acbl_history_only", default=False)
# The session tables, results and SQL answer with the columns listed in acbl_results_columns.
# A request with the header X-ACBL-Full-Tables: 1 gets every field of the ACBL files.
FULL_TABLES_HEADER = "X-ACBL-Full-Tables"
FULL_TABLES: "contextvars.ContextVar[bool]" = contextvars.ContextVar("acbl_full_tables", default=False)
# A listing fetch that has the browser but is held by the Cloudflare check: the
# request stops waiting after this long and answers from the caches; the fetch
# keeps the browser (so a human can still clear the check) and ends on its own.
SCRAPE_RESULT_WAIT_S = float(os.environ.get("ACBL_SCRAPE_RESULT_WAIT_S", "20"))
# "ACBL does not have the hands" is true of the page as it was saved. For a game of the last 30 days the page
# is read again when it is over three hours old, but not twice within an hour for the same game.
ASK_AGAIN_GAME_DAYS = 30
ASK_AGAIN_PAGE_AGE_S = 3 * 60 * 60
ASK_AGAIN_PAUSE_S = 60 * 60
_ASKED_AGAIN: Dict[str, float] = {}
_SESSION_DF_CACHE: Dict[Tuple[str, float], Dict[str, pl.DataFrame]] = {}
_SESSION_DF_LOCK = threading.Lock()
_SESSION_DF_MAX = 8
_AUGMENTED_SESSION_CACHE: Dict[Tuple[str, float], bytes] = {}
_AUGMENTED_SESSION_LOCK = threading.Lock()
_AUGMENTED_SESSION_MAX = 8
# Sessions absent from the monolith, keyed like the cache so a rebuilt file
# is rescanned. One report fires dozens of calls for the same session.
_AUGMENTED_SESSION_MISSES: Dict[Tuple[str, float], bool] = {}
_AUGMENTED_SESSION_MISSES_MAX = 256
_AUGMENTED_SESSION_SCAN_LOCKS: Dict[Tuple[str, float], threading.Lock] = {}
_POSTMORTEM_BUILD_LOCK = threading.Lock()
_POSTMORTEM_CACHE_VERSION = 2
_TOURNAMENT_PARQUET_HITS = 0
_TOURNAMENT_PARQUET_MISSES = 0
_LAST_TOURNAMENT_API_SUCCESS: Optional[str] = None
_LAST_TOURNAMENT_PARQUET_QUERY: Optional[Dict[str, Any]] = None
_RECENT_TOURNAMENT_PARQUET_SESSIONS: List[str] = []
_CLUB_PARQUET_HITS = 0
_CLUB_PARQUET_MISSES = 0
_LAST_CLUB_PARQUET_QUERY: Optional[Dict[str, Any]] = None
_RECENT_CLUB_PARQUET_SESSIONS: List[str] = []
_CLUB_METRICS_FILE = POSTMORTEM_CACHE_DIR / "_club_parquet_metrics.json"
_CLUB_METRICS_LOCK = threading.Lock()


class ClubApiError(Exception):
    """Structured error for the FastAPI layer."""

    def __init__(self, detail: str, status_code: int = 400, hint: Optional[str] = None):
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code
        self.hint = hint


class ScrapeBusyError(ClubApiError):
    """Another live fetch holds the browser (often waiting on ACBL's Cloudflare check)."""


class HistoryOnlyError(ClubApiError):
    """The request asked for saved history only and the answer would need a live fetch."""


def _live_allowed() -> bool:
    return not HISTORY_ONLY.get()


def _refuse_live() -> None:
    if not _live_allowed():
        raise HistoryOnlyError(
            "Not in the saved ACBL history (this request is answered from saved history only)",
            status_code=404,
            hint="New games appear after the next ACBL history download.",
        )


@contextlib.contextmanager
def _scrape_slot():
    _refuse_live()
    if not _SCRAPE_LOCK.acquire(timeout=SCRAPE_LOCK_WAIT_S):
        raise ScrapeBusyError(
            f"Another live my.acbl.org fetch has held the browser for over {SCRAPE_LOCK_WAIT_S:g} s "
            "(it may be waiting on ACBL's Cloudflare check)",
            status_code=503,
            hint=CLOUDFLARE_HINT,
        )
    try:
        yield
    finally:
        _SCRAPE_LOCK.release()


def _bounded_scrape(fetch: Callable[[], Any]) -> Any:
    """Run fetch with the browser; wait SCRAPE_RESULT_WAIT_S for it, then ScrapeBusyError.

    The fetch runs on its own thread and releases the browser when it ends,
    even after the request has stopped waiting.
    """
    _refuse_live()
    if not _SCRAPE_LOCK.acquire(timeout=SCRAPE_LOCK_WAIT_S):
        raise ScrapeBusyError(
            f"Another live my.acbl.org fetch has held the browser for over {SCRAPE_LOCK_WAIT_S:g} s "
            "(it may be waiting on ACBL's Cloudflare check)",
            status_code=503,
            hint=CLOUDFLARE_HINT,
        )
    outcome: Dict[str, Any] = {}
    done = threading.Event()

    def run() -> None:
        try:
            outcome["value"] = fetch()
        except BaseException as exc:  # handed to the waiting request
            outcome["error"] = exc
        finally:
            _SCRAPE_LOCK.release()
            done.set()

    threading.Thread(target=run, name="acbl-live-fetch", daemon=True).start()
    if not done.wait(SCRAPE_RESULT_WAIT_S):
        raise ScrapeBusyError(
            f"The live my.acbl.org fetch did not finish in {SCRAPE_RESULT_WAIT_S:g} s "
            "(it may be waiting on ACBL's Cloudflare check); it goes on in the background",
            status_code=503,
            hint=CLOUDFLARE_HINT,
        )
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def clamp_limit(limit: Optional[int], default: int = DEFAULT_ROW_LIMIT) -> int:
    if limit is None:
        return default
    try:
        n = int(limit)
    except (TypeError, ValueError):
        return default
    return max(1, min(n, MAX_ROW_LIMIT))


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def _as_pl(df: Any) -> pl.DataFrame:
    if isinstance(df, pl.DataFrame):
        return df
    if isinstance(df, pd.DataFrame):
        return pl.from_pandas(df)
    raise ClubApiError(f"Unsupported dataframe type: {type(df)!r}", status_code=500)


def dataframe_to_table(
    df: Any,
    limit: Optional[int] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Serialize a frame to {columns, rows, row_count, truncated, meta}."""
    cap = clamp_limit(limit)
    frame = _as_pl(df)
    truncated = frame.height > cap
    frame = frame.head(cap)
    rows = [{k: _jsonable(v) for k, v in rec.items()} for rec in frame.to_dicts()]
    return {
        "columns": list(frame.columns),
        "rows": rows,
        "row_count": frame.height,
        "truncated": truncated,
        "meta": _jsonable(meta or {}),
    }


def rows_to_table(
    rows: List[Dict[str, Any]],
    limit: Optional[int] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cap = clamp_limit(limit)
    truncated = len(rows) > cap
    sliced = rows[:cap]
    columns: List[str] = []
    seen = set()
    for row in sliced:
        for key in row:
            if key not in seen:
                seen.add(key)
                columns.append(key)
    return {
        "columns": columns,
        "rows": [{k: _jsonable(v) for k, v in row.items()} for row in sliced],
        "row_count": len(sliced),
        "truncated": truncated,
        "meta": _jsonable(meta or {}),
    }


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _file_mtime_iso(path: pathlib.Path) -> Optional[str]:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    except OSError:
        return None


def _newest_mtime_iso(paths: Iterable[pathlib.Path]) -> Optional[str]:
    newest: Optional[float] = None
    for path in paths:
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if newest is None or mtime > newest:
            newest = mtime
    if newest is None:
        return None
    return datetime.fromtimestamp(newest).isoformat(timespec="seconds")


def _parse_date_any(value: Any) -> Optional[date]:
    if not value:
        return None
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%m-%d-%Y"):
        try:
            return datetime.strptime(text[:10], fmt).date()
        except ValueError:
            continue
    return None


def _parquet_file(name: str) -> Optional[pathlib.Path]:
    path = PARQUET_DIR / f"{name}.parquet"
    return path if path.is_file() else None


def _parquet_scan(name: str) -> Optional[pl.LazyFrame]:
    """Stage-1b table plus the recent store. Recent rows replace the same id."""
    from acbl_recent_update import scan_with_recent

    return scan_with_recent(_parquet_file(name), name)


def _collect_retry(lazy: pl.LazyFrame) -> Optional[pl.DataFrame]:
    """Collect with one retry: stage 1b rewrites the parquets in place, so a
    scan can transiently fail mid-replace.

    Streaming engine: identical results, but chunked execution roughly halves
    peak memory on the 5-table join queries (measured 2.7 GB vs 4.1 GB worst
    case), which matters inside the memory-capped acbl-club-api container."""
    for attempt in (0, 1):
        try:
            return lazy.collect(engine="streaming")
        except Exception:
            if attempt:
                return None
            time.sleep(0.5)
    return None


def _parquet_updated_iso() -> Optional[str]:
    path = _parquet_file("events")
    return _file_mtime_iso(path) if path else None


def _session_cache_path(club_id: str, session_id: str) -> pathlib.Path:
    return WRITE_CACHE_DIR / str(club_id) / "details" / f"{session_id}.data.json"


def _club_of_session_from_parquet(session_id: str) -> Optional[str]:
    events = _parquet_scan("events")
    if events is None:
        return None
    df = _collect_retry(
        events.filter(pl.col("id") == pl.lit(str(session_id))).select("club_id_number").head(1)
    )
    if df is None or df.is_empty():
        return None
    club = df[0, "club_id_number"]
    return str(club) if club else None


def find_session_cache(session_id: str) -> Optional[pathlib.Path]:
    """The newest saved page of a game: ours and one of the last data run can both be there."""
    sid = str(session_id)

    def newest(club: str) -> Optional[pathlib.Path]:
        pages = [root / club / "details" / f"{sid}.data.json" for root in CACHE_ROOTS]
        return max((page for page in pages if page.is_file()), key=lambda page: page.stat().st_mtime, default=None)

    # Direct path via the events parquet (session -> club), avoiding globs
    # over the 2,883-club archive.
    club = _club_of_session_from_parquet(sid)
    if club and (page := newest(club)) is not None:
        return page
    # Fallback glob per root, e.g. sessions newer than the last stage-1b run
    # that a live fetch already cached. Local root first (it is tiny).
    for root in CACHE_ROOTS:
        hits = list(root.glob(f"*/details/{sid}.data.json"))
        if hits:
            return newest(hits[0].parent.parent.name)
    return None


def _iter_session_cache_files() -> Iterable[pathlib.Path]:
    """Session JSONs in the local cache only. The 1.3M-file archive is
    deliberately excluded: enumerate it never, access it by direct path."""
    if not CACHE_DIR.is_dir():
        return []
    return CACHE_DIR.glob("*/details/*.data.json")


def cached_session_count() -> int:
    return sum(1 for _ in _iter_session_cache_files())


def _player_info_path() -> Optional[pathlib.Path]:
    for candidate in _PLAYER_INFO_CANDIDATES:
        if not candidate:
            continue
        path = pathlib.Path(candidate)
        if path.is_file():
            return path
    return None


_DATASET_INFO_TTL_S = 15.0
_dataset_info_cache: Optional[Tuple[float, Dict[str, Any]]] = None


def dataset_info() -> Dict[str, Any]:
    global _dataset_info_cache
    now = time.monotonic()
    if _dataset_info_cache is not None and now - _dataset_info_cache[0] < _DATASET_INFO_TTL_S:
        return _dataset_info_cache[1]
    profile = resolve_acbl_browser_profile_dir()
    parquet = _player_info_path()
    clubs = sorted(
        p.name
        for p in CACHE_DIR.iterdir()
        if p.is_dir() and p.name.isdigit()
    ) if CACHE_DIR.is_dir() else []
    archive_clubs = (
        sum(1 for p in ARCHIVE_CACHE_DIR.iterdir() if p.is_dir() and p.name.isdigit())
        if ARCHIVE_CACHE_DIR.is_dir()
        else 0
    )
    from acbl_recent_update import recent_store_info

    info = {
        "cache_dir": str(CACHE_DIR),
        "cached_sessions": cached_session_count(),
        "cached_clubs": clubs,
        "archive_dir": str(ARCHIVE_CACHE_DIR) if ARCHIVE_CACHE_DIR.is_dir() else None,
        "archive_clubs": archive_clubs,
        "parquet_dir": str(PARQUET_DIR) if PARQUET_DIR.is_dir() else None,
        "parquet_updated_at": _parquet_updated_iso(),
        "club_augmented_parquet": (
            str(AUGMENTED_PARQUET_FILE)
            if AUGMENTED_PARQUET_FILE.is_file() else None
        ),
        "tournament_augmented_parquet": (
            str(TOURNAMENT_AUGMENTED_PARQUET_FILE)
            if TOURNAMENT_AUGMENTED_PARQUET_FILE.is_file() else None
        ),
        "postmortem_cache_dir": str(POSTMORTEM_CACHE_DIR),
        "cached_postmortems": sum(
            1 for _ in POSTMORTEM_CACHE_DIR.glob("*.parquet")),
        "tournament_api_configured": bool(ACBL_API_KEY),
        "write_cache_dir": str(WRITE_CACHE_DIR),
        "chrome_profile": str(profile) if profile else None,
        "player_info_parquet": str(parquet) if parquet else None,
        "recent_store": recent_store_info(),
        "note": (
            "Club listings read the stage-1b parquets and the recent store "
            "together. A downloaded session is written into the recent store. "
            "Stage 3c drops recent rows once the augmented parquet covers "
            "their date. Postmortems still resolve from the augmented parquet, "
            "then the API cache, then a live build."
        ),
    }
    _dataset_info_cache = (now, info)
    return info


def club_dataset_info() -> Dict[str, Any]:
    """Club-specific parquet and cache availability."""
    path = AUGMENTED_PARQUET_FILE
    metrics = _club_metrics_snapshot()
    cached_files = list(POSTMORTEM_CACHE_DIR.glob("*.parquet"))
    cached_ids = sorted({
        item.stem.rsplit("-", 1)[0]
        for item in cached_files
        if item.stem.rsplit("-", 1)[0].isdigit()
    })
    return {
        "club_augmented_parquet": str(path) if path.is_file() else None,
        "club_parquet_size_bytes": path.stat().st_size if path.is_file() else None,
        "club_parquet_updated_at": (
            _file_mtime_iso(path) if path.is_file() else None
        ),
        "club_parquet_hits": metrics["hits"],
        "club_parquet_misses": metrics["misses"],
        "last_club_parquet_query": metrics["last_query"],
        "historical_parquet_sessions_recently_served": metrics[
            "recent_sessions"],
        "generated_club_postmortem_cache_count": len(cached_ids),
        "generated_club_postmortem_cache_ids": cached_ids,
        "raw_json_cached_sessions": cached_session_count(),
        "archive_dir": (
            str(ARCHIVE_CACHE_DIR) if ARCHIVE_CACHE_DIR.is_dir() else None
        ),
        "note": (
            "Historical session tables and postmortems are projected from the "
            "club augmented parquet. Club game lists also include the recent "
            "store. Raw JSON is used for sessions that are absent from both."
        ),
    }


def _club_metrics_snapshot() -> Dict[str, Any]:
    fallback = {
        "hits": _CLUB_PARQUET_HITS,
        "misses": _CLUB_PARQUET_MISSES,
        "last_query": _LAST_CLUB_PARQUET_QUERY,
        "recent_sessions": list(_RECENT_CLUB_PARQUET_SESSIONS),
    }
    if not _CLUB_METRICS_FILE.is_file():
        return fallback
    try:
        stored = json.loads(_CLUB_METRICS_FILE.read_text(encoding="utf-8"))
        return {
            "hits": int(stored.get("hits", fallback["hits"])),
            "misses": int(stored.get("misses", fallback["misses"])),
            "last_query": stored.get("last_query"),
            "recent_sessions": list(stored.get("recent_sessions") or []),
        }
    except (OSError, ValueError, TypeError):
        return fallback


def _record_club_parquet_query(session_id: str, hit: bool) -> None:
    global _CLUB_PARQUET_HITS, _CLUB_PARQUET_MISSES
    global _LAST_CLUB_PARQUET_QUERY
    with _CLUB_METRICS_LOCK:
        stored = _club_metrics_snapshot()
        if hit:
            _CLUB_PARQUET_HITS += 1
            stored["hits"] += 1
            sid = str(session_id)
            recent = stored["recent_sessions"]
            if sid in recent:
                recent.remove(sid)
            recent.insert(0, sid)
            del recent[20:]
            _RECENT_CLUB_PARQUET_SESSIONS[:] = recent
        else:
            _CLUB_PARQUET_MISSES += 1
            stored["misses"] += 1
        query = {
            "session_id": str(session_id),
            "hit": hit,
            "queried_at": _now_iso(),
        }
        _LAST_CLUB_PARQUET_QUERY = query
        stored["last_query"] = query
        temp_file = _CLUB_METRICS_FILE.with_suffix(".tmp")
        temp_file.write_text(
            json.dumps(stored, indent=2), encoding="utf-8")
        os.replace(temp_file, _CLUB_METRICS_FILE)


def tournament_dataset_info() -> Dict[str, Any]:
    """Tournament-specific parquet, cache, and live API status."""
    path = TOURNAMENT_AUGMENTED_PARQUET_FILE
    cache_files = list(TOURNAMENT_CACHE_DIR.glob("*.json"))
    session_caches = [
        item for item in cache_files if item.name.endswith(".session.json")
    ]
    listing_caches = [
        item for item in cache_files if item.name.endswith(".sessions.json")
    ]
    postmortem_caches = [
        item for item in POSTMORTEM_CACHE_DIR.glob("*.parquet")
        if "-" in item.stem.rsplit("-", 1)[0]
    ]
    latest_cache = max(
        (_file_mtime_iso(item) for item in cache_files),
        default=None,
    )
    return {
        "tournament_augmented_parquet": str(path) if path.is_file() else None,
        "tournament_parquet_size_bytes": (
            path.stat().st_size if path.is_file() else None
        ),
        "tournament_parquet_updated_at": (
            _file_mtime_iso(path) if path.is_file() else None
        ),
        "tournament_parquet_hits": _TOURNAMENT_PARQUET_HITS,
        "tournament_parquet_misses": _TOURNAMENT_PARQUET_MISSES,
        "last_tournament_parquet_query": _LAST_TOURNAMENT_PARQUET_QUERY,
        "recent_tournament_parquet_sessions": list(
            _RECENT_TOURNAMENT_PARQUET_SESSIONS),
        "cached_tournament_sessions": len(session_caches),
        "cached_tournament_player_listings": len(listing_caches),
        "cached_tournament_postmortems": len(postmortem_caches),
        "last_tournament_cache_update": latest_cache,
        "last_live_api_success": (
            _LAST_TOURNAMENT_API_SUCCESS or latest_cache
        ),
        "tournament_api_configured": bool(ACBL_API_KEY),
        "note": (
            "Tournament MCP reads historical augmented parquet first. "
            "Official ACBL API access is limited to uncached pair sessions; "
            "team and knockout sessions are reported as having no board results."
        ),
    }


def _record_tournament_parquet_query(session_id: str, hit: bool) -> None:
    global _TOURNAMENT_PARQUET_HITS, _TOURNAMENT_PARQUET_MISSES
    global _LAST_TOURNAMENT_PARQUET_QUERY
    if hit:
        _TOURNAMENT_PARQUET_HITS += 1
        sid = str(session_id)
        if sid in _RECENT_TOURNAMENT_PARQUET_SESSIONS:
            _RECENT_TOURNAMENT_PARQUET_SESSIONS.remove(sid)
        _RECENT_TOURNAMENT_PARQUET_SESSIONS.insert(0, sid)
        del _RECENT_TOURNAMENT_PARQUET_SESSIONS[20:]
    else:
        _TOURNAMENT_PARQUET_MISSES += 1
    _LAST_TOURNAMENT_PARQUET_QUERY = {
        "session_id": str(session_id),
        "hit": hit,
        "queried_at": _now_iso(),
    }


def _save_text(path: pathlib.Path, text: str) -> None:
    """Write a file: a reader sees the old one or the new one, never a part of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{uuid.uuid4().hex}.part")
    try:
        part.write_text(text, encoding="utf-8")
        for attempt in range(20):
            try:
                part.replace(path)
                return
            except PermissionError:  # Windows: somebody is reading the old file
                if attempt == 19:
                    raise
                time.sleep(0.05)
    finally:
        part.unlink(missing_ok=True)


def _save_json(path: pathlib.Path, payload: Any) -> None:
    _save_text(path, json.dumps(payload, indent=2, ensure_ascii=False))


def _load_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _playwright_paginated_html(
    url: str,
    limit: int = 0,
    count_items: Optional[Callable[[str], int]] = None,
) -> Tuple[str, bool]:
    """Fetch url and follow DataTables 'Next' until last page or limit items.

    Returns (html, complete). complete is False when pagination stopped early
    because the item limit was reached, so callers can mark caches partial.
    """

    def _sync() -> Tuple[str, bool]:
        sync_playwright = acbl_sync_playwright()

        pages_html: List[str] = []
        complete = True
        with sync_playwright() as p:
            browser, context = create_acbl_browser_context(p, headless=True)
            page = context.new_page()
            try:
                _goto_with_diagnostics(page, url, verbose=False)
                page_num = 1
                while True:
                    try:
                        page.wait_for_selector(".dataTables_paginate, table", timeout=5000)
                    except Exception:
                        pass
                    html = page.content()
                    pages_html.append(html)
                    if limit > 0 and count_items is not None:
                        combined = "\n".join(pages_html)
                        if count_items(combined) >= limit:
                            complete = False
                            break
                    next_clicked = False
                    selectors = [
                        "a.paginate_button.next",
                        "#DataTables_Table_0_next",
                        'a.page-link:has-text("Next")',
                        'a[rel="next"]',
                        "a.next:not(.disabled)",
                    ]
                    for selector in selectors:
                        try:
                            next_button = page.locator(selector).first
                            if next_button.count() == 0 or not next_button.is_visible():
                                continue
                            class_attr = next_button.get_attribute("class") or ""
                            if "disabled" in class_attr:
                                continue
                            next_button.click()
                            page.wait_for_load_state("domcontentloaded", timeout=90000)
                            wait_through_acbl_challenge(page)
                            time.sleep(0.5)
                            page_num += 1
                            next_clicked = True
                            break
                        except Exception as exc:
                            if type(exc).__name__ == "Forbidden403Error":
                                raise
                            continue
                    if not next_clicked:
                        break
            finally:
                browser.close()
        return "\n".join(pages_html), complete

    def _fetch() -> Tuple[str, bool]:
        time.sleep(NAV_SLEEP_SECONDS)
        return _run_in_thread_with_new_loop(_sync)

    try:
        return _bounded_scrape(_fetch)
    except ClubApiError:
        raise
    except Exception as exc:
        raise ClubApiError(
            f"Playwright fetch failed for {url}: {exc}",
            status_code=502,
            hint=CLOUDFLARE_HINT,
        ) from exc


def _count_detail_links(html: str) -> int:
    return len(set(re.findall(r"/club-results/details/(\d+)", html)))


def _handoff_is_fresh(path: pathlib.Path) -> bool:
    if not path.is_file():
        return False
    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return False
    return age <= HANDOFF_TTL_S


def _fresh_handoff_html(path: pathlib.Path) -> Optional[str]:
    if not _handoff_is_fresh(path):
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    if len(text) < 200:
        return None
    return text


def _club_handoff_path(club_id: str) -> pathlib.Path:
    return CACHE_DIR / str(club_id) / f"{club_id}.handoff.html"


def _player_handoff_path(player_id: str) -> pathlib.Path:
    return CACHE_DIR / "_players" / f"{player_id}.handoff.html"


def _session_handoff_marker(session_id: str) -> pathlib.Path:
    return CACHE_DIR / "_handoff" / f"{session_id}.session"


def _session_handoff_copy(session_id: str) -> pathlib.Path:
    """A session page from a user's browser, kept apart from the files we got from ACBL ourselves."""
    return CACHE_DIR / "_handoff" / f"{session_id}.data.json"


def _fresh_session_handoff_path(session_id: str) -> Optional[pathlib.Path]:
    """The file to use for a session whose page was handed over lately: our own one if we have it."""
    if not str(session_id).isdigit() or not _handoff_is_fresh(_session_handoff_marker(session_id)):
        return None
    own = find_session_cache(session_id)
    if own is not None:
        return own
    copy = _session_handoff_copy(session_id)
    return copy if _handoff_is_fresh(copy) else None


def _handoff_postmortem_file(session_id: str, player_id: str) -> pathlib.Path:
    """Where a postmortem built from a handed-over page is kept, for as long as that page is used."""
    return CACHE_DIR / "_handoff" / _postmortem_cache_file(session_id, player_id).name


def _usable_handoff_postmortem(session_id: str, player_id: str) -> Optional[pathlib.Path]:
    copy = _session_handoff_copy(session_id)
    if _fresh_session_handoff_path(session_id) != copy:
        return None
    built = _handoff_postmortem_file(session_id, player_id)
    # A page that was sent again replaces what was built from the one before.
    return built if built.is_file() and built.stat().st_mtime >= copy.stat().st_mtime else None


def _drop_old_handoffs() -> int:
    """Remove handed-over pages and what was built from them, once their time is over; bytes left."""
    left = 0
    for pattern in ("_handoff/*", "*/*.handoff.html"):
        for path in CACHE_DIR.glob(pattern):
            try:
                stat = path.stat()
            except FileNotFoundError:  # another request has just renamed or removed it
                continue
            if time.time() - stat.st_mtime <= HANDOFF_TTL_S:
                left += stat.st_size
            else:
                path.unlink(missing_ok=True)
    return left


def _write_handoff(path: pathlib.Path, text: str) -> None:
    """Keep a handed-over page, unless there are too many of them."""
    if _drop_old_handoffs() + len(text) > HANDOFF_MAX_TOTAL_BYTES:
        raise ClubApiError("Too many pages were sent lately. Try again in a few hours.", status_code=503)
    _save_text(path, text)


def _own_listing(path: pathlib.Path) -> Any:
    """A saved game list; None when there is none or when it came from a handed-over page."""
    if not path.is_file():
        return None
    payload = _load_json(path)
    return None if isinstance(payload, dict) and payload.get("handoff") else payload


def _with_handed_rows(
    handed: List[Dict[str, Any]], history: List[Dict[str, Any]], listing: pathlib.Path
) -> List[Dict[str, Any]]:
    """A handed-over list adds games; it never changes one we have, in the history or in our own saved list."""
    saved = _own_listing(listing) or []
    saved = (saved.get("games") or []) if isinstance(saved, dict) else saved
    for row in saved:
        row["listing_source"] = "cached game-list JSON (originally web)"
    known = _merge_game_rows(history, saved)
    ids = {str(row.get("session_id")) for row in known}
    added = [row for row in handed if str(row.get("session_id")) not in ids]
    # A game that our tables hold, but not in this list, belongs to another club or to other players.
    events = _collect_parquet_rows("events", "id", [row.get("session_id") for row in added])
    elsewhere = set(events.get_column("id").cast(pl.Utf8).to_list()) if events is not None else set()
    return [row for row in added if str(row.get("session_id")) not in elsewhere] + known


def html_is_cloudflare_challenge(html: str) -> bool:
    """True when the body is the interstitial, not a loaded results page."""
    sample = html[:12000].lower()
    return any(
        marker in sample
        for marker in (
            "just a moment",
            "checking your browser",
            "cf-challenge",
            "_cf_chl_opt",
        )
    )


def classify_handoff_url(url: str) -> Tuple[str, str, str]:
    """Return kind, id, canonical URL for a club, player, or session page."""
    raw = str(url or "").strip().split("#", 1)[0].split("?", 1)[0]
    match = _HANDOFF_URL_RE.match(raw)
    if not match:
        raise ClubApiError(
            "url must be a my.acbl.org club, player, or session results page",
            status_code=400,
        )
    ident = match.group("id")
    token = (match.group("kind") or "").lower()
    if token == "my-results":
        kind = "player"
        canonical = f"{ACBL_ORIGIN}/club-results/my-results/{ident}"
    elif token == "details":
        kind = "session"
        canonical = f"{ACBL_ORIGIN}/club-results/details/{ident}"
    else:
        kind = "club"
        canonical = f"{ACBL_ORIGIN}/club-results/{ident}"
    return kind, ident, canonical


_VAR_DATA_RE = re.compile(r"\bvar\s{1,20}data\s{0,20}=\s{0,20}(?=\{)")


def session_details_from_html(html: str) -> Optional[Dict[str, Any]]:
    """Session JSON embedded in a details page, without launching a browser."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in (
        "result-details-combined-section",
        "result-details",
        "team-result-details",
    ):
        node = soup.find(tag)
        if node is None:
            continue
        raw = node.get("v-bind:data")
        if isinstance(raw, str) and raw:
            try:
                parsed = json.loads(raw)
            except (json.JSONDecodeError, RecursionError):
                continue
            if isinstance(parsed, dict):
                return parsed
    # JSON is read where it starts; no pattern has to find its end.
    for match in itertools.islice(_VAR_DATA_RE.finditer(html), 5):
        try:
            parsed, _end = json.JSONDecoder().raw_decode(html, match.end())
        except (json.JSONDecodeError, RecursionError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


@functools.lru_cache(maxsize=16)
def _read_handed_list(kind: str, ident: str, path: pathlib.Path, _mtime_ns: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """The games of a handed-over list, parsed once for each page (a long one takes seconds)."""
    html = _fresh_handoff_html(path)
    if html is None:
        return {}, []
    return parse_club_page(html, ident) if kind == "club" else ({}, parse_player_games_html(html, ident))


def _club_games_from_handoff(
    club_id: str,
    parquet_rows: List[Dict[str, Any]],
    *,
    start_date: Optional[str],
    end_date: Optional[str],
    cap: int,
) -> Optional[Dict[str, Any]]:
    path = _club_handoff_path(club_id)
    if not _handoff_is_fresh(path):
        return None
    info, live_rows = _read_handed_list("club", club_id, path, path.stat().st_mtime_ns)
    if not live_rows:
        return None
    info, live_rows = dict(info), [{**row, "listing_source": "browser handoff"} for row in live_rows]
    listing = CACHE_DIR / str(club_id) / f"{club_id}.games.json"
    own = _own_listing(listing) or {}
    if own.get("info"):
        info = own["info"]
    elif parquet_rows:
        info = {"club_id": str(club_id), "club_name": parquet_rows[0].get("club_name")}
    rows = _filter_games_by_date(
        _with_handed_rows(live_rows, parquet_rows, listing), start_date, end_date
    )
    return rows_to_table(
        rows,
        limit=cap,
        meta={
            "source_url": f"{ACBL_ORIGIN}/club-results/{club_id}",
            "source": "browser-handoff",
            "cached": False,
            "complete": bool(parquet_rows),
            "fetched_at": _now_iso(),
            "club": info,
        },
    )


def _player_games_from_handoff(
    player_id: str,
    parquet_rows: List[Dict[str, Any]],
    cap: int,
) -> Optional[Dict[str, Any]]:
    path = _player_handoff_path(player_id)
    if not _handoff_is_fresh(path):
        return None
    _info, live_rows = _read_handed_list("player", player_id, path, path.stat().st_mtime_ns)
    if not live_rows:
        return None
    live_rows = [{**row, "listing_source": "browser handoff"} for row in live_rows]
    rows = _with_handed_rows(live_rows, parquet_rows, CACHE_DIR / "_players" / f"{player_id}.games.json")
    return rows_to_table(
        rows,
        limit=cap,
        meta={
            "source_url": f"{ACBL_ORIGIN}/club-results/my-results/{player_id}",
            "source": "browser-handoff",
            "cached": False,
            "complete": bool(parquet_rows),
            "fetched_at": _now_iso(),
        },
    )


def ingest_browser_handoff(url: str, html: str) -> Dict[str, Any]:
    """Cache a results page loaded in the user's browser."""
    if not isinstance(html, str) or not html.strip():
        raise ClubApiError("html is empty", status_code=400)
    if len(html) > HANDOFF_MAX_CHARS:
        raise ClubApiError("html is too large", status_code=413)
    kind, ident, canonical = classify_handoff_url(url)
    if html_is_cloudflare_challenge(html):
        raise ClubApiError(
            "That page is still the Cloudflare challenge.",
            status_code=409,
            hint=(
                "Wait until the games or results are visible, then send "
                "the page again."
            ),
        )
    if kind == "club":
        return _ingest_club_handoff(ident, canonical, html)
    if kind == "player":
        return _ingest_player_handoff(ident, canonical, html)
    return _ingest_session_handoff(ident, canonical, html)


def _ingest_club_handoff(club_id: str, url: str, html: str) -> Dict[str, Any]:
    info, rows = parse_club_page(html, club_id)
    if not rows:
        raise ClubApiError(
            f"No club games found in the page for club {club_id}",
            status_code=422,
            hint="Send the page after the game table is visible.",
        )
    for row in rows:
        row["listing_source"] = "browser handoff"
    _write_handoff(_club_handoff_path(club_id), html)
    name = info.get("club_name") or club_id
    return {
        "ok": True,
        "kind": "club",
        "url": url,
        "id": club_id,
        "rows": len(rows),
        "club_name": info.get("club_name"),
        "message": f"Saved {len(rows)} games for {name}. Ask again to use them.",
    }


def _ingest_player_handoff(player_id: str, url: str, html: str) -> Dict[str, Any]:
    rows = parse_player_games_html(html, player_id)
    if not rows:
        raise ClubApiError(
            f"No club games found in the page for player {player_id}",
            status_code=422,
            hint="Send the page after the game table is visible.",
        )
    _write_handoff(_player_handoff_path(player_id), html)
    return {
        "ok": True,
        "kind": "player",
        "url": url,
        "id": player_id,
        "rows": len(rows),
        "message": (
            f"Saved {len(rows)} games for player {player_id}. Ask again to use them."
        ),
    }


def _agrees_with_saved_scores(session_id: str, club_id: str, data: Dict[str, Any]) -> bool:
    """False when our tables list this game with another club or with other percentages of the pairs.

    Most games of our lists have no boards here, so a page for them is welcome; but it must not
    show scores that differ from the ones we have.
    """
    club = _club_of_session_from_parquet(session_id)
    if club is None:
        return True
    if club != club_id:
        return False
    sessions = _collect_parquet_rows("sessions", "event_id", [session_id])
    ids = sessions.get_column("id").to_list() if sessions is not None else []
    sections = _collect_parquet_rows("sections", "session_id", ids)
    ids = sections.get_column("id").to_list() if sections is not None else []
    pairs = _collect_parquet_rows("pair_summaries", "section_id", ids)
    if pairs is None or "percentage" not in pairs.columns:
        return True
    saved = {
        str(pair): round(score, 2)
        for pair, score in pairs.select("id", "percentage").iter_rows()
        if score is not None
    }
    page: Dict[str, Any] = {}
    try:
        for session in data.get("sessions") or []:
            for section in session.get("sections") or []:
                for pair in section.get("pair_summaries") or []:
                    if pair.get("percentage") not in (None, ""):
                        page[str(pair.get("id"))] = round(float(pair["percentage"]), 2)
    except (AttributeError, TypeError, ValueError):
        return False
    return not saved or page == saved


def _ingest_session_handoff(session_id: str, url: str, html: str) -> Dict[str, Any]:
    data = session_details_from_html(html)
    if not data:
        raise ClubApiError(
            f"No session results were embedded in the page for {session_id}",
            status_code=422,
            hint="Send the page after the board results are visible.",
        )
    # Every ACBL page has both numbers.
    club_id = str(data.get("club_id_number") or data.get("club_id") or "")
    if str(data.get("id") or "") != session_id or not re.fullmatch(r"[0-9]{1,12}", club_id):
        raise ClubApiError(
            f"The page does not hold the results of session {session_id}",
            status_code=422,
            hint="Send the page of that session, after the board results are visible.",
        )
    marker = _session_handoff_marker(session_id)
    known = find_session_cache(session_id) is not None or _historical_augmented_parquet(session_id) is not None
    if not known:
        if not _agrees_with_saved_scores(session_id, club_id, data):
            raise ClubApiError(
                f"The page does not agree with the saved scores of session {session_id}",
                status_code=422,
                hint="Send the page of that session as my.acbl.org shows it.",
            )
        _write_handoff(_session_handoff_copy(session_id), json.dumps(data, ensure_ascii=False))
    _write_handoff(marker, club_id)
    if known:
        return {
            "ok": True,
            "kind": "session",
            "url": url,
            "id": session_id,
            "club_id": club_id,
            "rows": 1,
            "message": f"Session {session_id} is saved already. Ask again to use it.",
        }
    label = data.get("event_name") or data.get("name") or session_id
    return {
        "ok": True,
        "kind": "session",
        "url": url,
        "id": session_id,
        "club_id": club_id,
        "rows": 1,
        "message": f"Saved session {session_id} ({label}). Ask again to use it.",
    }


def parse_club_page(html: str, club_id: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Club header plus game rows from a club-results HTML listing."""
    soup = BeautifulSoup(html, "html.parser")
    info: Dict[str, Any] = {"club_id": str(club_id)}
    club_info = soup.find("div", class_="col-md-8")
    if club_info:
        h1 = club_info.find("h1")
        h5 = club_info.find("h5")
        link = club_info.find("a")
        if h1:
            info["club_name"] = h1.get_text(strip=True)
        if h5:
            info["location"] = h5.get_text(strip=True)
        if link and link.get("href"):
            info["website"] = link["href"]

    rows: List[Dict[str, Any]] = []
    seen = set()
    for anchor in soup.find_all("a", href=re.compile(r"/club-results/details/\d+$")):
        href = anchor.get("href") or ""
        session_id = href.rstrip("/").split("/")[-1]
        if not session_id or session_id in seen:
            continue
        seen.add(session_id)
        tr = anchor.find_parent("tr")
        cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")] if tr else []
        date_text = cells[0] if cells else None
        rows.append(
            {
                "session_id": session_id,
                "date": date_text,
                "event_name": anchor.get_text(strip=True) or (cells[1] if len(cells) > 1 else None),
                "club_id": str(club_id),
                "details_url": f"{ACBL_ORIGIN}/club-results/details/{session_id}",
            }
        )
    return info, rows


def parse_player_games_html(html: str, player_id: str) -> List[Dict[str, Any]]:
    parsed = parse_acbl_events_from_html(html, f"{ACBL_ORIGIN}/club-results/my-results/{player_id}")
    rows: List[Dict[str, Any]] = []
    soup = BeautifulSoup(html, "html.parser")
    by_id = {}
    for anchor in soup.find_all("a", href=re.compile(r"/club-results/details/\d+$")):
        sid = anchor["href"].rstrip("/").split("/")[-1]
        tr = anchor.find_parent("tr")
        tds = tr.find_all("td") if tr else []
        texts = [td.get_text(" ", strip=True) for td in tds]
        club_id = None
        club_name = None
        if tr:
            club_link = tr.find("a", href=re.compile(r"/club-results/\d+$"))
            if club_link and club_link.get("href"):
                m = re.search(r"/club-results/(\d+)$", club_link["href"])
                if m:
                    club_id = m.group(1)
                club_name = club_link.get_text(strip=True)
        # my-results row cells: Date, Club Name, Event, Session, Last Updated,
        # Score, mps, Color, Links, Personal Scores
        by_id[sid] = {
            "date": texts[0] if texts else None,
            "club_name": club_name or (texts[1] if len(texts) > 1 else None),
            "event": texts[2] if len(texts) > 2 else None,
            "session": texts[3] if len(texts) > 3 else None,
            "score": texts[5] if len(texts) > 5 else None,
            "club_id": club_id,
        }
    for event_id, (_url, _detail_url, msg, club_id) in parsed.items():
        extra = by_id.get(str(event_id), {})
        rows.append(
            {
                "session_id": str(event_id),
                "date": extra.get("date"),
                "club_id": extra.get("club_id") or club_id,
                "club_name": extra.get("club_name"),
                "event": extra.get("event") or msg,
                "session": extra.get("session"),
                "score": extra.get("score"),
                "details_url": f"{ACBL_ORIGIN}/club-results/details/{event_id}",
                "player_id": str(player_id),
                "listing_source": "downloaded from ACBL web",
            }
        )
    return rows


def parse_club_directory_html(html: str) -> List[Dict[str, Any]]:
    match = re.search(r"let\s+address\s*=\s*(\[.*?\]);", html, re.DOTALL)
    if match:
        try:
            address_data = json.loads(match.group(1))
            rows = []
            for item in address_data:
                if not isinstance(item, dict):
                    continue
                if item.get("type") and item.get("type") != "club":
                    continue
                if not item.get("club_id"):
                    continue
                rows.append(item)
            if rows:
                return rows
        except json.JSONDecodeError:
            pass
    match = re.search(r"clubs:JSON\.stringify\(\[([\d,\s]+)\]", html)
    if match:
        return [{"club_id": cid.strip()} for cid in match.group(1).split(",") if cid.strip()]
    return []


def _filter_games_by_date(
    rows: List[Dict[str, Any]],
    start_date: Optional[str],
    end_date: Optional[str],
) -> List[Dict[str, Any]]:
    if not start_date and not end_date:
        return rows

    start = _parse_date_any(start_date)
    end = _parse_date_any(end_date)
    out = []
    for row in rows:
        parsed = _parse_date_any(row.get("date") or row.get("start_date"))
        if parsed is None:
            out.append(row)
            continue
        if start and parsed < start:
            continue
        if end and parsed > end:
            continue
        out.append(row)
    return out


def _games_from_cached_details(club_id: str) -> List[Dict[str, Any]]:
    rows = []
    seen = set()
    for root in CACHE_ROOTS:
        details_dir = root / str(club_id) / "details"
        if not details_dir.is_dir():
            continue
        for path in details_dir.glob("*.data.json"):
            session_id = path.name.replace(".data.json", "")
            if session_id in seen:
                continue
            try:
                data = _load_json(path)
            except Exception:
                continue
            session_id = str(data.get("id") or session_id)
            seen.add(session_id)
            rows.append(
                {
                    "session_id": session_id,
                    "date": data.get("start_date"),
                    "event_name": data.get("name"),
                    "club_id": str(data.get("club_id_number") or club_id),
                    "club_name": data.get("club_name"),
                    "details_url": f"{ACBL_ORIGIN}/club-results/details/{session_id}",
                    "listing_source": (
                        "archive JSON data file"
                        if root == ARCHIVE_CACHE_DIR
                        else "cached downloaded JSON data file"
                    ),
                }
            )
    rows.sort(key=_date_sort_key, reverse=True)
    return rows


def _date_sort_key(row: Dict[str, Any]) -> Tuple[date, str]:
    text = str(row.get("date") or "")
    return (_parse_date_any(text) or date.min, text)


def _player_games_from_cached_details(player_id: str) -> List[Dict[str, Any]]:
    pid = str(player_id)
    rows = []
    seen = set()
    for path in _iter_session_cache_files():
        try:
            data = _load_json(path)
        except Exception:
            continue
        if not _session_has_player(data, pid):
            continue
        session_id = str(data.get("id") or path.name.replace(".data.json", ""))
        if session_id in seen:
            continue
        seen.add(session_id)
        rows.append(
            {
                "session_id": session_id,
                "date": data.get("start_date"),
                "club_id": str(data.get("club_id_number") or path.parent.parent.name),
                "club_name": data.get("club_name"),
                "event": data.get("name"),
                "score": None,
                "details_url": f"{ACBL_ORIGIN}/club-results/details/{session_id}",
                "player_id": pid,
                "listing_source": "cached downloaded JSON data file",
            }
        )
    rows.sort(key=_date_sort_key, reverse=True)
    return rows


def _session_has_player(data: Dict[str, Any], player_id: str) -> bool:
    pid = str(player_id)
    for session in data.get("sessions") or []:
        for section in session.get("sections") or []:
            for pair in section.get("pair_summaries") or []:
                for player in pair.get("players") or []:
                    if str(player.get("id_number") or "") == pid:
                        return True
    return False


def _extract_players_from_session(data: Dict[str, Any], session_id: Optional[str] = None) -> List[Dict[str, Any]]:
    sid = str(session_id or data.get("id") or "")
    club_id = str(data.get("club_id_number") or "")
    rows = []
    seen = set()
    for session in data.get("sessions") or []:
        for section in session.get("sections") or []:
            section_name = section.get("name")
            for pair in section.get("pair_summaries") or []:
                direction = pair.get("direction")
                pair_number = pair.get("pair_number")
                for player in pair.get("players") or []:
                    number = str(player.get("id_number") or "")
                    name = player.get("name")
                    key = (number, name, sid)
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append(
                        {
                            "player_number": number,
                            "player_name": name,
                            "session_id": sid,
                            "club_id": club_id,
                            "club_name": data.get("club_name"),
                            "section": section_name,
                            "direction": direction,
                            "pair_number": pair_number,
                            "city": player.get("city"),
                            "state": player.get("state"),
                        }
                    )
    return rows


def _without_outdated_games(games: pl.LazyFrame, event_id: str) -> pl.LazyFrame:
    """Leave out the versions of a club game that a later, corrected one replaces.

    Step 2b keeps them out of the results and saves their ids beside the results file.
    """
    outdated = AUGMENTED_PARQUET_FILE.with_name("acbl_club_superseded_games.parquet")
    if not outdated.is_file():
        return games
    ids = pl.scan_parquet(outdated).select(pl.col("event_id").cast(pl.String).alias("_outdated"))
    return games.join(ids, left_on=pl.col(event_id).cast(pl.String), right_on="_outdated", how="anti")


def _club_games_from_parquet(club_id: str) -> List[Dict[str, Any]]:
    events = _parquet_scan("events")
    if events is None:
        return []
    df = _collect_retry(
        _without_outdated_games(events.filter(pl.col("club_id_number") == pl.lit(str(club_id))), "id").select(
            "id", "start_date", "name", "club_name", "type", "board_scoring_method"
        )
    )
    if df is None or df.is_empty():
        return []
    rows = [
        {
            "session_id": rec["id"],
            "date": rec["start_date"],
            "event_name": rec["name"],
            "club_id": str(club_id),
            "club_name": rec["club_name"],
            "event_type": rec["type"],
            "board_scoring_method": rec["board_scoring_method"],
            "details_url": f"{ACBL_ORIGIN}/club-results/details/{rec['id']}",
            "listing_source": "historical parquet",
        }
        for rec in df.to_dicts()
        if rec.get("id")
    ]
    # Event ids increase over time; start_date strings (MM/DD/YYYY) do not sort.
    rows.sort(key=lambda r: int(r["session_id"]), reverse=True)
    return rows


def _merge_game_rows(
    fresh: List[Dict[str, Any]], history: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Fresh (live-scraped) rows first, then history rows they don't cover."""
    seen = {str(r.get("session_id")) for r in fresh}
    return fresh + [r for r in history if str(r.get("session_id")) not in seen]


def club_games(
    club_id: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    limit: Optional[int] = None,
    refresh: bool = False,
) -> Dict[str, Any]:
    cid = str(club_id).strip()
    if not cid.isdigit():
        raise ClubApiError("club_id must be a numeric ACBL club number", status_code=400)
    cap = clamp_limit(limit)
    source_url = f"{ACBL_ORIGIN}/club-results/{cid}"
    html_cache = CACHE_DIR / cid / f"{cid}.html"
    games_cache = CACHE_DIR / cid / f"{cid}.games.json"
    cached = True
    complete = False
    source = "cache"
    fetched_at: Optional[str] = None
    rows: List[Dict[str, Any]] = []
    info: Dict[str, Any] = {"club_id": cid}

    parquet_rows = _club_games_from_parquet(cid)
    handed = _club_games_from_handoff(
        cid,
        parquet_rows,
        start_date=start_date,
        end_date=end_date,
        cap=cap,
    )
    if handed is not None:
        return handed
    if parquet_rows:
        rows = parquet_rows
        info["club_name"] = parquet_rows[0].get("club_name")
        source = "parquet"
        complete = True  # full history through the last stage-1b run
        fetched_at = _parquet_updated_iso()
    elif not refresh:
        payload = _own_listing(games_cache)
        if payload is not None:
            info = payload.get("info") or info
            rows = payload.get("games") or []
            for row in rows:
                row["listing_source"] = "cached game-list JSON (originally web)"
            complete = bool(payload.get("complete"))
            fetched_at = _file_mtime_iso(games_cache)
        elif html_cache.is_file() and html_cache.stat().st_size > 2048:
            # Legacy HTML cache; completeness unknown, so treat as partial.
            info, rows = parse_club_page(html_cache.read_text(encoding="utf-8"), cid)
            for row in rows:
                row["listing_source"] = "cached club-page HTML"
            fetched_at = _file_mtime_iso(html_cache)
        else:
            rows = _games_from_cached_details(cid)
            if rows:
                info["club_name"] = rows[0].get("club_name")
                fetched_at = _newest_mtime_iso(
                    p for root in CACHE_ROOTS for p in (root / cid / "details").glob("*.data.json")
                )

    # Scrape when asked to refresh, when nothing local answers, or when a
    # partial cache cannot satisfy a request for more rows than it holds.
    if (refresh or not rows or (not complete and len(rows) < cap)) and _live_allowed():
        scrape_limit = min(cap, GAP_SCRAPE_LIMIT) if parquet_rows else cap
        try:
            html, live_complete = _playwright_paginated_html(
                source_url, limit=scrape_limit, count_items=_count_detail_links
            )
        except ClubApiError:
            if not rows:
                raise
            # Scrape failed (e.g. Cloudflare); serve what the caches have.
        else:
            html_cache.parent.mkdir(parents=True, exist_ok=True)
            html_cache.write_text(html, encoding="utf-8")
            info, live_rows = parse_club_page(html, cid)
            for row in live_rows:
                row["listing_source"] = "downloaded from ACBL web"
            _save_json(games_cache, {"info": info, "games": live_rows, "complete": live_complete})
            # Parquet history extends a limit-truncated live listing.
            rows = _merge_game_rows(live_rows, parquet_rows)
            complete = live_complete or bool(parquet_rows)
            cached = False
            source = "live+parquet" if parquet_rows else "live"
            fetched_at = _now_iso()

    rows = _filter_games_by_date(rows, start_date, end_date)
    meta = {
        "source_url": source_url,
        "source": source,
        "cached": cached,
        "complete": complete,
        "fetched_at": fetched_at,
        "club": info,
    }
    if rows:
        # rows_to_table: parquet and live rows have slightly different keys.
        return rows_to_table(rows, limit=cap, meta=meta)
    return dataframe_to_table(
        pl.DataFrame(
            schema={"session_id": pl.Utf8, "date": pl.Utf8, "event_name": pl.Utf8, "club_id": pl.Utf8, "details_url": pl.Utf8}
        ),
        limit=cap,
        meta=meta,
    )


def club_info(club_id: str, refresh: bool = False) -> Dict[str, Any]:
    table = club_games(club_id, limit=1, refresh=refresh)
    inner_meta = table.get("meta") or {}
    info = inner_meta.get("club") or {"club_id": str(club_id)}
    if not info.get("club_name"):
        cached = _games_from_cached_details(str(club_id))
        if cached:
            info["club_name"] = cached[0].get("club_name")
    rows = [info]
    return rows_to_table(
        rows,
        limit=1,
        meta={
            "source_url": f"{ACBL_ORIGIN}/club-results/{club_id}",
            "cached": inner_meta.get("cached"),
            "fetched_at": inner_meta.get("fetched_at"),
        },
    )


def _player_games_from_parquet(player_id: str) -> List[Dict[str, Any]]:
    """Full club-game history for a player from the stage-1b parquets:
    players -> pair_summaries -> sections -> sessions -> events."""
    players = _parquet_scan("players")
    pairs = _parquet_scan("pair_summaries")
    sections = _parquet_scan("sections")
    sessions = _parquet_scan("sessions")
    events = _parquet_scan("events")
    if any(lf is None for lf in (players, pairs, sections, sessions, events)):
        return []
    lazy = (
        players.filter(pl.col("id_number") == pl.lit(str(player_id)))
        .select("pair_summary_id")
        .join(
            pairs.select(pl.col("id").alias("pair_summary_id"), "section_id", "percentage"),
            on="pair_summary_id",
        )
        .join(
            sections.select(pl.col("id").alias("section_id"), "session_id"),
            on="section_id",
        )
        .join(
            sessions.select(pl.col("id").alias("session_id"), "event_id", "game_date"),
            on="session_id",
        )
        .join(
            events.select(
                pl.col("id").alias("event_id"),
                pl.col("name").alias("event_name"),
                "club_id_number",
                "club_name",
            ),
            on="event_id",
        )
        .unique(subset="event_id", keep="first")
    )
    df = _collect_retry(_without_outdated_games(lazy, "event_id"))
    if df is None or df.is_empty():
        return []
    rows = []
    for rec in df.to_dicts():
        eid = rec.get("event_id")
        if not eid:
            continue
        pct = rec.get("percentage")
        rows.append(
            {
                "session_id": str(eid),
                "date": str(rec.get("game_date") or "")[:10] or None,
                "club_id": rec.get("club_id_number"),
                "club_name": rec.get("club_name"),
                "event": rec.get("event_name"),
                "score": f"{pct}%" if pct not in (None, "") else None,
                "details_url": f"{ACBL_ORIGIN}/club-results/details/{eid}",
                "player_id": str(player_id),
                "listing_source": "historical parquet",
            }
        )
    rows.sort(key=lambda r: int(r["session_id"]), reverse=True)
    return rows


def player_games(
    player_id: str,
    limit: Optional[int] = None,
    refresh: bool = False,
) -> Dict[str, Any]:
    pid = str(player_id).strip()
    if not pid.isdigit():
        raise ClubApiError("player_id must be a numeric ACBL player number", status_code=400)
    cap = clamp_limit(limit)
    source_url = f"{ACBL_ORIGIN}/club-results/my-results/{pid}"
    cache_file = CACHE_DIR / "_players" / f"{pid}.games.json"
    cached = True
    complete = False
    source = "cache"
    fetched_at: Optional[str] = None
    rows: List[Dict[str, Any]] = []
    refresh_error: Optional[str] = None
    refresh_attempts: List[Dict[str, Any]] = []

    parquet_rows = _player_games_from_parquet(pid)
    handed = _player_games_from_handoff(pid, parquet_rows, cap)
    if handed is not None:
        return handed
    if parquet_rows:
        rows = parquet_rows
        source = "parquet"
        complete = True  # full history through the last stage-1b run
        fetched_at = _parquet_updated_iso()
    elif not refresh:
        payload = _own_listing(cache_file)
        if payload is not None:
            if isinstance(payload, dict):
                rows = payload.get("games") or []
                complete = bool(payload.get("complete"))
            else:
                # Legacy cache: bare list, completeness unknown.
                rows = payload or []
            for row in rows:
                row["listing_source"] = "cached game-list JSON (originally web)"
            fetched_at = _file_mtime_iso(cache_file)
        if not rows:
            rows = _player_games_from_cached_details(pid)
            if rows:
                fetched_at = _newest_mtime_iso(_iter_session_cache_files())

    # Scrape when asked to refresh, when nothing local answers, or when a
    # partial cache cannot satisfy a request for more rows than it holds.
    if (refresh or not rows or (not complete and len(rows) < cap)) and _live_allowed():
        scrape_limit = min(cap, GAP_SCRAPE_LIMIT) if parquet_rows else cap
        html: Optional[str] = None
        live_complete = False
        last_error: Optional[ClubApiError] = None
        # A headed browser/profile startup can fail transiently even when the
        # Cloudflare clearance is valid. A stale fallback is especially harmful
        # here because the caller uses the first row as "latest game".
        attempts = 2 if refresh else 1
        for attempt in range(attempts):
            try:
                html, live_complete = _playwright_paginated_html(
                    source_url, limit=scrape_limit, count_items=_count_detail_links
                )
                refresh_attempts.append(
                    {"attempt": attempt + 1, "status": "success"}
                )
                last_error = None
                break
            except ClubApiError as exc:
                refresh_attempts.append(
                    {
                        "attempt": attempt + 1,
                        "status": "error",
                        "status_code": exc.status_code,
                        "detail": exc.detail,
                    }
                )
                last_error = exc
                if isinstance(exc, (ScrapeBusyError, HistoryOnlyError)):
                    break  # a second wait would find the same fetch still running
                if attempt + 1 < attempts:
                    time.sleep(1.0)
        if html is None:
            if not rows and last_error is not None:
                raise last_error
            # Serve history, but report that the requested refresh failed.
            refresh_error = last_error.detail if last_error is not None else "Unknown scrape failure"
        else:
            live_rows = parse_player_games_html(html, pid)
            if live_rows:
                _save_json(cache_file, {"games": live_rows, "complete": live_complete})
                # Parquet history extends a limit-truncated live listing.
                rows = _merge_game_rows(live_rows, parquet_rows)
                complete = live_complete or bool(parquet_rows)
                cached = False
                source = "live+parquet" if parquet_rows else "live"
                fetched_at = _now_iso()

    if not rows:
        raise ClubApiError(
            f"No club games found for player {pid}",
            status_code=404,
            hint="Confirm the ACBL number, or generate cache by loading a postmortem for that player.",
        )
    return rows_to_table(
        rows,
        limit=cap,
        meta={
            "source_url": source_url,
            "source": source,
            "cached": cached,
            "complete": complete,
            "fetched_at": fetched_at,
            "refresh_failed": refresh_error is not None,
            "refresh_error": refresh_error,
            "refresh_attempts": refresh_attempts,
        },
    )


def _download_session(sid: str) -> Tuple[Dict[str, Any], pathlib.Path]:
    """Fetch a game's page from ACBL and save it. The caller holds the browser."""
    time.sleep(NAV_SLEEP_SECONDS)
    data = get_club_results_details_data_playwright(
        f"{ACBL_ORIGIN}/club-results/details/{sid}", headless=True, verbose=False)
    if not data:
        raise ClubApiError(
            f"No details JSON for session {sid} (team events are not supported)",
            status_code=404,
            hint="Pair matchpoint games embed var data = {...} on the details page.",
        )
    club_id = str(data.get("club_id_number") or data.get("club_id") or "unknown")
    path = _session_cache_path(club_id, sid)
    _save_json(path, data)
    try:
        from acbl_recent_update import remember_session_json

        remember_session_json(path)
    except Exception as exc:
        print(f"[recent] could not store session {sid}: {exc}", flush=True)
    return data, path


def _fetch_session_json(
    session_id: str,
    refresh: bool = False,
    allow_live: bool = True,
) -> Tuple[Dict[str, Any], bool, pathlib.Path]:
    sid = str(session_id).strip()
    if not sid.isdigit():
        raise ClubApiError("session_id must be a numeric club event id", status_code=400)
    handoff_path = _fresh_session_handoff_path(sid)
    if handoff_path is not None:
        return _load_json(handoff_path), True, handoff_path
    cached_path = find_session_cache(sid)
    if cached_path is not None and not refresh:
        return _load_json(cached_path), True, cached_path
    if cached_path is not None and _parquet_scan("events") is not None:
        known = _collect_retry(
            _parquet_scan("events")
            .filter(pl.col("id").cast(pl.Utf8) == sid)
            .select("id")
            .head(1)
        )
        if known is not None and not known.is_empty():
            return _load_json(cached_path), True, cached_path
    if not allow_live:
        raise ClubApiError(
            f"Raw tables for session {sid} are absent from normalized session parquets and JSON archive",
            status_code=404,
            hint=(
                "Use the club postmortem boards, schema, or SQL tools for "
                "historical sessions in the augmented parquet."
            ),
        )

    try:
        with _scrape_slot():
            data, path = _download_session(sid)
    except ClubApiError:
        raise
    except Exception as exc:
        raise ClubApiError(
            f"Failed to fetch session {sid}: {exc}",
            status_code=502,
            hint=CLOUDFLARE_HINT,
        ) from exc
    return data, False, path


def session_raw(session_id: str, refresh: bool = False) -> Dict[str, Any]:
    """Verbatim details JSON for one session.

    Unlike the table endpoints this preserves the nested structure, which the
    postmortem app needs for create_club_dfs / merge_clean_augment_club_dfs.
    """
    data, _cached, _path = _fetch_session_json(session_id, refresh=refresh)
    return data


def session_raw_with_source(
    session_id: str, refresh: bool = False
) -> Tuple[Dict[str, Any], str]:
    """Raw session JSON plus a human-readable provenance label."""
    data, cached, path = _fetch_session_json(session_id, refresh=refresh)
    if path == _session_handoff_copy(session_id):
        source = HANDOFF_SOURCE
    elif not cached:
        source = "downloaded from ACBL web"
    elif path.is_relative_to(ARCHIVE_CACHE_DIR):
        source = "archive JSON data file"
    else:
        source = "cached downloaded JSON data file"
    return data, source


def _session_kind(session_id: str) -> str:
    return "club" if str(session_id).isdigit() else "tournament"


def _scan_historical_session(
    path: pathlib.Path, kind: str, sid: str
) -> Optional[bytes]:
    """One session's rows from the monolith as parquet bytes; None if absent."""
    lazy = pl.scan_parquet(path)
    id_column = "event_id" if kind == "club" else "session_id"
    schema = lazy.collect_schema()
    if id_column not in schema.names():
        raise ClubApiError(
            f"{path.name} does not contain {id_column}",
            status_code=500,
        )
    # Preserve Parquet predicate pushdown. Casting the 81 GiB monolith's
    # event_id to String forced a full scan before applying the filter.
    id_value: Any = int(sid) if schema[id_column].is_integer() else sid
    frame = _collect_retry(lazy.filter(pl.col(id_column) == id_value))
    if frame is None:
        raise ClubApiError(
            f"Could not read historical postmortem {sid}",
            status_code=503,
            hint="The augmented parquet may be updating; retry shortly.",
        )
    if frame.is_empty():
        return None
    output = io.BytesIO()
    frame.write_parquet(output, compression="zstd")
    return output.getvalue()


def _historical_augmented_parquet(
    session_id: str,
) -> Optional[Tuple[bytes, Dict[str, Any]]]:
    sid = str(session_id)
    kind = _session_kind(sid)
    path = (
        AUGMENTED_PARQUET_FILE
        if kind == "club"
        else TOURNAMENT_AUGMENTED_PARQUET_FILE
    )
    if not path.is_file():
        return None

    key = (f"{path}:{sid}", path.stat().st_mtime)
    with _AUGMENTED_SESSION_LOCK:
        cached = _AUGMENTED_SESSION_CACHE.get(key)
        missing = key in _AUGMENTED_SESSION_MISSES
        scan_lock = _AUGMENTED_SESSION_SCAN_LOCKS.setdefault(
            key, threading.Lock())
    if cached is None and not missing:
        with scan_lock:
            with _AUGMENTED_SESSION_LOCK:
                cached = _AUGMENTED_SESSION_CACHE.get(key)
                missing = key in _AUGMENTED_SESSION_MISSES
            if cached is None and not missing:
                try:
                    cached = _scan_historical_session(path, kind, sid)
                finally:
                    with _AUGMENTED_SESSION_LOCK:
                        _AUGMENTED_SESSION_SCAN_LOCKS.pop(key, None)
                with _AUGMENTED_SESSION_LOCK:
                    if cached is None:
                        if len(_AUGMENTED_SESSION_MISSES) >= _AUGMENTED_SESSION_MISSES_MAX:
                            _AUGMENTED_SESSION_MISSES.pop(
                                next(iter(_AUGMENTED_SESSION_MISSES)))
                        _AUGMENTED_SESSION_MISSES[key] = True
                    else:
                        if len(_AUGMENTED_SESSION_CACHE) >= _AUGMENTED_SESSION_MAX:
                            _AUGMENTED_SESSION_CACHE.pop(
                                next(iter(_AUGMENTED_SESSION_CACHE)))
                        _AUGMENTED_SESSION_CACHE[key] = cached
    if cached is None:
        if kind == "tournament":
            _record_tournament_parquet_query(sid, False)
        else:
            _record_club_parquet_query(sid, False)
        return None
    if kind == "tournament":
        _record_tournament_parquet_query(sid, True)
    else:
        _record_club_parquet_query(sid, True)
    return cached, {
        "source": f"historical {kind} augmented parquet",
        "source_tier": "historical",
        "source_file": path.name,
        "session_id": sid,
        "kind": kind,
        "fetched_at": _file_mtime_iso(path),
    }


def _postmortem_cache_file(session_id: str, player_id: str) -> pathlib.Path:
    safe_session = re.sub(r"[^A-Za-z0-9_.-]", "_", str(session_id))
    safe_player = re.sub(r"[^A-Za-z0-9_.-]", "_", str(player_id))
    return POSTMORTEM_CACHE_DIR / f"{safe_session}-{safe_player}.parquet"


def _validated_postmortem_cache(
    cache_file: pathlib.Path, player_id: str, session_id: str
) -> Optional[bytes]:
    """Normalize legacy float IDs and reject caches for the wrong player."""
    try:
        frame = pl.read_parquet(cache_file)
    except Exception:
        cache_file.unlink(missing_ok=True)
        return None
    if _session_kind(session_id) == "tournament":
        if "_api_cache_version" not in frame.columns or not (
            (
                frame.get_column("_api_cache_version").drop_nulls()
                == _POSTMORTEM_CACHE_VERSION
            ).all()
        ):
            # Version 1 tournament caches rotated already-given-first names
            # (Robert Salita -> Salita Robert). Rebuild once from the official
            # API rather than attempting an ambiguous name heuristic.
            cache_file.unlink(missing_ok=True)
            return None
    player_columns = [
        name for name in (f"Player_ID_{seat}" for seat in "NESW")
        if name in frame.columns
    ]
    if not player_columns:
        cache_file.unlink(missing_ok=True)
        return None
    kept = postmortem_view(frame)
    extra_columns = kept.width < frame.width  # a file from before the column list
    frame = kept
    has_legacy_float_ids = any(
        frame.filter(
            pl.col(name).cast(pl.String).str.ends_with(".0")
        ).height > 0
        for name in player_columns
    )
    frame = frame.with_columns(
        pl.col(name)
        .cast(pl.String)
        .str.strip_chars()
        .str.replace(r"\.0$", "")
        .alias(name)
        for name in player_columns
    )
    pid = str(player_id).strip()
    if not any(
        frame.filter(pl.col(name) == pid).height > 0
        for name in player_columns
    ):
        cache_file.unlink(missing_ok=True)
        return None
    # Half a report of a one-winner game, from before these games were left out. The file stays: it tells the reason at once.
    why = why_no_stored_report(frame, pid) if _session_kind(session_id) == "club" else None
    if why is not None:
        raise _no_report_error(why)
    if has_legacy_float_ids or extra_columns:
        built_at = cache_file.stat().st_mtime
        temp_file = cache_file.with_suffix(
            f".{threading.get_ident()}.validated.tmp.parquet")
        frame.write_parquet(temp_file, compression="zstd")
        os.utime(temp_file, (built_at, built_at))  # the answers report this as fetched_at
        os.replace(temp_file, cache_file)
    return cache_file.read_bytes()


def _require_tournament_api_key() -> str:
    if not ACBL_API_KEY:
        raise ClubApiError(
            "The ACBL tournament API bearer token is not configured",
            status_code=503,
            hint="Set ACBL_API_KEY on the unified ACBL API process.",
        )
    return ACBL_API_KEY


def _tournament_api_get(
    url: str, params: Optional[Dict[str, Any]] = None
) -> requests.Response:
    global _LAST_TOURNAMENT_API_SUCCESS, _TOURNAMENT_API_REJECTED
    _refuse_live()
    if _TOURNAMENT_API_REJECTED is not None:
        raise ClubApiError(
            f"The ACBL tournament API is not used: {_TOURNAMENT_API_REJECTED}",
            status_code=503,
            hint="Tournament lists and results come from the downloaded history.",
        )
    response = requests.get(
        url,
        params=params,
        headers={
            "accept": "application/json",
            "Authorization": f"Bearer {_require_tournament_api_key()}",
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36"
            ),
        },
        timeout=60,
    )
    if not response.ok:
        try:
            payload = response.json()
            detail = (
                payload.get("detail")
                or payload.get("message")
                or payload.get("error")
                or "; ".join(payload.get("messages") or [])
                or response.text[:500]
            )
        except ValueError:
            detail = response.text[:500]
        if response.status_code in (401, 403):
            _TOURNAMENT_API_REJECTED = (
                f"its token was rejected (HTTP {response.status_code}: {detail}) at {_now_iso()}")
        raise ClubApiError(
            f"ACBL tournament API returned HTTP {response.status_code}: {detail}",
            status_code=(
                response.status_code
                if 400 <= response.status_code < 500
                else 502
            ),
            hint="The official ACBL tournament API rejected this request.",
        )
    _LAST_TOURNAMENT_API_SUCCESS = _now_iso()
    return response


def tournament_session_data(
    session_id: str, refresh: bool = False
) -> Tuple[Dict[str, Any], str]:
    sid = str(session_id)
    cache_file = TOURNAMENT_CACHE_DIR / f"{sid}.session.json"
    if cache_file.is_file() and not refresh:
        return _load_json(cache_file), "tournament API JSON cache"
    response = _tournament_api_get(
        "https://api.acbl.org/v1/tournament/session",
        {"id": sid, "full_monty": 1},
    )
    data = response.json()
    _save_json(cache_file, data)
    return data, "live ACBL tournament API"


def historical_club_player_sessions(
    player_id: str, limit: Optional[int] = None
) -> Dict[str, Any]:
    """Club sessions for a player that are guaranteed present in the monolith."""
    pid = str(player_id).strip()
    if not pid.isdigit():
        raise ClubApiError(
            "player_id must be a numeric ACBL player number", status_code=400)
    path = AUGMENTED_PARQUET_FILE
    if not path.is_file():
        raise ClubApiError(
            "Club augmented parquet is unavailable", status_code=503)
    lazy = pl.scan_parquet(path)
    names = set(lazy.collect_schema().names())
    player_columns = [
        f"Player_ID_{seat}" for seat in "NESW"
        if f"Player_ID_{seat}" in names
    ]
    if "event_id" not in names or not player_columns:
        raise ClubApiError(
            "Club augmented parquet lacks session/player columns",
            status_code=500,
        )
    seat_matches = {
        seat: pl.col(f"Player_ID_{seat}").cast(pl.String) == pid
        for seat in "NESW"
        if f"Player_ID_{seat}" in names
    }
    player_match = pl.any_horizontal(list(seat_matches.values()))
    pair_score = (
        pl.when(
            seat_matches.get("N", pl.lit(False))
            | seat_matches.get("S", pl.lit(False))
        ).then(pl.col("Pct_NS"))
        .when(
            seat_matches.get("E", pl.lit(False))
            | seat_matches.get("W", pl.lit(False))
        ).then(pl.col("Pct_EW"))
        .otherwise(None)
    )
    expressions = [
        pl.col("event_id").cast(pl.String).alias("session_id"),
        pl.col("Date") if "Date" in names else pl.lit(None).alias("Date"),
        (
            pl.col("club_name")
            if "club_name" in names else pl.lit(None).alias("club_name")
        ),
        (
            pl.col("event_name")
            if "event_name" in names else pl.lit(None).alias("event_name")
        ),
        pair_score.alias("score"),
    ]
    frame = _collect_retry(
        lazy.filter(player_match)
        .select(expressions)
        .group_by("session_id")
        .agg(
            pl.col("Date").first(),
            pl.col("club_name").first(),
            pl.col("event_name").first(),
            (pl.col("score").mean() * 100).alias("score"),
        )
        .sort("Date", descending=True)
        .limit(clamp_limit(limit))
    )
    if frame is None:
        raise ClubApiError(
            "Could not read historical club postmortem sessions",
            status_code=503,
        )
    rows = [
        {
            "session_id": row["session_id"],
            "date": _jsonable(row.get("Date")),
            "club_name": row.get("club_name"),
            "event": row.get("event_name"),
            "session": None,
            "score": (
                f"{float(row['score']):.2f}%"
                if row.get("score") is not None else None
            ),
            "details_url": (
                f"{ACBL_ORIGIN}/club-results/details/{row['session_id']}"
            ),
            "listing_source": "historical club augmented parquet",
            "boards": True,
        }
        for row in frame.to_dicts()
    ]
    return rows_to_table(
        rows,
        limit=clamp_limit(limit),
        meta={
            "source": "historical club augmented parquet",
            "source_file": path.name,
            "fetched_at": _file_mtime_iso(path),
        },
    )


def _tournament_results_url(session_id: str) -> Optional[str]:
    """Public web2 recap. live.acbl.org NABC pages require login."""
    session = str(session_id).strip()
    if not session:
        return None
    nabc = re.match(r"^(NABC\d+)", session, re.IGNORECASE)
    if nabc:
        return (
            "https://web2.acbl.org/tournaments/Results/NABC/"
            f"{nabc.group(1).upper()}.HTM"
        )
    sanction = re.match(r"^(\d{7})(?:-|$)", session)
    if sanction:
        code = sanction.group(1)
        return (
            "https://web2.acbl.org/tournaments/results/"
            f"20{code[:2]}/{code[2:4]}/{code}.htm"
        )
    return None


def _historical_tournament_player_sessions(
    player_id: str,
) -> List[Dict[str, Any]]:
    path = TOURNAMENT_AUGMENTED_PARQUET_FILE
    if not path.is_file():
        return []
    pid = str(player_id)
    lazy = pl.scan_parquet(path)
    names = set(lazy.collect_schema().names())
    player_columns = [
        f"Player_ID_{seat}" for seat in "NESW"
        if f"Player_ID_{seat}" in names
    ]
    if not player_columns or "session_id" not in names:
        return []
    is_ns = (
        (pl.col("Player_ID_N").cast(pl.String) == pid)
        | (pl.col("Player_ID_S").cast(pl.String) == pid)
    )
    is_ew = (
        (pl.col("Player_ID_E").cast(pl.String) == pid)
        | (pl.col("Player_ID_W").cast(pl.String) == pid)
    )
    expressions = [
        pl.col("session_id"),
        pl.col("Date") if "Date" in names else pl.lit(None).alias("Date"),
        (
            pl.col("event_name")
            if "event_name" in names
            else pl.lit(None).alias("event_name")
        ),
        (
            pl.when(is_ns).then(pl.col("Pct_NS"))
            .when(is_ew).then(pl.col("Pct_EW"))
            .otherwise(None).alias("score")
        ),
        pl.when(is_ns).then(pl.lit("NS")).otherwise(pl.lit("EW")).alias("sides"),
    ]
    frame = _collect_retry(
        lazy.filter(is_ns | is_ew)
        .select(expressions)
        .group_by("session_id")
        .agg(
            pl.col("Date").first(),
            pl.col("event_name").first(),
            pl.col("score").mean(),
            pl.col("sides").unique(),
        )
        .sort("Date", descending=True)
    )
    if frame is None:
        return []
    return [
        {
            "session_id": row["session_id"],
            "date": _jsonable(row.get("Date")),
            "tournament_name": None,
            "event_name": row.get("event_name"),
            "session": None,
            "score": (
                f"{float(row['score']) * 100:.2f}%"
                if row.get("score") is not None else None
            ),
            "event_type": "Pairs",
            "boards": True,
            "unavailable_reason": None,
            "details_url": _tournament_results_url(str(row["session_id"])),
            "listing_source": "historical tournament augmented parquet",
            **(
                {"unavailable_reason": both_ways.REASON, "no_report": both_ways.LISTED}
                if both_ways.leaves_out(row["sides"]) else {}
            ),
        }
        for row in frame.to_dicts()
    ]


def _live_tournament_player_sessions(
    player_id: str,
    *,
    listing_source: str = "live ACBL tournament API",
) -> List[Dict[str, Any]]:
    url: Optional[str] = (
        "https://api.acbl.org/v1/tournament/player/history_query")
    params: Optional[Dict[str, Any]] = {
        "acbl_number": str(player_id),
        "page": 1,
        "page_size": 50,
        "start_date": "1900-01-01",
    }
    rows: List[Dict[str, Any]] = []
    while url:
        payload = _tournament_api_get(url, params).json()
        params = None
        for item in payload.get("data") or []:
            sid = str(item.get("session_id") or "")
            if not sid:
                continue
            event = item.get("event") or {}
            event_type = str(
                event.get("game_type")
                or item.get("score_score_type")
                or ""
            ).strip()
            has_boards = event_type.lower() in {
                "pairs", "matchpoints", "imp pairs", "board-a-match"
            }
            rows.append(
                {
                    "session_id": sid,
                    "date": item.get("date"),
                    "tournament_name": item.get("score_tournament_name"),
                    "event_name": item.get("score_event_name"),
                    "session": item.get("score_session_time_description"),
                    "score": item.get("percentage") if has_boards else None,
                    "event_type": event_type or None,
                    "boards": has_boards,
                    "unavailable_reason": (
                        None if has_boards else "no_board_results"
                    ),
                    "details_url": _tournament_results_url(sid),
                    "listing_source": listing_source,
                }
            )
        url = payload.get("next_page_url")
    return rows


def tournament_player_sessions(
    player_id: str,
    limit: Optional[int] = None,
    refresh: bool = False,
    tournament_name: Optional[str] = None,
) -> Dict[str, Any]:
    pid = str(player_id).strip()
    if not pid.isdigit():
        raise ClubApiError(
            "player_id must be a numeric ACBL player number", status_code=400)
    cap = clamp_limit(limit)
    historical = _historical_tournament_player_sessions(pid)
    cache_file = TOURNAMENT_CACHE_DIR / f"{pid}.sessions.json"
    live: List[Dict[str, Any]] = []
    live_error: Optional[str] = None
    fetched_live = False
    if refresh and _live_allowed():
        try:
            live = _live_tournament_player_sessions(pid)
            _save_json(cache_file, live)
            fetched_live = True
        except (ClubApiError, requests.RequestException) as exc:
            live_error = str(exc)
            if cache_file.is_file():
                live = _load_json(cache_file)
    elif cache_file.is_file():
        live = _load_json(cache_file)
        for row in live:
            row["listing_source"] = "tournament API cache"
            if "boards" not in row:
                label = " ".join(
                    str(row.get(key) or "")
                    for key in ("event_type", "event_name")
                ).lower()
                row["boards"] = not any(
                    token in label
                    for token in ("swiss", "knockout", " ko", "teams")
                )
                row["unavailable_reason"] = (
                    None if row["boards"] else "no_board_results"
                )
                if not row["boards"]:
                    row["score"] = None
    if not historical and not live and not refresh and _live_allowed():
        try:
            live = _live_tournament_player_sessions(pid)
            _save_json(cache_file, live)
            fetched_live = True
        except (ClubApiError, requests.RequestException) as exc:
            live_error = str(exc)
    merged = {str(row["session_id"]): row for row in live}
    # Historical rows are known to have board-level postmortems and must not
    # be relabeled as live merely because the listing API also returned them.
    # The official player-history percentage is the published session result;
    # averaging board percentages from the augmented rows is only an estimate.
    for row in historical:
        sid = str(row["session_id"])
        official = merged.get(sid)
        if official is not None:
            row = {
                **row,
                "score": official.get("score"),
                "score_source": "official ACBL tournament player history",
                "parquet_board_average": row.get("score"),
                "tournament_name": official.get("tournament_name"),
                "session": official.get("session"),
                "event_type": official.get("event_type") or row.get("event_type"),
            }
        else:
            row = {
                **row,
                "score_source": "mean board percentage from historical parquet",
            }
        merged[sid] = row
    rows = sorted(
        merged.values(),
        key=lambda row: (str(row.get("date") or ""), str(row["session_id"])),
        reverse=True,
    )
    name_query = str(tournament_name or "").strip()
    if name_query:
        matched_rows = []
        for row in rows:
            candidate = " ".join(
                str(row.get(key) or "")
                for key in ("tournament_name", "event_name", "event_type")
            )
            score = float(fuzz.WRatio(name_query, candidate))
            if score >= 55.0:
                matched_rows.append({**row, "match_score": round(score, 1)})
        rows = sorted(
            matched_rows,
            key=lambda row: (
                -float(row["match_score"]),
                str(row.get("date") or ""),
            ),
        )
    return rows_to_table(
        rows,
        limit=cap,
        meta={
            "source": "live+historical" if live and historical else (
                "live/cache" if live else "historical parquet"),
            "refresh_failed": live_error is not None,
            "refresh_error": live_error,
            "live_api_available": _TOURNAMENT_API_REJECTED is None,
            # After a failed refresh the rows are history: date them by the
            # newest of the last live listing and the augmented parquet.
            "fetched_at": (
                _now_iso() if fetched_live
                else max(
                    (stamp for stamp in (
                        _file_mtime_iso(cache_file) if live else None,
                        _file_mtime_iso(TOURNAMENT_AUGMENTED_PARQUET_FILE),
                    ) if stamp),
                    default=None,
                )
            ),
        },
    )


def _cached_tournament_listing(
    player_id: str, session_id: str
) -> Optional[Dict[str, Any]]:
    cache_file = TOURNAMENT_CACHE_DIR / f"{player_id}.sessions.json"
    if not cache_file.is_file():
        return None
    for row in _load_json(cache_file):
        if str(row.get("session_id")) == str(session_id):
            return row
    return None


def _with_tournament_listing_meta(
    meta: Dict[str, Any], player_id: str, session_id: str
) -> Dict[str, Any]:
    if _session_kind(session_id) != "tournament":
        return meta
    listing = _cached_tournament_listing(player_id, session_id)
    if listing is None:
        return meta
    return {
        **meta,
        "official_session_score": listing.get("score"),
        "score_source": "official ACBL tournament player history",
        "tournament_name": listing.get("tournament_name"),
        "event_name": listing.get("event_name"),
        "session": listing.get("session"),
    }


def _no_report_error(why: NoReport, as_of: str = "") -> ClubApiError:
    """The sentence for the reader. The hint tells the callers that it is an answer and no failure."""
    return ClubApiError(f"{why}{as_of}", status_code=422, hint=f"{NO_REPORT_HINT}{why.reason}")


def _ask_acbl_again(session_id: str) -> Optional[Tuple[Dict[str, pl.DataFrame], Dict[str, Any]]]:
    """The tables of a game whose saved page is old, from ACBL's page of now. None when it does not come in time."""
    if not _live_allowed() or time.time() - _ASKED_AGAIN.get(session_id, 0) < ASK_AGAIN_PAUSE_S:
        return None

    def fetch() -> Tuple[Dict[str, Any], pathlib.Path]:
        page = find_session_cache(session_id)
        if page is not None and time.time() - page.stat().st_mtime < ASK_AGAIN_PAGE_AGE_S:
            return _load_json(page), page       # another visitor's request has just brought it
        return _download_session(session_id)

    try:
        data, path = _bounded_scrape(fetch)
        return _page_dataframes(session_id, data, False, path)
    except Exception as exc:
        print(f"[club] session {session_id}: no newer page from ACBL ({exc})", flush=True)
        return None
    finally:
        _ASKED_AGAIN[session_id] = time.time()


def _raise_if_no_report(
    session_id: str, player_id: str, may_ask: bool
) -> Optional[Tuple[Dict[str, pl.DataFrame], Dict[str, Any]]]:
    """Say why a club game has no report when its saved page or ACBL's lists show it.

    What was missing when an old page of a recent game was saved can be there by now: with may_ask, ACBL's page is
    read once more, and if a report can be made of it, its tables are returned. Otherwise the sentence says of which
    day the saved page is.
    """
    try:
        tables, meta = session_dataframes(session_id, allow_live=False)
    except ClubApiError as exc:
        if str(exc.hint).startswith(NO_REPORT_HINT):
            raise
        tables = _club_game_lists(session_id)
        event = tables.get("event", pl.DataFrame())
        meta = {"fetched_at": _parquet_updated_iso(), "start_date": event["start_date"][0] if "start_date" in event.columns else None}
    why = why_no_club_report(tables, player_id)
    if why is None:
        return None
    saved, played_on = meta["fetched_at"], _parse_date_any(meta["start_date"])
    if not (why.may_come and saved and played_on) or (date.today() - played_on).days > ASK_AGAIN_GAME_DAYS:
        raise _no_report_error(why)
    read = datetime.fromisoformat(saved)
    if (datetime.now() - read).total_seconds() < ASK_AGAIN_PAGE_AGE_S:
        raise _no_report_error(why)
    new_page = _ask_acbl_again(session_id) if may_ask else None
    if new_page is None:
        what = "page was" if meta.get("cache_file") else "lists were"
        raise _no_report_error(why, f" ACBL's {what} last read on {read:%B} {read.day}, {read.year}.")
    why = why_no_club_report(new_page[0], player_id)
    if why is not None:
        raise _no_report_error(why)
    return new_page


def _raise_if_both_directions(results: pl.DataFrame, session_id: str, player_id: str) -> None:
    """Say why a player who sat both ways in a tournament session has no report. results: all tables of the session."""
    pid = str(player_id).strip()
    boards = pl.concat([
        results.filter(pl.col(f"Player_ID_{seat}").cast(pl.String).str.strip_chars() == pid).select(
            pl.lit(side).alias("side"), pl.col(f"Player_Name_{seat}").alias("name"), pl.col(f"Pct_{side}").alias("share"))
        for side in ("NS", "EW") for seat in side
    ])
    if both_ways.leaves_out(boards["side"]):
        listing = _cached_tournament_listing(pid, session_id) or {}
        raise ClubApiError(
            both_ways.sentence(_given_name_first(boards["name"][0]), boards["share"].drop_nulls(), listing.get("score")),
            status_code=422,
            hint=f"{NO_REPORT_HINT}{both_ways.REASON}",
        )


def session_augmented_parquet(
    session_id: str,
    player_id: Optional[str] = None,
    refresh: bool = False,
    allow_build: bool = True,
) -> Tuple[bytes, Dict[str, Any]]:
    """Resolve a complete postmortem without involving Streamlit. A player without a report gets the reason instead."""
    payload, meta = _session_parquet(session_id, player_id, refresh, allow_build)
    if player_id and meta["kind"] == "tournament":
        columns = ["Pct_NS", "Pct_EW", *(f"Player_{what}_{seat}" for what in ("ID", "Name") for seat in "NESW")]
        _raise_if_both_directions(pl.read_parquet(io.BytesIO(payload), columns=columns), str(session_id), player_id)
    return payload, meta


def _session_parquet(
    session_id: str,
    player_id: Optional[str],
    refresh: bool,
    allow_build: bool,
) -> Tuple[bytes, Dict[str, Any]]:
    """The published session, the stored postmortem or a new one."""
    sid = str(session_id)
    historical = _historical_augmented_parquet(sid)
    if historical is not None:
        return historical

    pid = str(player_id or "").strip()
    if not pid:
        raise ClubApiError(
            f"Session {sid} is absent from historical augmented parquet",
            status_code=404,
            hint="Pass player_id so the API can build and cache a recent session.",
        )
    own_file = _postmortem_cache_file(sid, pid)

    def stored_file() -> pathlib.Path:
        """Ours first, then one built from a handed-over page that is still in use."""
        return own_file if own_file.is_file() else _usable_handoff_postmortem(sid, pid) or own_file

    cache_file = stored_file()
    if cache_file.is_file() and not refresh:
        cached = _validated_postmortem_cache(cache_file, pid, sid)
        if cached is not None:
            return cached, {
                "source": "API-generated postmortem parquet cache",
                "source_tier": "cache",
                "source_file": cache_file.name,
                "session_id": sid,
                "player_id": pid,
                "kind": _session_kind(sid),
                "fetched_at": _file_mtime_iso(cache_file),
            }
    new_page = None
    if _session_kind(sid) == "club" and not (refresh and allow_build):
        new_page = _raise_if_no_report(sid, pid, may_ask=allow_build)
    if not allow_build:
        raise ClubApiError(
            f"Session {sid} is absent from historical augmented parquet and API cache",
            status_code=404,
            hint=(
                "MCP postmortem requests do not scrape or build club sessions "
                f"live. POST {ACBL_ORIGIN}/club-results/details/{sid} HTML to "
                "/handoff, then retry."
            ),
        )

    with _POSTMORTEM_BUILD_LOCK:
        cache_file = stored_file()
        if cache_file.is_file() and not refresh:
            cached = _validated_postmortem_cache(cache_file, pid, sid)
            if cached is not None:
                return cached, {
                    "source": "API-generated postmortem parquet cache",
                    "source_tier": "cache",
                    "source_file": cache_file.name,
                    "session_id": sid,
                    "player_id": pid,
                    "kind": _session_kind(sid),
                    "fetched_at": _file_mtime_iso(cache_file),
                }
        try:
            if _session_kind(sid) == "club":
                frames, raw_meta = new_page or session_dataframes(sid, refresh=refresh)
                frame = build_club_postmortem(
                    frames,
                    pid,
                    single_dummy_sample_count=SINGLE_DUMMY_SAMPLE_COUNT,
                )
                live_source = raw_meta.get("source")
                cache_file = own_file if live_source != HANDOFF_SOURCE else _handoff_postmortem_file(sid, pid)
            else:
                listing = _cached_tournament_listing(pid, sid)
                if listing is not None:
                    event_type = str(
                        listing.get("event_type")
                        or listing.get("event_name")
                        or "team/knockout"
                    )
                    label = event_type.lower()
                    has_boards = listing.get("boards")
                    if has_boards is False or any(
                        token in label
                        for token in ("swiss", "knockout", " ko", "teams")
                    ):
                        raise ClubApiError(
                            (
                                f"Tournament session {sid} has no board results "
                                f"(event_type={event_type})"
                            ),
                            status_code=422,
                            hint=f"{NO_REPORT_HINT}no_board_results",
                        )
                data, live_source = tournament_session_data(
                    sid, refresh=refresh)
                frame = build_tournament_postmortem(
                    data,
                    pid,
                    single_dummy_sample_count=SINGLE_DUMMY_SAMPLE_COUNT,
                )
        except ClubApiError:
            raise
        except NoReport as why:
            raise _no_report_error(why) from why
        except Exception as exc:
            raise ClubApiError(
                f"Could not build postmortem for session {sid}: {exc}",
                status_code=422,
            ) from exc
        frame = postmortem_view(frame).with_columns(
            pl.lit(_POSTMORTEM_CACHE_VERSION).alias("_api_cache_version"))
        temp_file = cache_file.with_suffix(".tmp.parquet")
        frame.write_parquet(temp_file, compression="zstd")
        os.replace(temp_file, cache_file)
        return cache_file.read_bytes(), {
            "source": f"headless API build from {live_source}",
            "source_tier": "live",
            "source_file": cache_file.name,
            "session_id": sid,
            "player_id": pid,
            "kind": _session_kind(sid),
            "fetched_at": _now_iso(),
        }


_POSTMORTEM_SEATS = (
    ("North", "NS", "S", "EW"),
    ("South", "NS", "N", "EW"),
    ("East", "EW", "W", "NS"),
    ("West", "EW", "E", "NS"),
)
_POSTMORTEM_BOARD_COLUMNS = [
    "Board", "Contract", "Declarer_Direction", "Declarer_ID", "Declarer_Name",
    "Result", "Tricks", "Score_NS", "Score_EW", "Pct_NS", "Pct_EW",
    "MP_NS", "MP_EW", "MP_Top", "Par_NS",
    "Par_Contract_NS", "Par_Contract_EW", "Is_Sacrifice_Opportunity",
    "Lead", "DD_Lead_Cost", "Lead_Is_DD_Best",  # club only
    "Pair_Number_NS", "Pair_Number_EW", "PBN",
]
_POSTMORTEM_CONTEXT_COLUMNS = [
    "section_name", "Date", "Declarer_ID", "Declarer_Direction",
    "result", "tricks_taken",
    "Pair_Number_NS", "Pair_Number_EW", "Pct_NS", "Pct_EW",
    *(f"Player_ID_{seat}" for seat in "NESW"),
    *(f"Player_Name_{seat}" for seat in "NESW"),
]
_POSTMORTEM_DERIVED_DTYPES = {
    "Opponent_Pair_Direction": "String",
    "My_Section": "Boolean",
    "Our_Section": "Boolean",
    "My_Pair": "Boolean",
    "Our_Pair": "Boolean",
    "Boards_I_Played": "Boolean",
    "Boards_We_Played": "Boolean",
    "Our_Boards": "Boolean",
    "Boards_I_Declared": "Boolean",
    "Boards_Partner_Declared": "Boolean",
    "Boards_Opponent_Declared": "Boolean",
    "Boards_We_Declared": "Boolean",
}


def _historical_postmortem_lazy(
    session_id: str,
) -> Optional[Tuple[pl.LazyFrame, Dict[str, Any]]]:
    """Return a predicate-pushed historical session scan without collecting it."""
    sid = str(session_id)
    kind = _session_kind(sid)
    path = (
        AUGMENTED_PARQUET_FILE
        if kind == "club"
        else TOURNAMENT_AUGMENTED_PARQUET_FILE
    )
    if not path.is_file():
        return None
    with _AUGMENTED_SESSION_LOCK:
        if (f"{path}:{sid}", path.stat().st_mtime) in _AUGMENTED_SESSION_MISSES:
            return None
    lazy = pl.scan_parquet(path)
    id_column = "event_id" if kind == "club" else "session_id"
    schema = lazy.collect_schema()
    if id_column not in schema.names():
        raise ClubApiError(
            f"{path.name} does not contain {id_column}", status_code=500)
    id_value: Any = int(sid) if schema[id_column].is_integer() else sid
    return lazy.filter(pl.col(id_column) == id_value), {
        "source": f"historical {kind} augmented parquet",
        "source_tier": "historical",
        "source_file": path.name,
        "session_id": sid,
        "kind": kind,
        "fetched_at": _file_mtime_iso(path),
    }


def _given_name_first(value: Any) -> Any:
    if not isinstance(value, str) or "," not in value:
        return value
    last, first = value.split(",", 1)
    return f"{first.strip()} {last.strip()}".strip()


_RAW_ACBL_RESULT_COLUMNS = {"result": "Result", "tricks_taken": "Tricks"}


def _normalize_postmortem_frame(frame: pl.DataFrame) -> pl.DataFrame:
    """Normalize API presentation fields without changing the monolith.

    ACBL's raw 'result' and 'tricks_taken' strings are merged into Result and
    Tricks, then dropped: DuckDB is case-insensitive and would bind Result to
    the raw 'result' string.
    """
    name_columns = [
        name for name in [
            *(f"Player_Name_{seat}" for seat in "NESW"),
            "Declarer_Name",
        ]
        if name in frame.columns
    ]
    expressions: List[pl.Expr] = [
        pl.col(name)
        .map_elements(_given_name_first, return_dtype=pl.String)
        .alias(name)
        for name in name_columns
    ]
    if "tricks_taken" in frame.columns and "Tricks" in frame.columns:
        raw_tricks = pl.col("tricks_taken").cast(pl.Int16, strict=False)
        expressions.append(
            pl.when(raw_tricks.is_not_null())
            .then(raw_tricks)
            .otherwise(pl.col("Tricks"))
            .alias("Tricks")
        )
    if "result" in frame.columns and "Result" in frame.columns:
        raw_result = pl.col("result").cast(pl.Int16, strict=False)
        expressions.append(
            pl.when(raw_result.is_not_null())
            .then(raw_result)
            .otherwise(pl.col("Result"))
            .alias("Result")
        )
    if expressions:
        frame = frame.with_columns(expressions)
    return frame.drop(
        raw for raw, typed in _RAW_ACBL_RESULT_COLUMNS.items()
        if raw in frame.columns and typed in frame.columns
    )


def _scale_percentage_columns(frame: pl.DataFrame) -> pl.DataFrame:
    expressions = []
    for name in frame.columns:
        lowered = name.lower()
        if not (
            lowered.startswith("pct_")
            or lowered.endswith("_pct")
            or "percentage" in lowered
        ):
            continue
        column = frame.get_column(name)
        if not column.dtype.is_numeric():
            continue
        maximum = column.max()
        if maximum is not None and float(maximum) <= 1.0:
            expressions.append((pl.col(name) * 100).alias(name))
    return frame.with_columns(expressions) if expressions else frame


def _personalize_postmortem(
    frame: pl.DataFrame, player_id: str
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    pid = str(player_id).strip()
    for player_direction, pair_direction, partner_direction, opponent_pair_direction in _POSTMORTEM_SEATS:
        seat = player_direction[0]
        player_col = f"Player_ID_{seat}"
        if player_col not in frame.columns:
            continue
        rows = frame.filter(
            pl.col(player_col).cast(pl.String).str.strip_chars() == pid)
        if rows.is_empty():
            continue
        section_name = rows["section_name"][0]
        pair_number = rows[f"Pair_Number_{pair_direction}"][0]
        partner_id = rows[f"Player_ID_{partner_direction}"][0]
        frame = frame.with_columns(
            pl.lit(opponent_pair_direction).alias(
                "Opponent_Pair_Direction"),
            (pl.col("section_name") == section_name).alias("My_Section"),
        ).with_columns(
            pl.col("My_Section").alias("Our_Section"),
            (
                pl.col("My_Section")
                & (pl.col(f"Pair_Number_{pair_direction}") == pair_number)
            ).alias("My_Pair"),
        ).with_columns(
            pl.col("My_Pair").alias("Our_Pair"),
            pl.col("My_Pair").alias("Boards_I_Played"),
            pl.col("My_Pair").alias("Boards_We_Played"),
            pl.col("My_Pair").alias("Our_Boards"),
            # By the seat: a player without an ACBL number has no Declarer_ID when he declares.
            (
                pl.col("My_Pair")
                & (pl.col("Declarer_Direction") == seat)
            ).alias("Boards_I_Declared"),
            (
                pl.col("My_Pair")
                & (pl.col("Declarer_Direction") == partner_direction)
            ).alias("Boards_Partner_Declared"),
            (
                pl.col("My_Pair")
                & pl.col("Declarer_Direction").is_in(
                    list(opponent_pair_direction))
            ).alias("Boards_Opponent_Declared"),
        ).with_columns(
            (
                pl.col("Boards_I_Declared")
                | pl.col("Boards_Partner_Declared")
            ).alias("Boards_We_Declared"),
        )
        return frame, {
            "player_id": pid,
            "player_name": rows[f"Player_Name_{seat}"][0],
            "player_direction": player_direction,
            "partner_id": partner_id,
            "partner_name": rows[f"Player_Name_{partner_direction}"][0],
            "partner_direction": partner_direction,
            "pair_direction": pair_direction,
            "opponent_pair_direction": opponent_pair_direction,
            "section_name": section_name,
            "pair_number": pair_number,
            "game_date": (
                str(frame["Date"].first())
                if "Date" in frame.columns else None
            ),
        }
    raise ClubApiError(
        f"Player {pid} was not found in session", status_code=404)


def postmortem_dataframe(
    session_id: str,
    player_id: str,
    refresh: bool = False,
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    payload, source_meta = session_augmented_parquet(
        session_id,
        player_id=player_id,
        refresh=refresh,
        allow_build=(
            _session_kind(session_id) == "tournament"
            or _fresh_session_handoff_path(str(session_id)) is not None
        ),
    )
    frame = _normalize_postmortem_frame(
        pl.read_parquet(io.BytesIO(payload)))
    frame, player_meta = _personalize_postmortem(frame, player_id)
    meta = _with_tournament_listing_meta(
        {**source_meta, **player_meta}, player_id, session_id)
    return frame, meta


def postmortem_boards(
    session_id: str,
    player_id: str,
    only_my_boards: bool = True,
    columns: Optional[str] = None,
    limit: Optional[int] = None,
    refresh: bool = False,
) -> Dict[str, Any]:
    wanted = (
        [name.strip() for name in columns.split(",") if name.strip()]
        if columns else _POSTMORTEM_BOARD_COLUMNS
    )
    historical = _historical_postmortem_lazy(session_id)
    if historical is not None:
        lazy, source_meta = historical
        names = lazy.collect_schema().names()
        selected_for_scan = list(dict.fromkeys(
            name for name in [*wanted, *_POSTMORTEM_CONTEXT_COLUMNS]
            if name in names
        ))
        frame = _collect_retry(lazy.select(selected_for_scan))
        if frame is None:
            raise ClubApiError(
                f"Could not read historical postmortem {session_id}",
                status_code=503,
            )
        if frame.is_empty():
            frame, meta = postmortem_dataframe(
                session_id, player_id, refresh=refresh)
        else:
            frame = _normalize_postmortem_frame(frame)
            if source_meta.get("kind") == "tournament":
                _record_tournament_parquet_query(session_id, True)
                _raise_if_both_directions(frame, session_id, player_id)
            else:
                _record_club_parquet_query(session_id, True)
            frame, player_meta = _personalize_postmortem(frame, player_id)
            meta = _with_tournament_listing_meta(
                {**source_meta, **player_meta}, player_id, session_id)
    else:
        frame, meta = postmortem_dataframe(
            session_id, player_id, refresh=refresh)
    if only_my_boards:
        frame = frame.filter(pl.col("Boards_I_Played"))
    if not frame.is_empty():
        percent_columns = [
            name for name in ("Pct_NS", "Pct_EW")
            if name in frame.columns
            and frame.get_column(name).max() is not None
            and float(frame.get_column(name).max()) <= 1.0
        ]
        if percent_columns:
            frame = frame.with_columns(
                (pl.col(name) * 100).alias(name)
                for name in percent_columns
            )
    meta = {**meta, "percentage_scale": "0-100"}
    missing = [name for name in wanted if name not in frame.columns]
    selected = [name for name in wanted if name in frame.columns]
    if not selected:
        raise ClubApiError(
            f"None of the requested columns exist: {', '.join(missing)}",
            status_code=400,
        )
    if "Board" in frame.columns:
        frame = frame.sort("Board")
    result = dataframe_to_table(
        frame.select(selected), limit=limit, meta=meta)
    result["missing_columns"] = missing
    return result


def _postmortem_sql_macros(sql: str, meta: Dict[str, Any]) -> str:
    for macro, key in (
        ("{Player_Direction}", "player_direction"),
        ("{Partner_Direction}", "partner_direction"),
        ("{Pair_Direction}", "pair_direction"),
        ("{Opponent_Pair_Direction}", "opponent_pair_direction"),
    ):
        if meta.get(key) is not None:
            sql = sql.replace(macro, str(meta[key]))
    return sql


def postmortem_sql(
    session_id: str,
    player_id: str,
    sql: str,
    limit: Optional[int] = None,
    refresh: bool = False,
) -> Dict[str, Any]:
    if not sql or not sql.strip():
        raise ClubApiError("sql is required", status_code=400)
    frame, meta = postmortem_dataframe(
        session_id, player_id, refresh=refresh)
    query = _postmortem_sql_macros(sql.strip().rstrip(";"), meta)
    if "from self" not in query.lower():
        query = f"FROM self {query}"
    try:
        # One SELECT on this table only, with the statistics apps' limits on time, memory and rows.
        result = run_duckdb_sql(query, lambda con: con.register("self", frame), limit=clamp_limit(limit))
    except Exception as exc:
        raise ClubApiError(
            f"Postmortem SQL failed: {exc}", status_code=400) from exc
    result = _scale_percentage_columns(result)
    table = dataframe_to_table(result, limit=limit, meta=meta)
    table["meta"]["percentage_scale"] = "0-100"
    table["sql"] = query
    return table


def postmortem_schema(
    session_id: str,
    player_id: str,
    pattern: Optional[str] = None,
    limit: Optional[int] = None,
    refresh: bool = False,
) -> Dict[str, Any]:
    historical = _historical_postmortem_lazy(session_id)
    if historical is not None:
        lazy, source_meta = historical
        schema = lazy.collect_schema()
        context_columns = [
            name for name in _POSTMORTEM_CONTEXT_COLUMNS
            if name in schema.names()
        ]
        context = _collect_retry(lazy.select(context_columns))
        if context is None:
            raise ClubApiError(
                f"Could not read historical postmortem {session_id}",
                status_code=503,
            )
        if context.is_empty():
            frame, meta = postmortem_dataframe(
                session_id, player_id, refresh=refresh)
            dtypes = dict(zip(
                frame.columns, (str(dtype) for dtype in frame.dtypes)))
        else:
            context = _normalize_postmortem_frame(context)
            if source_meta.get("kind") == "tournament":
                _record_tournament_parquet_query(session_id, True)
                _raise_if_both_directions(context, session_id, player_id)
            else:
                _record_club_parquet_query(session_id, True)
            _context, player_meta = _personalize_postmortem(
                context, player_id)
            meta = _with_tournament_listing_meta(
                {**source_meta, **player_meta}, player_id, session_id)
            dtypes = {
                name: str(dtype)
                for name, dtype in zip(schema.names(), schema.dtypes())
                if not (
                    name in _RAW_ACBL_RESULT_COLUMNS
                    and _RAW_ACBL_RESULT_COLUMNS[name] in schema.names()
                )
            }
            dtypes.update(_POSTMORTEM_DERIVED_DTYPES)
    else:
        frame, meta = postmortem_dataframe(
            session_id, player_id, refresh=refresh)
        dtypes = dict(zip(
            frame.columns, (str(dtype) for dtype in frame.dtypes)))
    names = sorted(dtypes)
    if pattern:
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            raise ClubApiError(
                f"Invalid schema pattern: {exc}", status_code=400) from exc
        names = [name for name in names if regex.search(name)]
    cap = clamp_limit(limit, default=200)
    matched = len(names)
    names = names[:cap]
    return {
        "total_columns": len(dtypes),
        "matched_columns": matched,
        "truncated": matched > cap,
        "columns": {name: dtypes[name] for name in names},
        "meta": _jsonable(meta),
    }


def _standings_df(dfs: Dict[str, Any]) -> pl.DataFrame:
    pairs = _as_pl(dfs["pair_summaries"])
    players = _as_pl(dfs["players"])
    if "id" in pairs.columns and "pair_summary_id" not in pairs.columns:
        pairs = pairs.rename({"id": "pair_summary_id"})
    player_cols = [c for c in ("id_number", "name", "mp_total", "city", "state") if c in players.columns]
    aggs = []
    if "id_number" in player_cols:
        aggs.extend(
            [
                pl.first("id_number").alias("player_number_1"),
                pl.last("id_number").alias("player_number_2"),
            ]
        )
    if "name" in player_cols:
        aggs.extend(
            [
                pl.first("name").alias("player_name_1"),
                pl.last("name").alias("player_name_2"),
            ]
        )
    for col in ("mp_total", "city", "state"):
        if col in player_cols:
            aggs.extend(
                [
                    pl.first(col).alias(f"{col}_1"),
                    pl.last(col).alias(f"{col}_2"),
                ]
            )
    grouped = players.group_by("pair_summary_id").agg(aggs) if aggs else players
    return pairs.join(grouped, on="pair_summary_id", how="left")


_NESTED_SESSION_TABLES = {
    "hand_records": ["sessions", "hand_records"],
    "strat_place": ["sessions", "sections", "pair_summaries", "strat_place"],
    "sections": ["sessions", "sections"],
    "boards": ["sessions", "sections", "boards"],
    "pair_summaries": ["sessions", "sections", "pair_summaries"],
    "players": ["sessions", "sections", "pair_summaries", "players"],
    "board_results": ["sessions", "sections", "boards", "board_results"],
}

_PARQUET_SESSION_TABLES = (
    "events",
    "club",
    "sessions",
    "sections",
    "boards",
    "board_results",
    "pair_summaries",
    "players",
    "hand_records",
)

# Stage-1b stores every value as Utf8. Restore only the scalar types used by
# create_club_dfs/merge_clean_augment_club_dfs so joins behave like raw JSON.
_PARQUET_INT_COLUMNS = {
    "events": {"id", "club_id_number"},
    "club": {"id"},
    "sessions": {"id", "event_id", "number"},
    "sections": {"id", "session_id"},
    "boards": {"id", "section_id", "board_number"},
    "board_results": {
        "id", "board_id", "round_number", "table_number", "ns_pair", "ew_pair"
    },
    "pair_summaries": {"id", "section_id", "pair_number"},
    "players": {"id", "pair_summary_id"},
    "hand_records": {"id", "board", "hand_record_set_id"},
}
_PARQUET_FLOAT_COLUMNS = {
    "events": {"tb_count"},
    "board_results": {"ew_match_points", "ns_match_points"},
    "pair_summaries": {
        "score", "percentage", "adjustment", "handicap", "raw_score"
    },
    "players": {"mp_total"},
}


def _parquet_session_cache_key(session_id: str) -> Optional[Tuple[str, float]]:
    files = [_parquet_file(name) for name in _PARQUET_SESSION_TABLES]
    if any(path is None for path in files):
        return None
    return (
        f"parquet:{session_id}",
        max(path.stat().st_mtime for path in files if path is not None),
    )


def _restore_parquet_types(table: str, frame: pl.DataFrame) -> pl.DataFrame:
    expressions = []
    for col in _PARQUET_INT_COLUMNS.get(table, set()):
        if col in frame.columns:
            value = pl.col(col)
            if col in ("pair_number", "ns_pair", "ew_pair"):    # some clubs write "10-EW": only the number counts
                value = value.cast(pl.Utf8).str.extract(r"^(\d+)", 1)
            expressions.append(value.cast(pl.Int64, strict=False))
    for col in _PARQUET_FLOAT_COLUMNS.get(table, set()):
        if col in frame.columns:
            expressions.append(pl.col(col).cast(pl.Float64, strict=False))
    return frame.with_columns(expressions) if expressions else frame


def _collect_parquet_rows(
    table: str, column: str, values: Iterable[Any], columns: Iterable[str] = ()
) -> Optional[pl.DataFrame]:
    """The rows with one of these values in column. columns: read only these, which takes half the time."""
    lazy = _parquet_scan(table)
    wanted = [str(value) for value in values if value not in (None, "")]
    if lazy is None or not wanted or column not in (names := lazy.collect_schema().names()):
        return None
    rows = lazy.filter(pl.col(column).cast(pl.Utf8).is_in(wanted))
    frame = _collect_retry(rows.select([name for name in columns if name in names]) if columns else rows)
    return _restore_parquet_types(table, frame) if frame is not None else None


def _club_game_lists(session_id: str) -> Dict[str, pl.DataFrame]:
    """A club game's event, sections, pairs and players from ACBL's lists, as far as _raise_if_no_report asks for them.

    The live server has these lists for every past game, the board results only in the published file.
    """
    tables: Dict[str, pl.DataFrame] = {}
    ids: List[Any] = [session_id]
    for name, table, column, *others in (
        ("event", "events", "id", "type", "winner_type", "start_date"),
        ("sessions", "sessions", "event_id", "id", "hand_record_id"),
        ("sections", "sections", "session_id", "id", "name"),
        ("pair_summaries", "pair_summaries", "section_id", "id", "pair_number", "direction", "percentage"),
        ("players", "players", "pair_summary_id", "id", "id_number"),
    ):
        rows = _collect_parquet_rows(table, column, ids, (column, *others))
        if rows is None or rows.is_empty():
            break
        tables[name] = rows
        ids = rows["id"].to_list()
    return tables


def session_frames_from_parquet(
    session_id: str,
) -> Optional[Dict[str, pl.DataFrame]]:
    """Build create_club_dfs-compatible frames from normalized stage-1b data.

    ``session_id`` is the details-page/event id. Predicate pushdown keeps the
    multi-GB board and hand tables out of memory except for this one event.
    """
    if any(_parquet_file(name) is None for name in _PARQUET_SESSION_TABLES):
        return None
    sid = str(session_id)
    event = _collect_parquet_rows("events", "id", [sid])
    sessions = _collect_parquet_rows("sessions", "event_id", [sid])
    if event is None or event.is_empty() or sessions is None or sessions.is_empty():
        return None

    session_ids = sessions.get_column("id").drop_nulls().to_list()
    sections = _collect_parquet_rows("sections", "session_id", session_ids)
    if sections is None or sections.is_empty():
        return None
    section_ids = sections.get_column("id").drop_nulls().to_list()

    boards = _collect_parquet_rows("boards", "section_id", section_ids)
    pairs = _collect_parquet_rows("pair_summaries", "section_id", section_ids)
    if boards is None or boards.is_empty() or pairs is None or pairs.is_empty():
        return None
    board_ids = boards.get_column("id").drop_nulls().to_list()
    pair_ids = pairs.get_column("id").drop_nulls().to_list()
    board_results = _collect_parquet_rows("board_results", "board_id", board_ids)
    players = _collect_parquet_rows("players", "pair_summary_id", pair_ids)

    hand_set_ids = [
        value
        for value in sessions.get_column("hand_record_id").drop_nulls().to_list()
        if str(value).isdigit()
    ]
    hand_records = _collect_parquet_rows(
        "hand_records", "hand_record_set_id", hand_set_ids
    )
    club_ids = event.get_column("club_id_number").drop_nulls().to_list()
    club = _collect_parquet_rows("club", "id", club_ids)
    if any(
        frame is None or frame.is_empty()
        for frame in (board_results, players, hand_records, club)
    ):
        return None

    # create_club_dfs flattens hand_records.points into these four columns.
    # They are unused by the merge, but its compatibility drop expects them.
    if "points" in hand_records.columns:
        hand_records = hand_records.drop("points")
    hand_records = hand_records.with_columns(
        pl.lit(None, dtype=pl.Utf8).alias(f"points.{direction}")
        for direction in ("N", "E", "S", "W")
    )

    return {
        "event": event,
        "club": club,
        "sessions": sessions.sort("id"),
        "sections": sections.sort("id"),
        "boards": boards.sort(["section_id", "board_number"]),
        "board_results": board_results.sort(["board_id", "id"]),
        "pair_summaries": pairs.sort(["section_id", "id"]),
        "players": players.sort(["pair_summary_id", "id"]),
        "hand_records": hand_records.sort(["hand_record_set_id", "board"]),
        "strat_place": pl.DataFrame(),
    }


def _drop_nested_columns(frame: pd.DataFrame) -> pd.DataFrame:
    keep = []
    for col in frame.columns:
        sample = frame[col].iloc[0] if len(frame) else None
        if isinstance(sample, (dict, list)):
            continue
        keep.append(col)
    return frame[keep] if keep else frame.iloc[:, 0:0]


def _normalize_path(data: Dict[str, Any], path: List[str]) -> pl.DataFrame:
    try:
        frame = pd.json_normalize(data, path)
    except Exception:
        return pl.DataFrame()
    if frame.empty:
        return pl.from_pandas(frame)
    frame = _drop_nested_columns(frame)
    try:
        return pl.from_pandas(frame)
    except Exception:
        return pl.from_pandas(frame.astype("string"))


def session_frames_from_json(data: Dict[str, Any]) -> Dict[str, pl.DataFrame]:
    """Build the same tables as create_club_dfs, without its nested-scalar crash."""
    try:
        raw = create_club_dfs(data)
        return {name: _as_pl(frame) for name, frame in raw.items()}
    except Exception:
        pass

    dfs: Dict[str, pl.DataFrame] = {}
    scalars = {k: v for k, v in data.items() if not isinstance(v, (dict, list))}
    dfs["event"] = pl.from_pandas(pd.DataFrame([scalars]).astype("string"))
    club = data.get("club")
    if isinstance(club, dict):
        club_df = pd.json_normalize(club)
        dfs["club"] = pl.from_pandas(_drop_nested_columns(club_df).astype("string"))
    sessions = data.get("sessions")
    if isinstance(sessions, list) and sessions:
        sess_df = pd.json_normalize(sessions, max_level=0)
        dfs["sessions"] = pl.from_pandas(_drop_nested_columns(sess_df).astype("string"))
    for name, path in _NESTED_SESSION_TABLES.items():
        dfs[name] = _normalize_path(data, path)
    if "board_results" not in dfs or dfs["board_results"].is_empty():
        why = why_no_report_for_type(data.get("type"))
        if why is not None:
            raise _no_report_error(why)
        raise ClubApiError(
            "Could not build tables for this session",
            status_code=422,
            hint="Session must be a pair game with embedded details JSON (Mitchell-style club games).",
        )
    return dfs


def _historical_pair_summaries(frame: pl.DataFrame) -> pl.DataFrame:
    """One row per pair with its session percentage, from a session's board rows.

    In a one-winner (Howell) section a pair sits in both directions, so its boards are taken
    together and pair_direction is null, as in ACBL's own JSON. Such a section is one where a
    pair_summary id appears in both directions.
    """
    ids = {"NS": "ns_pair_summary_id", "EW": "ew_pair_summary_id"}
    one_winner: List[Any] = []
    if {"section_name", *ids.values()}.issubset(frame.columns):
        ns, ew = (frame.select("section_name", pl.col(name).alias("id")).drop_nulls() for name in ids.values())
        one_winner = ns.join(ew, on=["section_name", "id"], how="semi")["section_name"].unique().to_list()
    pieces: List[pl.DataFrame] = []
    for direction in ("NS", "EW"):
        required = [
            "section_name", f"Pair_Number_{direction}",
            *(f"Player_ID_{seat}" for seat in direction),
            *(f"Player_Name_{seat}" for seat in direction),
        ]
        if not all(name in frame.columns for name in required):
            continue
        percentage = f"Pct_{direction}"
        pieces.append(frame.select(
            "section_name",
            pl.col(f"Pair_Number_{direction}").alias("pair_number"),
            *(pl.col(f"Player_ID_{seat}").alias(f"player_id_{n}") for n, seat in enumerate(direction, 1)),
            *(pl.col(f"Player_Name_{seat}").alias(f"player_name_{n}") for n, seat in enumerate(direction, 1)),
            pl.when(pl.col("section_name").is_in(one_winner)).then(None).otherwise(pl.lit(direction))
            .alias("pair_direction"),
            (pl.col(percentage) if percentage in frame.columns else pl.lit(None, dtype=pl.Float64)).alias("percentage"),
        ))
    if not pieces:
        return pl.DataFrame()
    keys = ["section_name", "pair_number", "player_id_1", "player_id_2", "player_name_1", "player_name_2", "pair_direction"]
    return (
        pl.concat(pieces, how="diagonal_relaxed")
        .group_by(keys, maintain_order=True)
        .agg(pl.col("percentage").mean() * 100)
        .select(*keys[:-1], "percentage", "pair_direction")
    )


def _official_pair_summaries(frame: pl.DataFrame, section_ids: Iterable[Any]) -> Optional[pl.DataFrame]:
    """One row per pair with ACBL's own percentage, best first within section and direction.

    The historical file has no boards without a contract or a deal. So the mean of a pair's boards there is not its
    result, and a pair can be missing there. boards_in_board_results counts the boards that are there.
    None when ACBL's list of pairs is not here, is older than the file, or has no percentages: 0.00 for every pair,
    as in a game that is scored in cross-IMPs.
    """
    pairs = _collect_parquet_rows(
        "pair_summaries", "section_id", section_ids,
        ("id", "section_id", "pair_number", "direction", "percentage", "boards_played", "adjustment"))
    if pairs is None or not {"ns_pair_summary_id", "ew_pair_summary_id", "section_name"}.issubset(frame.columns):
        return None
    if not (pairs["percentage"] > 0).any():
        return None
    seated = pl.concat([
        frame.select(
            pl.col(f"{direction.lower()}_pair_summary_id").cast(pl.Int64, strict=False).alias("id"),
            "section_name",
            *(pl.col(f"Player_ID_{seat}").alias(f"player_id_{n}") for n, seat in enumerate(direction, 1)),
            *(pl.col(f"Player_Name_{seat}").alias(f"player_name_{n}") for n, seat in enumerate(direction, 1)),
        )
        for direction in ("NS", "EW")
    ]).group_by("id").agg(pl.all().first(), pl.len().alias("boards_in_board_results"))
    if seated.join(pairs, on="id", how="anti").height:
        return None
    section_names = pairs.join(seated, on="id").select("section_id", "section_name").unique()
    seated = seated.drop("section_name")
    missing = pairs.join(seated, on="id", how="anti")["id"].to_list()
    players = _collect_parquet_rows("players", "pair_summary_id", missing, ("id", "pair_summary_id", "id_number", "name"))
    if players is not None:
        first, last = pl.all().first().name.suffix("_1"), pl.all().last().name.suffix("_2")
        seated = pl.concat([seated, players.sort("id").select(
            pl.col("pair_summary_id").alias("id"), pl.col("id_number").alias("player_id"),
            pl.col("name").map_elements(_given_name_first, return_dtype=pl.String).alias("player_name"),
        ).group_by("id", maintain_order=True).agg(first, last)], how="diagonal_relaxed")
    return (
        pairs.join(section_names, on="section_id")
        .join(seated, on="id", how="left")
        .filter(pl.any_horizontal(pl.col("boards_played", "boards_in_board_results").is_not_null()))    # the others did not play
        .sort("section_name", pl.col("direction") == "EW", "percentage", descending=[False, False, True], nulls_last=True)
        .select(
            "section_name", "pair_number", "player_id_1", "player_id_2", "player_name_1", "player_name_2", "percentage",
            pl.col("direction").alias("pair_direction"), pl.col("boards_played").cast(pl.Int64, strict=False),
            pl.col("boards_in_board_results").fill_null(0), "adjustment",
        )
    )


_PROJECTION_SOURCE = "historical augmented parquet projection"


def session_frames_from_augmented_parquet(
    session_id: str,
) -> Optional[Tuple[Dict[str, pl.DataFrame], Dict[str, Any]]]:
    """Project useful historical session tables from the augmented monolith."""
    historical = _historical_postmortem_lazy(session_id)
    if historical is None:
        return None
    lazy, source_meta = historical
    if source_meta.get("kind") != "club":
        return None
    available = lazy.collect_schema().names()
    wanted = [
        "event_id", "session_id", "Date", "club_id", "club_name",
        "event_name", "section_name", "Board", "Contract", "Result", "result",
        "Tricks", "tricks_taken", "Declarer_Direction", "Declarer_ID",
        "Declarer_Name", "Score_NS", "Score_EW", "Pct_NS", "Pct_EW",
        "MP_NS", "MP_EW", "MP_Top", "Pair_Number_NS", "Pair_Number_EW",
        "ns_pair_summary_id", "ew_pair_summary_id",
        "PBN", "Vul", "Vul_NS", "Vul_EW", "DD_Tricks",
        *(f"Player_ID_{seat}" for seat in "NESW"),
        *(f"Player_Name_{seat}" for seat in "NESW"),
    ]
    selected = [name for name in wanted if name in available]
    frame = _collect_retry(lazy.select(*selected, *(["section_id"] if "section_id" in available else [])))
    if frame is None:
        raise ClubApiError(
            f"Could not read historical session {session_id}",
            status_code=503,
        )
    if frame.is_empty():
        _record_club_parquet_query(session_id, False)
        return None
    _record_club_parquet_query(session_id, True)
    section_ids = frame["section_id"].unique().to_list() if "section_id" in frame.columns else []
    frame = _normalize_postmortem_frame(frame.drop("section_id", strict=False))

    event_columns = [
        name for name in (
            "event_id", "session_id", "Date", "club_id", "club_name",
            "event_name",
        )
        if name in frame.columns
    ]
    event = frame.select(event_columns).unique(maintain_order=True).head(1)
    sections = frame.select([
        name for name in ("event_id", "session_id", "section_name")
        if name in frame.columns
    ]).unique(maintain_order=True)
    boards = frame.select([
        name for name in ("event_id", "session_id", "section_name", "Board")
        if name in frame.columns
    ]).unique(maintain_order=True).sort(
        [name for name in ("section_name", "Board") if name in frame.columns]
    )

    pair_summaries = _official_pair_summaries(frame, section_ids)
    official = pair_summaries is not None
    if not official:
        pair_summaries = _historical_pair_summaries(frame)
    hand_records = (
        frame.select(["Board", "PBN"]).unique(maintain_order=True)
        if {"Board", "PBN"}.issubset(frame.columns)
        else pl.DataFrame()
    )
    dfs = {
        "event": event,
        "sections": sections,
        "boards": boards,
        "board_results": frame,
        "pair_summaries": pair_summaries,
        "standings": pair_summaries,
        "hand_records": hand_records,
        "postmortem": frame,
    }
    return dfs, {
        **source_meta,
        "source": _PROJECTION_SOURCE,
        "cached": True,
        "table_semantics": (
            "Projected analytical tables; not the original raw JSON schema."
        ),
        "percentage_scale": "0-100 for projected pair summaries/standings",
        "standings_source": (
            "ACBL's official percentages. Boards without a contract or a deal are not in board_results: "
            "compare a pair's boards_in_board_results with its boards_played."
            if official else
            "Mean of a pair's boards in board_results; ACBL's official percentage can differ."
        ),
    }


def session_dataframes(
    session_id: str,
    refresh: bool = False,
    allow_live: bool = True,
) -> Tuple[Dict[str, pl.DataFrame], Dict[str, Any]]:
    if not refresh:
        parquet_key = _parquet_session_cache_key(str(session_id))
        with _SESSION_DF_LOCK:
            parquet_dfs = (
                _SESSION_DF_CACHE.get(parquet_key)
                if parquet_key is not None
                else None
            )
        if parquet_dfs is None:
            parquet_dfs = session_frames_from_parquet(session_id)
            if parquet_dfs is not None:
                try:
                    parquet_dfs["standings"] = _standings_df(parquet_dfs)
                except Exception:
                    pass
                if parquet_key is not None:
                    with _SESSION_DF_LOCK:
                        if len(_SESSION_DF_CACHE) >= _SESSION_DF_MAX:
                            _SESSION_DF_CACHE.pop(next(iter(_SESSION_DF_CACHE)))
                        _SESSION_DF_CACHE[parquet_key] = parquet_dfs
        if parquet_dfs is not None:
            event = parquet_dfs["event"].row(0, named=True)
            return parquet_dfs, {
                "source_url": f"{ACBL_ORIGIN}/club-results/details/{session_id}",
                "source": "historical parquet",
                "cached": True,
                "fetched_at": _parquet_updated_iso(),
                "session_id": str(session_id),
                "club_id": str(event.get("club_id_number") or ""),
                "club_name": event.get("club_name"),
                "event_name": event.get("name"),
                "start_date": event.get("start_date"),
                "cache_file": None,
            }
        augmented = session_frames_from_augmented_parquet(session_id)
        if augmented is not None:
            return augmented

    return _page_dataframes(session_id, *_fetch_session_json(
        session_id, refresh=refresh, allow_live=allow_live), refresh)


def _page_dataframes(
    session_id: str, data: Dict[str, Any], cached: bool, path: pathlib.Path, refresh: bool = False
) -> Tuple[Dict[str, pl.DataFrame], Dict[str, Any]]:
    """The tables of a game's page, which is saved at path."""
    mtime = path.stat().st_mtime if path.exists() else 0.0
    key = (str(path), mtime)
    with _SESSION_DF_LOCK:
        if key in _SESSION_DF_CACHE and not refresh:
            dfs = _SESSION_DF_CACHE[key]
        else:
            try:
                dfs = session_frames_from_json(data)
            except ClubApiError:
                raise
            except Exception as exc:
                raise ClubApiError(
                    f"Could not build tables for session {session_id}: {exc}",
                    status_code=422,
                    hint="Session must be a pair game with embedded details JSON (Mitchell-style club games).",
                ) from exc
            try:
                dfs["standings"] = _standings_df(dfs)
            except Exception:
                pass
            if len(_SESSION_DF_CACHE) >= _SESSION_DF_MAX:
                _SESSION_DF_CACHE.pop(next(iter(_SESSION_DF_CACHE)))
            _SESSION_DF_CACHE[key] = dfs
    if path == _session_handoff_copy(session_id):
        session_source = HANDOFF_SOURCE
    elif not cached:
        session_source = "live"
    elif ARCHIVE_CACHE_DIR.is_dir() and str(path).startswith(str(ARCHIVE_CACHE_DIR)):
        session_source = "archive"
    else:
        session_source = "cache"
    meta = {
        "source_url": f"{ACBL_ORIGIN}/club-results/details/{session_id}",
        "source": session_source,
        "cached": cached,
        "fetched_at": _file_mtime_iso(path) if cached else _now_iso(),
        "session_id": str(session_id),
        "club_id": str(data.get("club_id_number") or ""),
        "club_name": data.get("club_name"),
        "event_name": data.get("name"),
        "start_date": data.get("start_date"),
        "cache_file": str(path),
    }
    return dfs, meta


def _answer_tables(
    session_id: str, refresh: bool = False, allow_live: bool = True
) -> Tuple[Dict[str, pl.DataFrame], Dict[str, Any]]:
    """session_dataframes() with the listed columns only, unless the request asks for full tables.

    The projection of the historical file is made from a fixed list already.
    """
    dfs, meta = session_dataframes(session_id, refresh=refresh, allow_live=allow_live)
    if FULL_TABLES.get():
        return dfs, meta
    meta = {key: value for key, value in meta.items() if key != "cache_file"}
    if meta.get("source") != _PROJECTION_SOURCE:
        dfs = session_view(dfs)
    return dfs, meta


def session_frames_payload(session_id: str, refresh: bool = False) -> Dict[str, Any]:
    """JSON transport for create_club_dfs-compatible session frames."""
    dfs, meta = _answer_tables(session_id, refresh=refresh)
    return {
        "tables": {
            name: [
                {key: _jsonable(value) for key, value in row.items()}
                for row in frame.to_dicts()
            ]
            for name, frame in dfs.items()
        },
        "meta": _jsonable(meta),
    }


def session_tables(
    session_id: str,
    refresh: bool = False,
    allow_live: bool = True,
) -> Dict[str, Any]:
    dfs, meta = _answer_tables(
        session_id, refresh=refresh, allow_live=allow_live)
    rows = [
        {
            "table": name,
            "row_count": frame.height,
            "columns": ", ".join(frame.columns),
            "column_count": len(frame.columns),
        }
        for name, frame in dfs.items()
    ]
    return rows_to_table(rows, limit=MAX_ROW_LIMIT, meta=meta)


def session_results(
    session_id: str,
    table: str = "board_results",
    columns: Optional[str] = None,
    limit: Optional[int] = None,
    refresh: bool = False,
    allow_live: bool = True,
) -> Dict[str, Any]:
    dfs, meta = _answer_tables(
        session_id, refresh=refresh, allow_live=allow_live)
    name = (table or "board_results").strip()
    if name not in dfs:
        raise ClubApiError(
            f"Unknown table '{name}' for session {session_id}",
            status_code=404,
            hint=f"Valid tables: {', '.join(sorted(dfs))}",
        )
    frame = dfs[name]
    if columns:
        wanted = [c.strip() for c in columns.split(",") if c.strip()]
        missing = [c for c in wanted if c not in frame.columns]
        if missing:
            raise ClubApiError(
                f"Unknown columns: {', '.join(missing)}",
                status_code=400,
                hint=f"Available columns: {', '.join(frame.columns)}",
            )
        frame = frame.select(wanted)
    meta = dict(meta)
    meta["table"] = name
    return dataframe_to_table(frame, limit=limit, meta=meta)


def session_sql(
    session_id: str,
    sql: str,
    limit: Optional[int] = None,
    refresh: bool = False,
    allow_live: bool = True,
) -> Dict[str, Any]:
    if not sql or not sql.strip():
        raise ClubApiError("sql is required", status_code=400)
    dfs, meta = _answer_tables(
        session_id, refresh=refresh, allow_live=allow_live)
    cap = clamp_limit(limit)
    query = sql.strip().rstrip(";")

    def tables(con: Any) -> None:
        for name, frame in dfs.items():
            if frame.width:  # DuckDB refuses a table without columns (an empty strat_place)
                con.register(name, frame)

    try:
        result = run_duckdb_sql(query, tables, limit=cap)
    except Exception as exc:
        raise ClubApiError(
            f"SQL failed: {exc}",
            status_code=400,
            hint=f"Registered tables: {', '.join(sorted(dfs))}",
        ) from exc
    meta = dict(meta)
    meta["sql"] = query
    table = dataframe_to_table(result, limit=cap, meta=meta)
    table["sql"] = query
    return table


def club_list(query: Optional[str] = None, limit: Optional[int] = None, refresh: bool = False) -> Dict[str, Any]:
    cap = clamp_limit(limit)
    cache_file = CACHE_DIR / "_clubs.json"
    source_url = f"{ACBL_ORIGIN}/club-results"
    cached = True
    source = "cache"
    fetched_at: Optional[str] = None
    rows: List[Dict[str, Any]] = []

    if not refresh:
        events = _parquet_scan("events")
        if events is not None:
            df = _collect_retry(
                events.group_by("club_id_number")
                .agg(
                    pl.col("club_name").last().alias("club_name"),
                    pl.len().alias("events"),
                )
                .sort("club_id_number")
            )
            if df is not None and not df.is_empty():
                rows = [
                    {
                        "club_id": rec.get("club_id_number"),
                        "club_name": rec.get("club_name"),
                        "events": rec.get("events"),
                        "type": "club",
                    }
                    for rec in df.to_dicts()
                    if rec.get("club_id_number")
                ]
                source = "parquet"
                fetched_at = _parquet_updated_iso()
        if not rows and cache_file.is_file():
            rows = _load_json(cache_file)
            fetched_at = _file_mtime_iso(cache_file)
        if not rows and CACHE_DIR.is_dir():
            for club_dir in sorted(CACHE_DIR.iterdir()):
                if not (club_dir.is_dir() and club_dir.name.isdigit()):
                    continue
                games = _games_from_cached_details(club_dir.name)
                rows.append(
                    {
                        "club_id": club_dir.name,
                        "club_name": games[0].get("club_name") if games else None,
                        "cached_sessions": len(games),
                        "type": "club",
                    }
                )
            if rows:
                fetched_at = _newest_mtime_iso(_iter_session_cache_files())

    if (refresh or not rows) and _live_allowed():
        html, _complete = _playwright_paginated_html(source_url, limit=0)
        rows = parse_club_directory_html(html)
        if not rows:
            raise ClubApiError(
                "Could not parse club directory from my.acbl.org/club-results",
                status_code=502,
                hint=CLOUDFLARE_HINT,
            )
        _save_json(cache_file, rows)
        cached = False
        source = "live"
        fetched_at = _now_iso()

    q = (query or "").strip().lower()
    if q:
        filtered = []
        for row in rows:
            blob = " ".join(str(v) for v in row.values() if v is not None).lower()
            score = 100.0 if q in blob else float(fuzz.WRatio(q, blob))
            if score >= 55.0:
                matched = dict(row)
                matched["match_score"] = round(score, 1)
                filtered.append(matched)
        rows = sorted(
            filtered,
            key=lambda row: (
                -float(row["match_score"]),
                str(row.get("club_name") or ""),
            ),
        )
    return rows_to_table(
        rows,
        limit=cap,
        meta={"source_url": source_url, "source": source, "cached": cached, "fetched_at": fetched_at},
    )


def _normalize_fuzzy_text(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(character for character in text if not unicodedata.combining(character))
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def _fuzzy_text_score(candidate: object, query: object) -> float:
    haystack = _normalize_fuzzy_text(candidate)
    needle = _normalize_fuzzy_text(query)
    if not haystack or not needle:
        return 0.0
    if needle in haystack:
        return 1.0
    scores = [SequenceMatcher(None, needle, haystack).ratio()]
    tokens = haystack.split()
    width = max(1, len(needle.split()))
    for start in range(len(tokens)):
        window = " ".join(tokens[start : start + width])
        scores.append(SequenceMatcher(None, needle, window).ratio())
    return max(scores)


def _rank_player_name_rows(
    rows: List[Dict[str, Any]],
    query: str,
    *,
    min_score: float = 0.72,
    drop_below: bool = False,
) -> List[Dict[str, Any]]:
    ranked: List[tuple[float, int, int, Dict[str, Any]]] = []
    needle = _normalize_fuzzy_text(query)
    for row in rows:
        name = str(row.get("player_name") or "")
        score = _fuzzy_text_score(name, query)
        last = _normalize_fuzzy_text(name).split()[-1] if name else ""
        if drop_below and score < min_score and needle not in last:
            continue
        ranked.append(
            (
                score,
                1 if last == needle else 0,
                1 if needle and last.startswith(needle) else 0,
                {**row, "match_score": round(score * 100.0, 1)},
            )
        )
    ranked.sort(key=lambda item: (-item[0], -item[1], -item[2], str(item[3].get("player_name") or "")))
    return [item[3] for item in ranked]


def _player_lookup_from_parquet(
    query: str, by_number: bool, club_id: Optional[str], limit: int
) -> List[Dict[str, Any]]:
    """Name <-> number lookup against the stage-1b players parquet
    (151k players, all club sessions), optionally scoped to one club."""
    players = _parquet_scan("players")
    if players is None:
        return []
    if by_number:
        base = players.filter(pl.col("id_number") == pl.lit(query))
    else:
        tokens = [token for token in query.lower().replace(",", " ").split() if token]
        name_expr = pl.lit(True)
        for token in tokens:
            name_expr &= (
                pl.col("name")
                .str.to_lowercase()
                .str.contains(token, literal=True)
            )
        base = players.filter(name_expr)
    base = base.select("id_number", "name", "city", "state", "mp_total", "pair_summary_id", "transaction_date")
    if club_id:
        pairs = _parquet_scan("pair_summaries")
        sections = _parquet_scan("sections")
        sessions = _parquet_scan("sessions")
        events = _parquet_scan("events")
        if any(lf is None for lf in (pairs, sections, sessions, events)):
            return []
        base = (
            base.join(pairs.select(pl.col("id").alias("pair_summary_id"), "section_id"), on="pair_summary_id")
            .join(sections.select(pl.col("id").alias("section_id"), "session_id"), on="section_id")
            .join(sessions.select(pl.col("id").alias("session_id"), "event_id"), on="session_id")
            .join(events.select(pl.col("id").alias("event_id"), "club_id_number"), on="event_id")
            .filter(pl.col("club_id_number") == pl.lit(str(club_id)))
        )
    lazy = (
        base.sort("transaction_date")
        .group_by("id_number")
        .agg(
            pl.col("name").last(),
            pl.col("city").last(),
            pl.col("state").last(),
            pl.col("mp_total").last(),
            pl.len().alias("club_sessions"),
        )
        .sort("name")
        .head(limit)
    )
    df = _collect_retry(lazy)
    if df is None or df.is_empty():
        if by_number or club_id:
            return []
        return _fuzzy_player_lookup_from_parquet(query, limit)
    rows = [
        {
            "player_number": rec.get("id_number"),
            "player_name": _given_name_first(rec.get("name")),
            "city": rec.get("city"),
            "state": rec.get("state"),
            "mp_total": rec.get("mp_total"),
            "club_sessions": rec.get("club_sessions"),
            "club_id": str(club_id) if club_id else None,
            "source": "club_results_parquet",
        }
        for rec in df.to_dicts()
    ]
    if by_number:
        return rows
    return _rank_player_name_rows(rows, query)


def _fuzzy_player_lookup_from_parquet(
    query: str, limit: int
) -> List[Dict[str, Any]]:
    """Return typo-tolerant name matches from a bounded candidate set."""
    players = _parquet_scan("players")
    if players is None:
        return []
    tokens = [
        token for token in query.lower().replace(",", " ").split()
        if token
    ]
    candidate_expr = pl.lit(False)
    for token in tokens:
        fragments = (
            {token[index:index + 3] for index in range(len(token) - 2)}
            if len(token) >= 3 else {token}
        )
        for fragment in fragments:
            candidate_expr |= (
                pl.col("name")
                .str.to_lowercase()
                .str.contains(fragment, literal=True)
            )
    lazy = (
        players.filter(candidate_expr)
        .select(
            "id_number", "name", "city", "state", "mp_total",
            "transaction_date",
        )
        .sort("transaction_date")
        .group_by("id_number")
        .agg(
            pl.col("name").last(),
            pl.col("city").last(),
            pl.col("state").last(),
            pl.col("mp_total").last(),
            pl.len().alias("club_sessions"),
        )
    )
    frame = _collect_retry(lazy)
    if frame is None or frame.is_empty():
        return []
    rows = []
    for rec in frame.to_dicts():
        player_number = str(rec.get("id_number") or "").strip()
        if not player_number.isdigit():
            continue
        rows.append({
            "player_number": player_number,
            "player_name": _given_name_first(rec.get("name")),
            "city": rec.get("city"),
            "state": rec.get("state"),
            "mp_total": rec.get("mp_total"),
            "club_sessions": rec.get("club_sessions"),
            "club_id": None,
            "source": "club_results_parquet_fuzzy",
        })
    return _rank_player_name_rows(rows, query, drop_below=True)[:limit]


def _lookup_from_parquet(query: str, by_number: bool, limit: int) -> List[Dict[str, Any]]:
    path = _player_info_path()
    if path is None:
        return []
    df = pl.read_parquet(path)
    number_col = next((c for c in ("acbl_number", "player_number", "id_number") if c in df.columns), None)
    name_cols = [c for c in ("player_name", "name", "last_name", "first_name") if c in df.columns]
    if by_number and number_col:
        df = df.filter(pl.col(number_col).cast(pl.Utf8) == query)
    elif name_cols:
        expr = None
        for col in name_cols:
            piece = pl.col(col).cast(pl.Utf8).str.to_lowercase().str.contains(query.lower(), literal=True)
            expr = piece if expr is None else (expr | piece)
        df = df.filter(expr)
    else:
        return []
    keep = [c for c in df.columns if not str(c).startswith("mp_")]
    df = df.select(keep).head(limit)
    rows = []
    for rec in df.to_dicts():
        rec["source"] = "parquet"
        rows.append(rec)
    return rows


def player_lookup(
    query: str,
    session_id: Optional[str] = None,
    club_id: Optional[str] = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    q = (query or "").strip()
    if not q:
        raise ClubApiError("q is required (player name or ACBL number)", status_code=400)
    cap = clamp_limit(limit)
    by_number = q.isdigit()
    rows: List[Dict[str, Any]] = []
    sources: List[str] = []
    cached = True

    if session_id:
        data, cached, _path = _fetch_session_json(session_id, refresh=False)
        rows.extend(_extract_players_from_session(data, session_id))
        sources.append(f"session:{session_id}{' (cache)' if cached else ''}")
    else:
        parquet_rows = _player_lookup_from_parquet(q, by_number=by_number, club_id=club_id, limit=cap)
        if parquet_rows:
            rows.extend(parquet_rows)
            sources.append("club_results_parquet")
        else:
            files: List[pathlib.Path]
            if club_id:
                files = [
                    p
                    for root in CACHE_ROOTS
                    for p in (root / str(club_id) / "details").glob("*.data.json")
                ]
            else:
                files = list(_iter_session_cache_files())
            for path in files:
                try:
                    data = _load_json(path)
                except Exception:
                    continue
                sid = str(data.get("id") or path.name.replace(".data.json", ""))
                rows.extend(_extract_players_from_session(data, sid))
            sources.append("session-cache")

    if by_number:
        rows = [r for r in rows if str(r.get("player_number") or "") == q]
    elif session_id:
        tokens = [token for token in q.lower().replace(",", " ").split() if token]
        rows = [
            r for r in rows
            if all(
                token in str(r.get("player_name") or "").lower()
                for token in tokens
            )
        ]

    if not rows:
        parquet_rows = _lookup_from_parquet(q, by_number=by_number, limit=cap)
        if parquet_rows:
            sources.append("player_info_parquet")
            for rec in parquet_rows:
                number = str(rec.get("acbl_number") or rec.get("player_number") or rec.get("id_number") or "")
                name = rec.get("player_name") or rec.get("name") or rec.get("last_name")
                rows.append(
                    {
                        "player_number": number,
                        "player_name": name,
                        "session_id": None,
                        "club_id": rec.get("club"),
                        "source": "parquet",
                    }
                )

    if not rows:
        raise ClubApiError(
            f"No players matching '{q}'",
            status_code=404,
            hint="Pass session_id for a game roster, club_id to scan that club's cached sessions, or configure ACBL_PLAYER_INFO_PARQUET.",
        )
    return rows_to_table(
        rows,
        limit=cap,
        meta={
            "query": q,
            "by_number": by_number,
            "sources": sources,
            "cached": cached,
            "fetched_at": _now_iso(),
        },
    )
