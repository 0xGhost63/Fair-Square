#!/usr/bin/env python3
"""
Fair Square — Flask Web Server
Wires the Fair Square frontend with the Chess.com fair-play detection backend.
"""
from __future__ import annotations

import atexit
import json
import logging
import math
import os
import pickle
import queue
import re
import sqlite3
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess.engine
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k.startswith("export "):
                k = k[len("export "):].strip()
            v = v.strip().strip('"').strip("'")
            if k and v:
                os.environ[k] = v
    except Exception:
        pass


_load_dotenv()

from conf.ConfigWrapper import ConfigWrapper
from modules.chesscom.ChesscomAdapter import ChesscomAdapter, ChesscomConfig
from modules.fishnet.fishnet import stockfish_command
from modules.game.AnalysedGame import GameAnalysedGame
from modules.game.Colour import Colour
from modules.game.EngineTools import EngineTools
from modules.game.Player import Player, PlayerID
from modules.fairplay.Env import Env as ModelEnv
from modules.fairplay.FairPlayEngine import FairPlayEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("fairsquare")

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Configuration & Bounds (Optimal Defaults Pre-configured)
# ---------------------------------------------------------------------------
MIN_GAMES = 1
DEFAULT_MAX_GAMES = 200
HARD_MAX_GAMES = 5000
DEFAULT_GAMES = 50

MIN_NODES = 50_000
MAX_NODES = 1_000_000
DEFAULT_NODES = 350_000

CPU_COUNT = os.cpu_count() or 4
MIN_THREADS = 1
MAX_THREADS = max(4, min(16, CPU_COUNT))
DEFAULT_THREADS = max(2, min(MAX_THREADS, CPU_COUNT))

DEFAULT_TIME_CONTROL = "all"
CACHE_TTL_SECONDS = 600
SYNC_FRESH_SECONDS = 45.0

# ---------------------------------------------------------------------------
# Global Model & Locks
# ---------------------------------------------------------------------------
_config_lock = threading.Lock()
_user_locks_guard = threading.Lock()
_user_locks: Dict[str, threading.Lock] = {}
_model_lock = threading.Lock()
_fair_play_model: Optional[FairPlayEngine] = None
_app_config: Optional[ConfigWrapper] = None


def get_user_lock(username: str) -> threading.Lock:
    key = username.strip().lstrip("@").lower() or "_default"
    with _user_locks_guard:
        if key not in _user_locks:
            _user_locks[key] = threading.Lock()
        return _user_locks[key]


def load_config() -> ConfigWrapper:
    global _app_config
    with _config_lock:
        if _app_config is not None:
            return _app_config
        toml_path = ROOT / "conf" / "config.toml"
        json_path = ROOT / "conf" / "config.json"
        if toml_path.exists():
            _app_config = ConfigWrapper.new(str(toml_path))
        elif json_path.exists():
            _app_config = ConfigWrapper.new(str(json_path))
        else:
            raise FileNotFoundError("No conf/config.toml or conf/config.json found.")
        return _app_config


def get_model() -> FairPlayEngine:
    global _fair_play_model
    if _fair_play_model is None:
        conf = load_config()
        model_env = ModelEnv(conf)
        _fair_play_model = FairPlayEngine(model_env, newmodel=False)
        logger.info("Fair-play neural network model loaded.")
    return _fair_play_model


CACHE_DIR = ROOT / "cache"
DB_PATH = CACHE_DIR / "fairsquare_cache.db"
_db_init_lock = threading.Lock()
_db_initialized = False
_db_local = threading.local()

_groq_session = requests.Session()
_groq_adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
_groq_session.mount("https://", _groq_adapter)
_EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf]")


def _get_db_conn() -> sqlite3.Connection:
    conn = getattr(_db_local, "conn", None)
    if conn is None:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(DB_PATH), timeout=30.0, check_same_thread=False)
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA cache_size=-65536;")
        conn.execute("PRAGMA mmap_size=268435456;")
        conn.execute("PRAGMA busy_timeout=30000;")
        _db_local.conn = conn
    return conn


def init_cache_db() -> None:
    global _db_initialized
    if _db_initialized:
        return
    with _db_init_lock:
        if _db_initialized:
            return
        conn = _get_db_conn()
        conn.execute("PRAGMA journal_mode=WAL;")
        with conn:
            # Check if analyzed_games exists with old single-column PK (game_id)
            existing = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='analyzed_games'"
            ).fetchone()
            if existing and existing[0] and "PRIMARY KEY (username, game_id)" not in existing[0]:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS analyzed_games_v2 (
                        username TEXT NOT NULL,
                        game_id TEXT NOT NULL,
                        nodes INTEGER NOT NULL,
                        gag_blob BLOB NOT NULL,
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (username, game_id)
                    ) WITHOUT ROWID
                    """
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO analyzed_games_v2 (username, game_id, nodes, gag_blob, updated_at)
                    SELECT LOWER(username), game_id, nodes, gag_blob, updated_at FROM analyzed_games
                    """
                )
                conn.execute("DROP TABLE analyzed_games")
                conn.execute("ALTER TABLE analyzed_games_v2 RENAME TO analyzed_games")
            else:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS analyzed_games (
                        username TEXT NOT NULL,
                        game_id TEXT NOT NULL,
                        nodes INTEGER NOT NULL,
                        gag_blob BLOB NOT NULL,
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (username, game_id)
                    ) WITHOUT ROWID
                    """
                )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_reports (
                    cache_key TEXT PRIMARY KEY,
                    result_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chesscom_games (
                    username TEXT NOT NULL,
                    game_id TEXT NOT NULL,
                    end_time INTEGER NOT NULL,
                    time_class TEXT NOT NULL,
                    opponent TEXT NOT NULL,
                    rating INTEGER,
                    url TEXT NOT NULL,
                    ply_count INTEGER NOT NULL,
                    has_emts INTEGER NOT NULL,
                    is_valid INTEGER NOT NULL,
                    game_blob BLOB,
                    PRIMARY KEY (username, game_id)
                ) WITHOUT ROWID
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cc_games_eligible ON chesscom_games (username, is_valid, has_emts, end_time DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cc_games_tc_eligible ON chesscom_games (username, time_class, is_valid, has_emts, end_time DESC)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS player_sync (
                    username TEXT PRIMARY KEY,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    latest_end_time INTEGER NOT NULL,
                    last_synced_at REAL NOT NULL
                ) WITHOUT ROWID
                """
            )

            row = conn.execute("SELECT COUNT(*) FROM analyzed_games").fetchone()
            if row and row[0] == 0:
                _migrate_legacy_pickles(conn)
        _db_initialized = True


def _migrate_legacy_pickles(conn: sqlite3.Connection) -> None:
    """Import existing analysis_checkpoint_*.pkl files into SQLite on first run."""
    migrated = 0
    now_ts = time.time()
    pkl_files = list(CACHE_DIR.glob("analysis_checkpoint_*.pkl")) + list(ROOT.glob("analysis_checkpoint_*.pkl"))
    for pkl_file in pkl_files:
        uname = pkl_file.stem.replace("analysis_checkpoint_", "", 1).lower()
        try:
            with open(pkl_file, "rb") as f:
                data = pickle.load(f)
            if isinstance(data, dict):
                gags = data.get("games", data.get("analyzed_games", []))
                nodes_map = data.get("nodes_per_game", {})
            elif isinstance(data, list):
                gags = data
                nodes_map = {}
            else:
                continue
            for gag in gags:
                gid = getattr(getattr(gag, "game", None), "id", None)
                if not gid:
                    continue
                n = int(nodes_map.get(gid, DEFAULT_NODES))
                blob = zlib.compress(pickle.dumps(gag, protocol=pickle.HIGHEST_PROTOCOL), level=1)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO analyzed_games (username, game_id, nodes, gag_blob, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (uname, gid, n, blob, now_ts),
                )
                migrated += 1
        except Exception as exc:
            logger.warning("Skipping legacy checkpoint %s during migration: %s", pkl_file, exc)
    if migrated:
        logger.info("Migrated %d cached games into %s", migrated, DB_PATH.name)


def count_cached_games() -> int:
    init_cache_db()
    row = _get_db_conn().execute("SELECT COUNT(*) FROM analyzed_games").fetchone()
    return int(row[0]) if row else 0


def load_cached_games_for_user(
    username: str,
    game_ids: Optional[List[str]] = None,
    min_nodes: int = 0,
) -> Tuple[Dict[str, GameAnalysedGame], Dict[str, int]]:
    init_cache_db()
    uname = username.lower()
    gag_by_id: Dict[str, GameAnalysedGame] = {}
    nodes_per_game: Dict[str, int] = {}
    conn = _get_db_conn()

    if game_ids is not None:
        if not game_ids:
            return gag_by_id, nodes_per_game
        rows = []
        chunk_size = 500
        for i in range(0, len(game_ids), chunk_size):
            chunk = game_ids[i:i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows.extend(
                conn.execute(
                    f"SELECT game_id, nodes, gag_blob FROM analyzed_games WHERE username = ? AND game_id IN ({placeholders})",
                    [uname, *chunk],
                ).fetchall()
            )
    else:
        rows = conn.execute(
            "SELECT game_id, nodes, gag_blob FROM analyzed_games WHERE username = ?",
            (uname,),
        ).fetchall()

    for gid, n, blob in rows:
        n_int = int(n)
        nodes_per_game[gid] = n_int
        if n_int < min_nodes:
            continue
        try:
            gag = pickle.loads(zlib.decompress(blob))
            gag_by_id[gid] = gag
        except Exception as exc:
            logger.warning("Failed to decode cached game %s: %s", gid, exc)
    return gag_by_id, nodes_per_game


def save_cached_game(username: str, game_id: str, nodes: int, gag: GameAnalysedGame) -> None:
    init_cache_db()
    blob = zlib.compress(pickle.dumps(gag, protocol=pickle.HIGHEST_PROTOCOL), level=1)
    conn = _get_db_conn()
    with conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO analyzed_games (username, game_id, nodes, gag_blob, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (username.lower(), game_id, int(nodes), blob, time.time()),
        )


def get_cached_report(cache_key: Tuple[str, int, int, str]) -> Optional[Dict[str, Any]]:
    init_cache_db()
    key_str = "|".join(str(x) for x in cache_key)
    row = _get_db_conn().execute(
        "SELECT result_json, created_at FROM analysis_reports WHERE cache_key = ?",
        (key_str,),
    ).fetchone()
    if not row:
        return None
    result_json, created_at = row
    if time.time() - float(created_at) >= CACHE_TTL_SECONDS:
        return None
    try:
        return json.loads(result_json)
    except Exception:
        return None


def save_cached_report(cache_key: Tuple[str, int, int, str], result: Dict[str, Any]) -> None:
    init_cache_db()
    key_str = "|".join(str(x) for x in cache_key)
    conn = _get_db_conn()
    with conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO analysis_reports (cache_key, result_json, created_at)
            VALUES (?, ?, ?)
            """,
            (key_str, json.dumps(result), time.time()),
        )


def _extract_raw_game_row(
    adapter: ChesscomAdapter,
    cg: Dict[str, Any],
    uname: str,
) -> Optional[Tuple[Any, ...]]:
    """Convert one raw Chess.com game dict into a chesscom_games SQLite row."""
    url = cg.get("url", "") or ""
    raw_id = url.split("/")[-1] if url else str(cg.get("end_time", ""))
    if not raw_id:
        return None
    gid = f"chesscom_{raw_id}"
    white = cg.get("white", {}) or {}
    black = cg.get("black", {}) or {}
    w_user = (white.get("username") or "").lower()
    is_white = w_user == uname
    player_side = white if is_white else black
    opp_side = black if is_white else white
    rating_raw = player_side.get("rating")
    rating_val = int(rating_raw) if isinstance(rating_raw, (int, float)) else None
    end_time = int(cg.get("end_time", 0) or 0)
    time_class = (cg.get("time_class") or "unknown").lower()
    opponent = opp_side.get("username") or "unknown"
    full_url = url or f"https://www.chess.com/game/live/{raw_id}"

    game = adapter.convert_to_game(cg)
    if game is not None:
        ply_count = len(game.pgn)
        has_emts = 1 if game.emts else 0
        is_valid = 1
        blob = zlib.compress(pickle.dumps(game, protocol=pickle.HIGHEST_PROTOCOL), level=1)
    else:
        ply_count = 0
        has_emts = 0
        is_valid = 0
        blob = None

    return (
        uname,
        gid,
        end_time,
        time_class,
        opponent,
        rating_val,
        full_url,
        ply_count,
        has_emts,
        is_valid,
        blob,
    )


def _store_raw_games_in_db(
    conn: sqlite3.Connection,
    adapter: ChesscomAdapter,
    raw_games: List[Dict[str, Any]],
    uname: str,
    existing_ids: Optional[set] = None,
) -> int:
    rows = []
    seen = existing_ids if existing_ids is not None else set()
    for cg in raw_games:
        url = cg.get("url", "") or ""
        raw_id = url.split("/")[-1] if url else str(cg.get("end_time", ""))
        if not raw_id:
            continue
        gid = f"chesscom_{raw_id}"
        if gid in seen:
            continue
        seen.add(gid)
        row = _extract_raw_game_row(adapter, cg, uname)
        if row is not None:
            rows.append(row)

    if rows:
        conn.executemany(
            """
            INSERT OR IGNORE INTO chesscom_games (
                username, game_id, end_time, time_class, opponent, rating,
                url, ply_count, has_emts, is_valid, game_blob
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def sync_player_games(
    username: str,
    start_date: str,
    end_date: str,
    force_refresh: bool = False,
) -> None:
    """Incrementally sync a player's Chess.com games into SQLite (migrating JSON cache once if present)."""
    init_cache_db()
    uname = username.strip().lstrip("@").lower()
    conn = _get_db_conn()
    now_ts = time.time()

    sync_row = conn.execute(
        "SELECT start_date, end_date, latest_end_time, last_synced_at FROM player_sync WHERE username = ?",
        (uname,),
    ).fetchone()

    if (
        sync_row
        and not force_refresh
        and sync_row[0] == start_date
        and sync_row[1] == end_date
        and (now_ts - float(sync_row[3])) < SYNC_FRESH_SECONDS
    ):
        return

    adapter = ChesscomAdapter(ChesscomConfig(
        player=uname,
        start_date=start_date,
        end_date=end_date,
        time_control=None,
        max_games=None,
    ))

    # One-time migration from legacy JSON cache if player_sync has no record yet
    if sync_row is None:
        json_path = CACHE_DIR / f"chesscom_games_cache_{uname}.json"
        if not json_path.exists():
            json_path = ROOT / f"chesscom_games_cache_{uname}.json"
        if json_path.exists():
            try:
                raw_json = json.loads(json_path.read_text(encoding="utf-8"))
                if isinstance(raw_json, list) and raw_json:
                    with conn:
                        _store_raw_games_in_db(conn, adapter, raw_json, uname)
                        latest_ts = max(int(g.get("end_time", 0) or 0) for g in raw_json)
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO player_sync (username, start_date, end_date, latest_end_time, last_synced_at)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (uname, start_date, end_date, latest_ts, 0.0),
                        )
                    sync_row = (start_date, end_date, latest_ts, 0.0)
            except Exception as exc:
                logger.warning("Failed importing JSON cache for %s: %s", uname, exc)

    if sync_row is None or start_date < sync_row[0]:
        # Full date-range fetch concurrently via /games/archives
        raw_games = adapter.fetch_games_in_range()
        if raw_games:
            existing_ids = {
                r[0]
                for r in conn.execute("SELECT game_id FROM chesscom_games WHERE username = ?", (uname,)).fetchall()
            }
            latest_ts = max(int(g.get("end_time", 0) or 0) for g in raw_games)
            with conn:
                _store_raw_games_in_db(conn, adapter, raw_games, uname, existing_ids=existing_ids)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO player_sync (username, start_date, end_date, latest_end_time, last_synced_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (uname, start_date, end_date, latest_ts, now_ts),
                )
        else:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO player_sync (username, start_date, end_date, latest_end_time, last_synced_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (uname, start_date, end_date, int(sync_row[2]) if sync_row else 0, now_ts),
                )
        return

    # Incremental fetch from latest_end_time's month to end_date
    latest_ts = int(sync_row[2])
    if latest_ts <= 0:
        raw_games = adapter.fetch_games_in_range()
        if raw_games:
            latest_ts = max(int(g.get("end_time", 0) or 0) for g in raw_games)
            with conn:
                _store_raw_games_in_db(conn, adapter, raw_games, uname)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO player_sync (username, start_date, end_date, latest_end_time, last_synced_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (uname, start_date, end_date, latest_ts, now_ts),
                )
        else:
            with conn:
                conn.execute(
                    "UPDATE player_sync SET last_synced_at = ? WHERE username = ?",
                    (now_ts, uname),
                )
        return

    latest_dt = datetime.fromtimestamp(latest_ts)
    min_ym = (latest_dt.year, latest_dt.month)
    end_parts = end_date.split("/")
    max_ym = (int(end_parts[0]), int(end_parts[1]))

    archive_urls = adapter.fetch_archive_urls(uname)
    target_urls: List[str] = []
    if archive_urls is not None:
        for u in archive_urls:
            parts = u.rstrip("/").split("/")
            if len(parts) >= 2 and parts[-2].isdigit() and parts[-1].isdigit():
                ym = (int(parts[-2]), int(parts[-1]))
                if min_ym <= ym <= max_ym:
                    target_urls.append(u)
    else:
        y, m = min_ym
        while (y, m) <= max_ym:
            target_urls.append(f"{adapter.BASE_URL}/player/{uname}/games/{y}/{m:02d}")
            m += 1
            if m > 12:
                m = 1
                y += 1

    fetched = adapter.fetch_games_from_urls_concurrent(target_urls)
    newer_candidates = [g for g in fetched if int(g.get("end_time", 0) or 0) > latest_ts]

    if newer_candidates:
        existing_ids = {
            r[0]
            for r in conn.execute(
                "SELECT game_id FROM chesscom_games WHERE username = ? AND end_time >= ?",
                (uname, latest_ts),
            ).fetchall()
        }
        new_latest = max(latest_ts, max(int(g.get("end_time", 0) or 0) for g in newer_candidates))
        with conn:
            _store_raw_games_in_db(conn, adapter, newer_candidates, uname, existing_ids=existing_ids)
            conn.execute(
                """
                UPDATE player_sync
                SET start_date = ?, end_date = ?, latest_end_time = ?, last_synced_at = ?
                WHERE username = ?
                """,
                (start_date, end_date, new_latest, now_ts, uname),
            )
    else:
        with conn:
            conn.execute(
                "UPDATE player_sync SET start_date = ?, end_date = ?, last_synced_at = ? WHERE username = ?",
                (start_date, end_date, now_ts, uname),
            )


def query_player_game_counts(
    username: str,
    tc_filter: str,
    min_ply: int,
    max_ply: int,
) -> Tuple[int, int]:
    """Return (total_games, eligible_games) from SQLite in <1ms."""
    conn = _get_db_conn()
    if tc_filter:
        row = conn.execute(
            """
            SELECT COUNT(*),
                   COALESCE(SUM(CASE WHEN is_valid = 1 AND has_emts = 1 AND ply_count BETWEEN ? AND ? THEN 1 ELSE 0 END), 0)
            FROM chesscom_games
            WHERE username = ? AND time_class = ?
            """,
            (min_ply, max_ply, username, tc_filter),
        ).fetchone()
    else:
        row = conn.execute(
            """
            SELECT COUNT(*),
                   COALESCE(SUM(CASE WHEN is_valid = 1 AND has_emts = 1 AND ply_count BETWEEN ? AND ? THEN 1 ELSE 0 END), 0)
            FROM chesscom_games
            WHERE username = ?
            """,
            (min_ply, max_ply, username),
        ).fetchone()
    if not row:
        return 0, 0
    return int(row[0] or 0), int(row[1] or 0)


def load_target_games_from_db(
    username: str,
    tc_filter: str,
    min_ply: int,
    max_ply: int,
    games_limit: int,
) -> Tuple[List[Any], Dict[str, Dict[str, Any]], int, int]:
    """Load only the requested most-recent N eligible games from SQLite (oldest -> newest)."""
    total_games, eligible_count = query_player_game_counts(username, tc_filter, min_ply, max_ply)
    if total_games == 0 or eligible_count == 0 or games_limit > eligible_count:
        return [], {}, total_games, eligible_count

    conn = _get_db_conn()
    if tc_filter:
        rows = conn.execute(
            """
            SELECT game_id, end_time, time_class, opponent, rating, url, game_blob
            FROM chesscom_games
            WHERE username = ? AND time_class = ? AND is_valid = 1 AND has_emts = 1 AND ply_count BETWEEN ? AND ?
            ORDER BY end_time DESC
            LIMIT ?
            """,
            (username, tc_filter, min_ply, max_ply, games_limit),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT game_id, end_time, time_class, opponent, rating, url, game_blob
            FROM chesscom_games
            WHERE username = ? AND is_valid = 1 AND has_emts = 1 AND ply_count BETWEEN ? AND ?
            ORDER BY end_time DESC
            LIMIT ?
            """,
            (username, min_ply, max_ply, games_limit),
        ).fetchall()

    # Reverse so target_games is chronological (oldest -> newest), matching convert_all_games
    rows.reverse()
    target_games = []
    raw_lookup: Dict[str, Dict[str, Any]] = {}
    for gid, end_time, time_class, opponent, rating, url, blob in rows:
        if not blob:
            continue
        game = pickle.loads(zlib.decompress(blob))
        target_games.append(game)
        raw_lookup[gid] = {
            "url": url,
            "opponent": opponent,
            "rating": rating if rating is not None else "-",
            "end_time": end_time,
            "time_class": time_class,
        }
    return target_games, raw_lookup, total_games, eligible_count


# ---------------------------------------------------------------------------
# Persistent Warm Stockfish Pool
# ---------------------------------------------------------------------------
class _StockfishPool:
    """Thread-safe pool of warm Stockfish UCI processes to eliminate spawn/hash startup latency."""

    def __init__(self, max_size: int):
        self._max_size = max_size
        self._lock = threading.Lock()
        self._idle: List[Tuple[chess.engine.SimpleEngine, int, int]] = []

    def acquire(self, cmd: str, sf_threads: int, hash_mb: int) -> chess.engine.SimpleEngine:
        entry: Optional[Tuple[chess.engine.SimpleEngine, int, int]] = None
        with self._lock:
            while self._idle:
                cand = self._idle.pop()
                # Verify process has not exited
                transport = getattr(cand[0], "transport", None)
                if transport is not None and transport.get_returncode() is not None:
                    try:
                        cand[0].close()
                    except Exception:
                        pass
                    continue
                entry = cand
                break

        if entry is None:
            engine = chess.engine.SimpleEngine.popen_uci(cmd, timeout=60.0)
            engine.configure({"Threads": sf_threads, "Hash": hash_mb})
            return engine

        engine, cur_threads, cur_hash = entry
        cfg_updates = {}
        if cur_threads != sf_threads:
            cfg_updates["Threads"] = sf_threads
        if cur_hash != hash_mb:
            cfg_updates["Hash"] = hash_mb
        if cfg_updates:
            try:
                engine.configure(cfg_updates)
            except Exception:
                try:
                    engine.quit()
                except Exception:
                    pass
                engine = chess.engine.SimpleEngine.popen_uci(cmd, timeout=60.0)
                engine.configure({"Threads": sf_threads, "Hash": hash_mb})
        return engine

    def release(self, engine: chess.engine.SimpleEngine, sf_threads: int, hash_mb: int) -> None:
        transport = getattr(engine, "transport", None)
        if transport is not None and transport.get_returncode() is not None:
            try:
                engine.close()
            except Exception:
                pass
            return

        with self._lock:
            if len(self._idle) < self._max_size:
                self._idle.append((engine, sf_threads, hash_mb))
                return

        try:
            engine.quit()
        except Exception:
            pass

    def close_all(self) -> None:
        with self._lock:
            engines = [e for e, _, _ in self._idle]
            self._idle.clear()
        for eng in engines:
            try:
                eng.quit()
            except Exception:
                pass


_sf_pool = _StockfishPool(max_size=MAX_THREADS)
atexit.register(_sf_pool.close_all)


def compute_game_metrics(gag: GameAnalysedGame) -> Dict[str, Optional[float]]:
    """Compute ACPL, Top-1 match %, and Blunder rate from an AnalysedGame."""
    moves = gag.analysedGame.analysedMoves
    if not moves:
        return {"acpl": None, "top1_match": None, "blunder_rate": None}

    cpls: List[float] = []
    top1_hits = 0
    blunders = 0
    eval_moves = 0

    for m in moves:
        top = m.top()
        if top is None:
            continue
        top_cp = top.engineEval.cp
        played_cp = m.engineEval.cp
        if top_cp is not None and played_cp is not None:
            cpl = max(0.0, min(1000.0, float(top_cp - played_cp)))
            cpls.append(cpl)
            if cpl >= 200.0:
                blunders += 1
        elif m.winningChancesLoss() >= 0.2:
            blunders += 1

        eval_moves += 1
        if m.trueRank() == 1:
            top1_hits += 1

    if eval_moves == 0:
        return {"acpl": None, "top1_match": None, "blunder_rate": None}

    acpl = round(sum(cpls) / len(cpls), 1) if cpls else None
    top1_match = round((top1_hits / eval_moves) * 100.0, 1)
    blunder_rate = round((blunders / eval_moves) * 100.0, 1)
    return {
        "acpl": acpl,
        "top1_match": top1_match,
        "blunder_rate": blunder_rate,
    }


def build_raw_lookup(raw_games: List[Dict[str, Any]], username: str) -> Dict[str, Dict[str, Any]]:
    """Build lookup map from game_id ('chesscom_<id>') to Chess.com metadata."""
    lookup: Dict[str, Dict[str, Any]] = {}
    uname = username.lower()
    for cg in raw_games:
        url = cg.get("url", "")
        raw_id = url.split("/")[-1] if url else str(cg.get("end_time", ""))
        gid = f"chesscom_{raw_id}"
        white = cg.get("white", {})
        black = cg.get("black", {})
        w_user = (white.get("username") or "").lower()
        is_white = w_user == uname
        player_side = white if is_white else black
        opp_side = black if is_white else white
        lookup[gid] = {
            "url": url or f"https://www.chess.com/game/live/{raw_id}",
            "opponent": opp_side.get("username", "unknown"),
            "rating": player_side.get("rating", "-"),
            "end_time": cg.get("end_time", 0),
            "time_class": cg.get("time_class", "unknown"),
        }
    return lookup


def verdict_for_score(score: int) -> str:
    if score >= 70:
        return "HIGH SUSPICION"
    if score >= 50:
        return "ELEVATED SUSPICION"
    if score >= 35:
        return "MODERATE / WATCH"
    return "LOW SUSPICION"


def calculate_trends(game_rows: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    sorted_rows = sorted(game_rows, key=lambda g: g.get("end_time", 0), reverse=True)
    trends: Dict[str, Optional[float]] = {}
    for p in (10, 30, 90):
        if len(sorted_rows) >= p:
            avg = sum(g["probability"] for g in sorted_rows[:p]) / p
            trends[f"L{p}"] = round(avg, 1)
        else:
            trends[f"L{p}"] = None
    return trends


_sync_locks_guard = threading.Lock()
_sync_locks: Dict[str, threading.Lock] = {}


def _get_sync_lock(username: str) -> threading.Lock:
    key = username.strip().lstrip("@").lower() or "_default"
    with _sync_locks_guard:
        if key not in _sync_locks:
            _sync_locks[key] = threading.Lock()
        return _sync_locks[key]


def run_analysis(
    username: str,
    games_limit: int,
    nodes: int,
    threads: int,
    time_control: str,
    reanalyze: bool,
    emit=None,
) -> Dict[str, Any]:
    """Run the full Chess.com -> Stockfish -> Neural Network pipeline."""
    def send(payload: Dict[str, Any]) -> None:
        if emit:
            emit(payload)

    clean_user = username.strip().lstrip("@").lower()
    if not clean_user:
        raise ValueError("Please enter a valid Chess.com username.")

    tc_filter = time_control.strip().lower()
    if tc_filter in ("", "all"):
        tc_filter = ""

    cache_key = (clean_user, games_limit, nodes, tc_filter)
    if not reanalyze:
        cached_res = get_cached_report(cache_key)
        if cached_res is not None:
            send({"type": "step", "step": 4, "text": "Loaded from recent SQLite report cache..."})
            scored = cached_res.get("games_scored", 0)
            send({"type": "progress", "current": scored, "total": scored, "opponent": ""})
            return cached_res

    conf = load_config()
    model = get_model()

    # Step 1: Fetch/sync games from Chess.com via SQLite incremental cache
    send({"type": "step", "step": 1, "text": f"Connecting to Chess.com API for @{clean_user}..."})

    chesscom_conf = conf.get("chesscom", {})
    if isinstance(chesscom_conf, ConfigWrapper):
        chesscom_conf = chesscom_conf.asdict()

    now = datetime.now()
    current_ym = f"{now.year}/{now.month:02d}"
    one_year_ago_ym = f"{now.year - 1}/{now.month:02d}"

    start_date = chesscom_conf.get("start_date", "") or one_year_ago_ym
    end_date = chesscom_conf.get("end_date", "") or current_ym

    with _get_sync_lock(clean_user):
        sync_player_games(clean_user, start_date, end_date)

    analysis_conf = conf.get("analysis", {})
    min_ply = int(analysis_conf.get("min_ply", 18)) if analysis_conf else 18
    max_ply = int(analysis_conf.get("max_ply", 144)) if analysis_conf else 144

    send({"type": "step", "step": 2, "text": "Loading eligible games from SQLite cache..."})

    target_games, raw_lookup, total_filtered, eligible_count = load_target_games_from_db(
        clean_user, tc_filter, min_ply, max_ply, games_limit
    )

    if total_filtered == 0:
        if tc_filter and query_player_game_counts(clean_user, "", min_ply, max_ply)[0] > 0:
            raise ValueError(f"No {tc_filter} games found for @{clean_user}.")
        raise ValueError(f"No Chess.com games found for @{clean_user} in the past year.")

    if eligible_count == 0:
        raise ValueError(
            f"No eligible games found for @{clean_user}. "
            f"Optimal game length is 20–60 moves ({min_ply}–{max_ply} ply) with clock timing data."
        )

    if games_limit > eligible_count:
        raise ValueError(
            f"Invalid game count: requested {games_limit} games, but @{clean_user} only has "
            f"{eligible_count} eligible games. Optimal game length: 20–60 moves ({min_ply}–{max_ply} ply)."
        )

    total_target = len(target_games)

    # Load existing analyzed games ONLY for the target window
    if reanalyze:
        gag_by_id: Dict[str, GameAnalysedGame] = {}
        nodes_per_game: Dict[str, int] = {}
    else:
        gag_by_id, nodes_per_game = load_cached_games_for_user(
            clean_user,
            game_ids=[g.id for g in target_games],
            min_nodes=nodes,
        )

    games_to_analyze = [
        g for g in target_games
        if g.id not in gag_by_id or (not reanalyze and nodes_per_game.get(g.id, 0) < nodes)
    ]

    # Step 3: Run Stockfish in parallel across games (zero impact on model)
    worker_count = min(len(games_to_analyze), max(1, threads)) if games_to_analyze else 0
    send({
        "type": "step",
        "step": 3,
        "text": f"Evaluating {total_target} games with Stockfish ({nodes:,} nodes, {worker_count or threads} workers)...",
    })

    sf_conf = conf.get("stockfish", {})
    sf_memory = int(sf_conf.get("memory", 1024)) if sf_conf else 1024
    sf_update = bool(sf_conf.get("update", False)) if sf_conf else False

    player_id = PlayerID(clean_user)
    completed_count = total_target - len(games_to_analyze)

    if completed_count > 0:
        send({
            "type": "progress",
            "current": completed_count,
            "total": total_target,
            "opponent": "",
        })

    if games_to_analyze:
        cmd = stockfish_command(sf_update)
        sf_threads_per_worker = max(1, threads // worker_count)
        max_hash_per_worker = 256 if nodes >= 750_000 else 128
        per_worker_hash = min(max_hash_per_worker, max(32, sf_memory // max(1, worker_count)))

        # Longest-processing-time first scheduling prevents tail stragglers across workers
        games_to_analyze.sort(key=lambda g: len(g.pgn), reverse=True)
        work_q: queue.Queue = queue.Queue()
        for g in games_to_analyze:
            work_q.put(g)

        state_lock = threading.Lock()

        def stockfish_worker() -> None:
            engine = _sf_pool.acquire(cmd, sf_threads_per_worker, per_worker_hash)
            engine_tools = EngineTools(engine)
            try:
                while True:
                    try:
                        g = work_q.get_nowait()
                    except queue.Empty:
                        break
                    meta = raw_lookup.get(g.id, {})
                    opp_name = meta.get("opponent", "")
                    colour: Colour = (g.white.lower() == clean_user)

                    analysed_game = None
                    try:
                        analysed_game, _ = engine_tools.analyseGame(g, colour, nodes)
                    except Exception as exc:
                        logger.warning("Stockfish failed on game %s: %s", g.id, exc)
                        # Respawn engine once if process died mid-game
                        transport = getattr(engine, "transport", None)
                        if transport is not None and transport.get_returncode() is not None:
                            try:
                                engine.close()
                            except Exception:
                                pass
                            try:
                                engine = chess.engine.SimpleEngine.popen_uci(cmd, timeout=60.0)
                                engine.configure({"Threads": sf_threads_per_worker, "Hash": per_worker_hash})
                                engine_tools = EngineTools(engine)
                                analysed_game, _ = engine_tools.analyseGame(g, colour, nodes)
                            except Exception as retry_exc:
                                logger.warning("Stockfish retry failed on game %s: %s", g.id, retry_exc)

                    if analysed_game is not None:
                        gag = GameAnalysedGame(analysedGame=analysed_game, game=g)
                        save_cached_game(clean_user, g.id, nodes, gag)
                        with state_lock:
                            gag_by_id[g.id] = gag
                            nodes_per_game[g.id] = nodes

                    with state_lock:
                        nonlocal completed_count
                        completed_count += 1
                        cur_progress = completed_count

                    send({
                        "type": "progress",
                        "current": cur_progress,
                        "total": total_target,
                        "opponent": opp_name,
                    })
                    work_q.task_done()
            finally:
                _sf_pool.release(engine, sf_threads_per_worker, per_worker_hash)

        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = [pool.submit(stockfish_worker) for _ in range(worker_count)]
            for fut in futures:
                fut.result()

    # Gather analyzed games for the target window
    selected_gags = [gag_by_id[g.id] for g in target_games if g.id in gag_by_id]
    if not selected_gags:
        raise ValueError("Stockfish could not analyze any of the selected games.")

    # Step 4: Hybrid Engine + Timing Neural Network Evaluation
    send({"type": "step", "step": 4, "text": "Evaluating Hybrid Engine + Timing Model..."})

    player_obj = Player(
        id=player_id,
        titled=False,
        engine=False,
        gamesPlayed=len(selected_gags),
    )
    with _model_lock:
        report = model.createReport(player_obj, selected_gags, owner="fair-square-web")

    # Build per-game rows (newest first)
    gag_lookup = {gag.game.id: gag for gag in selected_gags}
    game_rows: List[Dict[str, Any]] = []
    ratings: List[int] = []
    acpls: List[float] = []
    top1s: List[float] = []
    blunders: List[float] = []
    probs: List[int] = []

    for gr in report.gameReports:
        gid = gr.gameId
        meta = raw_lookup.get(gid, {})
        end_time = meta.get("end_time", 0)
        date_str = datetime.fromtimestamp(end_time).strftime("%Y-%m-%d") if end_time else "-"
        rating_val = meta.get("rating", "-")
        if isinstance(rating_val, (int, float)):
            ratings.append(int(rating_val))

        metrics = compute_game_metrics(gag_lookup[gid]) if gid in gag_lookup else {}
        if metrics.get("acpl") is not None:
            acpls.append(metrics["acpl"])
        if metrics.get("top1_match") is not None:
            top1s.append(metrics["top1_match"])
        if metrics.get("blunder_rate") is not None:
            blunders.append(metrics["blunder_rate"])

        prob = int(gr.activation)
        probs.append(prob)

        game_rows.append({
            "game_id": gid,
            "date": date_str,
            "end_time": end_time,
            "opponent": meta.get("opponent", "unknown"),
            "url": meta.get("url", f"https://www.chess.com/game/live/{gid.replace('chesscom_', '')}"),
            "time_class": meta.get("time_class", "unknown"),
            "rating": rating_val,
            "acpl": metrics.get("acpl"),
            "top1_match": metrics.get("top1_match"),
            "blunder_rate": metrics.get("blunder_rate"),
            "probability": prob,
        })

    game_rows.sort(key=lambda r: r.get("end_time", 0), reverse=True)

    overall = int(report.activation)
    if len(probs) > 1:
        se = float(np.std(probs, ddof=1) / math.sqrt(len(probs)))
        ci_low = max(0, int(round(overall - 1.96 * se)))
        ci_high = min(100, int(round(overall + 1.96 * se)))
    else:
        ci_low = max(0, overall - 10)
        ci_high = min(100, overall + 10)

    result: Dict[str, Any] = {
        "username": clean_user,
        "suspicion": overall,
        "verdict": verdict_for_score(overall),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "games_requested": games_limit,
        "games_scored": len(game_rows),
        "avg_rating": round(sum(ratings) / len(ratings)) if ratings else "-",
        "flagged_games": len([p for p in probs if p >= 70]),
        "avg_acpl": round(sum(acpls) / len(acpls), 1) if acpls else None,
        "avg_top1": round(sum(top1s) / len(top1s), 1) if top1s else None,
        "avg_blunder_rate": round(sum(blunders) / len(blunders), 1) if blunders else None,
        "trends": calculate_trends(game_rows),
        "nodes_used": nodes,
        "threads_used": threads,
        "time_control": tc_filter or "all",
        "games": game_rows,
    }

    result["ai_commentary"] = generate_groq_commentary(result, conf)
    save_cached_report(cache_key, result)
    return result


def generate_groq_commentary(result: Dict[str, Any], conf: ConfigWrapper) -> Optional[str]:
    """Generate a plain-English report summary using Groq API if GROQ_API_KEY is configured."""
    groq_conf = conf.get("groq", {})
    if isinstance(groq_conf, ConfigWrapper):
        groq_conf = groq_conf.asdict()
    api_key = os.environ.get("GROQ_API_KEY", "").strip() or str(groq_conf.get("api_key", "")).strip()
    if not api_key:
        return None

    model = os.environ.get("GROQ_MODEL", "").strip() or str(groq_conf.get("model", "")).strip() or "openai/gpt-oss-20b"
    trends = result.get("trends") or {}
    prompt = (
        f"Summarize this Chess.com fair-play analysis report for @{result.get('username')} in 3 to 4 clear, "
        f"natural sentences in plain English for a regular chess player. "
        f"STRICT FORMATTING RULES: Do NOT use Markdown (** or *), bullet points, headings, emojis, "
        f"em dashes, or en dashes. Write clean plain-text sentences only. "
        f"Explain what the suspicion score, ACPL, Top-1 match %, and blunder rate mean simply, "
        f"and note that statistical suspicion is not proof of cheating.\n\n"
        f"Suspicion: {result.get('suspicion')}% ({result.get('verdict')})\n"
        f"95% Confidence Interval: {result.get('ci_low')}% to {result.get('ci_high')}%\n"
        f"Games Analyzed: {result.get('games_scored')} (Avg Rating: {result.get('avg_rating')})\n"
        f"Flagged Games (>=70%): {result.get('flagged_games')}\n"
        f"Average Centipawn Loss (ACPL): {result.get('avg_acpl')}\n"
        f"Top-1 Engine Move Match: {result.get('avg_top1')}%\n"
        f"Blunder Rate: {result.get('avg_blunder_rate')}%\n"
        f"Recent Trends (L10/L30/L90): {trends.get('L10')}/{trends.get('L30')}/{trends.get('L90')}"
    )

    try:
        resp = _groq_session.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a chess fair-play analyst. Write concise, easy-to-understand plain-text "
                            "paragraphs without any Markdown formatting, bullet points, em dashes, en dashes, or emojis."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.35,
                "max_tokens": 1200,
            },
            timeout=(3, 8),
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if choices:
            text = (choices[0].get("message") or {}).get("content", "").strip()
            if text:
                # Strip markdown bold/italic, em/en dashes, and emojis
                text = text.replace("**", "").replace("*", "")
                text = text.replace("—", ", ").replace("–", " - ")
                text = _EMOJI_RE.sub("", text)
                text = re.sub(r"\s{2,}", " ", text).strip()
                logger.info("Groq commentary generated (%d chars)", len(text))
                return text
            return None
    except Exception as exc:
        logger.warning("Groq commentary generation failed: %s", exc)
    return None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
TEST_ACCOUNTS = {
    "clean": [
        {"username": "adelson_jr", "desc": "Verified clean player", "rating": "1400+"},
        {"username": "013akashdeep", "desc": "Verified clean player", "rating": "1200+"},
        {"username": "1mposs1bl", "desc": "Verified clean player", "rating": "1500+"},
        {"username": "07sarthak", "desc": "Verified clean player", "rating": "1300+"},
        {"username": "abezoth", "desc": "Verified clean player", "rating": "1400+"},
    ],
    "banned": [
        {"username": "whychessmakemoney", "desc": "Fair play banned account", "rating": "Banned"},
        {"username": "pinergets", "desc": "Fair play banned account", "rating": "Banned"},
        {"username": "silverbullet000", "desc": "Fair play banned account", "rating": "Banned"},
        {"username": "dibrovnik66", "desc": "Fair play banned account", "rating": "Banned"},
        {"username": "vabhishek70", "desc": "Fair play banned account", "rating": "Banned"},
    ],
}


@app.route("/")
def index():
    conf = load_config()
    sf_conf = conf.get("stockfish", {})

    default_nodes = int(sf_conf.get("nodes", DEFAULT_NODES)) if sf_conf else DEFAULT_NODES
    default_nodes = max(MIN_NODES, min(MAX_NODES, default_nodes))

    return render_template(
        "index.html",
        min_games=MIN_GAMES,
        max_games=DEFAULT_MAX_GAMES,
        default_games=DEFAULT_GAMES,
        min_nodes=MIN_NODES,
        max_nodes=MAX_NODES,
        default_nodes=default_nodes,
        min_threads=MIN_THREADS,
        max_threads=MAX_THREADS,
        default_threads=DEFAULT_THREADS,
        default_time_control=DEFAULT_TIME_CONTROL,
        test_accounts=TEST_ACCOUNTS,
        cached_games=count_cached_games(),
    )


@app.route("/api/player-games")
def player_games():
    username = str(request.args.get("username", "")).strip().lstrip("@").lower()
    tc_filter = str(request.args.get("time_control", "all")).strip().lower()
    if tc_filter in ("", "all"):
        tc_filter = ""
    if not username:
        return jsonify({"error": "Username is required."}), 400

    conf = load_config()
    chesscom_conf = conf.get("chesscom", {})
    if isinstance(chesscom_conf, ConfigWrapper):
        chesscom_conf = chesscom_conf.asdict()
    now = datetime.now()
    start_date = chesscom_conf.get("start_date", "") or f"{now.year - 1}/{now.month:02d}"
    end_date = chesscom_conf.get("end_date", "") or f"{now.year}/{now.month:02d}"

    with _get_sync_lock(username):
        sync_player_games(username, start_date, end_date)

    analysis_conf = conf.get("analysis", {})
    min_ply = int(analysis_conf.get("min_ply", 18)) if analysis_conf else 18
    max_ply = int(analysis_conf.get("max_ply", 144)) if analysis_conf else 144
    total_games, eligible = query_player_game_counts(username, tc_filter, min_ply, max_ply)
    if total_games == 0:
        if tc_filter and query_player_game_counts(username, "", min_ply, max_ply)[0] > 0:
            return jsonify({"error": f"No {tc_filter} games found for @{username}."}), 404
        return jsonify({"error": f"No games found for @{username}."}), 404

    return jsonify({
        "username": username,
        "total_games": total_games,
        "eligible_games": eligible,
        "min_ply": min_ply,
        "max_ply": max_ply,
        "optimal_moves": "20–60 moves (18–144 ply)",
        "optimal_games": min(DEFAULT_GAMES, eligible) if eligible else DEFAULT_GAMES,
    })


@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": _fair_play_model is not None,
        "cached_games": count_cached_games(),
    })


def _parse_params(source: Dict[str, Any]) -> Tuple[str, int, int, int, str, bool]:
    username = str(source.get("username", "")).strip()
    raw_games = source.get("games", DEFAULT_GAMES)
    try:
        games = int(raw_games)
    except (TypeError, ValueError):
        raise ValueError(
            "Invalid number of games selected. Enter a whole number (optimal: 30–50 games of 20–60 moves)."
        )
    if games < MIN_GAMES or games > HARD_MAX_GAMES:
        raise ValueError(
            f"Invalid number of games ({games}). Choose between {MIN_GAMES} and {HARD_MAX_GAMES} games "
            f"(optimal: 30–50 games of 20–60 moves)."
        )

    try:
        nodes = int(source.get("nodes", DEFAULT_NODES))
    except (TypeError, ValueError):
        nodes = DEFAULT_NODES
    nodes = max(MIN_NODES, min(MAX_NODES, nodes))

    try:
        threads = int(source.get("threads", DEFAULT_THREADS))
    except (TypeError, ValueError):
        threads = DEFAULT_THREADS
    threads = max(MIN_THREADS, min(MAX_THREADS, threads))

    time_control = str(source.get("time_control", DEFAULT_TIME_CONTROL)).strip().lower()
    reanalyze_raw = str(source.get("reanalyze", "false")).strip().lower()
    reanalyze = reanalyze_raw in ("1", "true", "yes", "on")
    return username, games, nodes, threads, time_control, reanalyze


@app.route("/api/analyze/stream")
def analyze_stream():
    try:
        username, games, nodes, threads, time_control, reanalyze = _parse_params(request.args)
    except ValueError as exc:
        def err_gen():
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"
        return Response(err_gen(), mimetype="text/event-stream")

    def generate():
        import queue

        q: queue.Queue = queue.Queue()

        def emit(payload: Dict[str, Any]) -> None:
            q.put(payload)

        def worker() -> None:
            try:
                with get_user_lock(username):
                    res = run_analysis(
                        username=username,
                        games_limit=games,
                        nodes=nodes,
                        threads=threads,
                        time_control=time_control,
                        reanalyze=reanalyze,
                        emit=emit,
                    )
                q.put({"type": "done", "result": res})
            except Exception as exc:
                logger.exception("Analysis stream failed")
                q.put({"type": "error", "error": str(exc)})
            finally:
                q.put(None)

        t = threading.Thread(target=worker, daemon=True)
        t.start()

        while True:
            item = q.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/api/analyze", methods=["POST"])
def analyze_post():
    body = request.get_json(silent=True) or {}
    try:
        username, games, nodes, threads, time_control, reanalyze = _parse_params(body)
        with get_user_lock(username):
            res = run_analysis(
                username=username,
                games_limit=games,
                nodes=nodes,
                threads=threads,
                time_control=time_control,
                reanalyze=reanalyze,
            )
        return jsonify(res)
    except Exception as exc:
        logger.exception("Analysis POST failed")
        return jsonify({"error": str(exc)}), 400


def _prewarm_backend() -> None:
    try:
        init_cache_db()
    except Exception as exc:
        logger.warning("Could not initialize SQLite DB: %s", exc)
    try:
        get_model()
    except Exception as exc:
        logger.warning("Could not preload neural network model: %s", exc)
    try:
        conf = load_config()
        sf_conf = conf.get("stockfish", {})
        sf_update = bool(sf_conf.get("update", False)) if sf_conf else False
        cmd = stockfish_command(sf_update)
        eng = _sf_pool.acquire(cmd, 1, 128)
        _sf_pool.release(eng, 1, 128)
        logger.info("Pre-warmed Stockfish worker pool.")
    except Exception as exc:
        logger.warning("Could not pre-warm Stockfish pool: %s", exc)


if __name__ == "__main__":
    # Preload DB, neural network model, and warm Stockfish worker on startup
    _prewarm_backend()

    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
