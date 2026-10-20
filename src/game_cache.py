"""Persistent game analysis cache using SQLite.

Caches extracted engine features per (game_url, color, depth) so Stockfish
never re-analyzes a game that has already been evaluated.
"""
import json
import os
import sqlite3
import threading

import config

CACHE_DB_PATH = os.path.join(config.BASE_DIR, "data", "game_cache.sqlite")
_local = threading.local()


def _get_connection():
    if not hasattr(_local, "conn") or _local.conn is None:
        os.makedirs(os.path.dirname(CACHE_DB_PATH), exist_ok=True)
        _local.conn = sqlite3.connect(CACHE_DB_PATH, timeout=30.0)
        with _local.conn:
            _local.conn.execute("""
                CREATE TABLE IF NOT EXISTS game_feature_cache (
                    game_url TEXT NOT NULL,
                    color INTEGER NOT NULL,
                    depth INTEGER NOT NULL,
                    feats_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (game_url, color, depth)
                )
            """)
            _local.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_cache_lookup
                ON game_feature_cache (game_url, color, depth)
            """)
    return _local.conn


def get_cached_features(game_url: str, color: int, depth: int):
    """Retrieve cached features dict, or None if not cached."""
    if not game_url:
        return None
    try:
        conn = _get_connection()
        cur = conn.cursor()
        cur.execute(
            "SELECT feats_json FROM game_feature_cache WHERE game_url = ? AND color = ? AND depth = ?",
            (game_url, int(color), int(depth)),
        )
        row = cur.fetchone()
        if row:
            return json.loads(row[0])
    except Exception:
        pass
    return None


def set_cached_features(game_url: str, color: int, depth: int, feats: dict):
    """Save extracted features dict to persistent SQLite cache."""
    if not game_url or not feats:
        return
    try:
        conn = _get_connection()
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO game_feature_cache (game_url, color, depth, feats_json)
                VALUES (?, ?, ?, ?)
                """,
                (game_url, int(color), int(depth), json.dumps(feats)),
            )
    except Exception:
        pass


def count_cached_games():
    """Returns the total number of cached game analyses."""
    try:
        conn = _get_connection()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM game_feature_cache")
        return cur.fetchone()[0]
    except Exception:
        return 0
