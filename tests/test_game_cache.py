"""Tests for SQLite-based game analysis cache."""
import pytest
from src import game_cache


def test_game_cache_put_and_get():
    test_url = "https://www.chess.com/game/live/99999999999"
    feats = {"acpl": 32.5, "top1_match": 60.0, "blunder_rate": 2.0}
    
    # Store
    game_cache.set_cached_features(test_url, color=1, depth=10, feats=feats)
    
    # Retrieve match
    cached = game_cache.get_cached_features(test_url, color=1, depth=10)
    assert cached is not None
    assert cached["acpl"] == 32.5
    assert cached["top1_match"] == 60.0
    
    # Check cache miss on different depth or color
    assert game_cache.get_cached_features(test_url, color=0, depth=10) is None
    assert game_cache.get_cached_features(test_url, color=1, depth=12) is None
    assert game_cache.get_cached_features("https://www.chess.com/game/live/000000", color=1, depth=10) is None


def test_count_cached_games():
    count = game_cache.count_cached_games()
    assert isinstance(count, int)
    assert count >= 0
