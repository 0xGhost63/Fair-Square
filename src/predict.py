"""Loads the trained model and produces a suspicion report for a chess.com player."""
import concurrent.futures
import math
import os
import time

import joblib
import numpy as np
import pandas as pd

import config
from src import chesscom
from src.features import ENGINE_FEATURE_NAMES, extract_single_side_engine_features

_bundle = None


def load_bundle(path=None):
    global _bundle
    path = path or config.MODEL_PATH
    if _bundle is None and os.path.exists(path):
        _bundle = joblib.load(path)
    return _bundle


def verdict(score, threshold=None):
    """Calibrated against validation 1% FPR threshold.
    Serves strictly as a statistical anomaly indicator, not conclusive proof.
    """
    th = threshold if threshold is not None else 50.0
    low_cut = max(25.0, th * 0.6)
    if score < low_cut:
        return "Low suspicion (consistent with clean play)"
    if score < th:
        return "Moderate variation (inconclusive indicator)"
    return "Elevated anomaly (statistical suspicion indicator, not proof)"


# ---------------------------------------------------------------------------
# Top-level worker — must be at module level so ProcessPoolExecutor can pickle it
# ---------------------------------------------------------------------------

def _analyze_game_worker(args):
    """Extract engine features for one game in a subprocess.
    Returns a result dict (without probability) or None if the game is unusable.
    """
    g, username, features, engine_depth, train_elo = args
    try:
        import chess
        from src.engine import Analyzer
        from src.features import ENGINE_FEATURE_NAMES, extract_single_side_engine_features
        from src import chesscom as _cc

        color, rating, opponent = _cc.side_of(g, username)
        game = _cc.parse_pgn(g["pgn"])
        if not game:
            return None

        analyzer = Analyzer(depth=engine_depth)
        try:
            feats = extract_single_side_engine_features(game, color, train_elo, analyzer)
        finally:
            analyzer.close()

        if feats is None:
            return None

        return {
            "feats": feats,
            "url": g.get("url", ""),
            "opponent": opponent,
            "rating": rating,
            "time_class": g.get("time_class", ""),
            "date": time.strftime("%Y-%m-%d", time.gmtime(g.get("end_time", 0))),
        }
    except Exception:
        return None


def analyze_player_stream(username, n_games, depth=None):
    bundle = load_bundle()
    if bundle is None:
        raise RuntimeError("Model file not found. Train the model first (see guide.md).")

    features = bundle["features"]
    engine_depth = int(depth) if depth is not None else config.ENGINE_DEPTH
    n_workers = min(4, n_games)  # up to 4 parallel Stockfish processes

    results = []
    yield {"type": "step", "step": 1, "text": "Connected to Chess.com Public API..."}
    yield {"type": "step", "step": 2, "text": "Streaming recent rated PGN archives..."}

    # ── Step 1: collect all target games from Chess.com (fast, network-bound) ──
    game_tasks = []
    for g in chesscom.stream_usable_games(username):
        color, rating, opponent = chesscom.side_of(g, username)
        train_elo = min(config.MAX_ELO, max(1000, int(1.05 * rating + 100)))
        game_tasks.append((g, username, features, engine_depth, train_elo))
        if len(game_tasks) >= n_games:
            break

    if not game_tasks:
        raise ValueError("No usable games found for this player.")

    yield {
        "type": "step", "step": 3,
        "text": f"Evaluating {len(game_tasks)} games with Stockfish (Depth {engine_depth}, {n_workers} workers)...",
    }

    # ── Step 2: analyse games in parallel — each worker owns its Stockfish ──
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
        future_to_task = {
            executor.submit(_analyze_game_worker, task): task
            for task in game_tasks
        }

        for fut in concurrent.futures.as_completed(future_to_task):
            raw = fut.result()
            if raw is None:
                continue

            feats = raw["feats"]
            x = pd.DataFrame([[feats[f] for f in features]], columns=features)
            prob = float(bundle["model"].predict_proba(x)[0, 1])

            res = {
                "url":        raw["url"],
                "opponent":   raw["opponent"],
                "rating":     raw["rating"],
                "time_class": raw["time_class"],
                "date":       raw["date"],
                "probability": round(prob * 100, 1),
            }
            if "acpl" in feats:
                res["acpl"] = round(feats["acpl"], 1)
            if "top1_match" in feats:
                res["top1_match"] = round(feats["top1_match"] * 100, 1)
            if "non_trivial_top3_match" in feats:
                res["top3_match"] = round(feats["non_trivial_top3_match"] * 100, 1)
            if "blunder_rate" in feats:
                res["blunder_rate"] = round(feats["blunder_rate"] * 100, 1)

            results.append(res)

            yield {
                "type": "progress",
                "current": len(results),
                "total": n_games,
                "opponent": raw["opponent"],
                "step": 3 if len(results) < n_games else 4,
            }

    if not results:
        raise ValueError("No usable games found for this player.")

    yield {"type": "step", "step": 4, "text": "Aggregating Player Suspicion Metrics..."}

    avg_rating = int(np.mean([r["rating"] for r in results]))
    if avg_rating > config.MAX_ELO:
        raise ValueError(f"Average rating {avg_rating} is above the supported limit of {config.MAX_ELO}.")

    probs = np.array([r["probability"] for r in results])

    # Outlier-aware aggregation: catches partial/hybrid cheaters without diluting single cheated games
    if len(probs) >= 3:
        score = float(0.5 * probs.mean() + 0.5 * np.percentile(probs, 85))
    else:
        score = float(probs.mean())

    margin = 1.96 * probs.std(ddof=1) / math.sqrt(len(probs)) if len(probs) > 1 else 50.0

    avg_acpl = round(float(np.mean([r["acpl"] for r in results if "acpl" in r])), 1) if any("acpl" in r for r in results) else None
    avg_top1 = round(float(np.mean([r["top1_match"] for r in results if "top1_match" in r])), 1) if any("top1_match" in r for r in results) else None
    avg_blunder = round(float(np.mean([r["blunder_rate"] for r in results if "blunder_rate" in r])), 1) if any("blunder_rate" in r for r in results) else None

    result_data = {
        "username": username,
        "games_requested": n_games,
        "games_scored": len(results),
        "avg_rating": avg_rating,
        "suspicion": round(score, 1),
        "ci_low": round(max(0, score - margin), 1),
        "ci_high": round(min(100, score + margin), 1),
        "verdict": verdict(score, threshold=bundle.get("threshold_1pct", 0.50) * 100.0 if bundle else 50.0),
        "flagged_games": int((probs >= 50).sum()),
        "avg_acpl": avg_acpl,
        "avg_top1": avg_top1,
        "avg_blunder_rate": avg_blunder,
        "has_engine": True,
        "engine_depth": engine_depth,
        "games": results,
    }
    yield {"type": "done", "result": result_data}


def analyze_player(username, n_games, depth=None):
    final_res = None
    for item in analyze_player_stream(username, n_games, depth=depth):
        if item.get("type") == "done":
            final_res = item["result"]
    if final_res is None:
        raise RuntimeError("Analysis terminated without result.")
    return final_res
