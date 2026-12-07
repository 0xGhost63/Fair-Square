"""Loads the trained model and produces a calibrated suspicion & engine-use report for a chess.com player."""
import concurrent.futures
import math
import os
import time

import joblib
import numpy as np
import pandas as pd

import config
from src import chesscom, game_cache
from src.features import ENGINE_FEATURE_NAMES, expected_human_acpl, expected_human_top1, extract_single_side_engine_features

_bundle = None


def load_bundle(path=None):
    global _bundle
    path = path or config.MODEL_PATH
    if _bundle is None and os.path.exists(path):
        _bundle = joblib.load(path)
    return _bundle


def verdict(score, threshold=None, bayes_prob=None):
    th = threshold if threshold is not None else 50.0
    low_cut = max(25.0, th * 0.6)
    if bayes_prob is not None and bayes_prob >= 85.0 and score >= th:
        return "Elevated anomaly (statistical suspicion indicator, not proof)"
    if score >= th:
        return "Elevated anomaly (statistical suspicion indicator, not proof)"
    if score < low_cut:
        return "Low suspicion (consistent with clean play)"
    return "Moderate variation (inconclusive indicator)"


def _analyze_game_worker(args):
    g, username, features, engine_depth, train_elo = args
    try:
        from src.engine import Analyzer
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
            "color": color,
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
        raise RuntimeError("Model file not found. Run: python src/train.py")

    features = bundle["features"]
    engine_depth = int(depth) if depth is not None else config.ENGINE_DEPTH

    results = []
    yield {"type": "step", "step": 1, "text": "Connected to Chess.com Public API..."}
    yield {"type": "step", "step": 2, "text": "Streaming recent rated PGN archives..."}

    cached_raw = []
    uncached_tasks = []
    for g in chesscom.stream_usable_games(username):
        color, rating, opponent = chesscom.side_of(g, username)
        train_elo = min(config.MAX_ELO, max(1000, int(1.05 * rating + 100)))
        url = g.get("url", "")

        cached_f = game_cache.get_cached_features(url, color, engine_depth)
        if cached_f is not None:
            cached_raw.append({
                "feats": cached_f,
                "url": url,
                "color": color,
                "opponent": opponent,
                "rating": rating,
                "time_class": g.get("time_class", ""),
                "date": time.strftime("%Y-%m-%d", time.gmtime(g.get("end_time", 0))),
                "cached": True,
            })
        else:
            uncached_tasks.append((g, username, features, engine_depth, train_elo))

        if len(cached_raw) + len(uncached_tasks) >= n_games:
            break

    total_usable = len(cached_raw) + len(uncached_tasks)
    if total_usable == 0:
        raise ValueError("No usable games found for this player.")

    yield {
        "type": "step",
        "step": 3,
        "text": f"Evaluating {total_usable} games with Stockfish (Depth {engine_depth})...",
    }

    def _process_item(raw):
        feats = dict(raw["feats"])
        elo_val = float(feats.get("elo", raw.get("rating", 1500.0)))
        if "elo_expected_top1" not in feats:
            exp_t1 = expected_human_top1(elo_val)
            exp_ac = expected_human_acpl(elo_val)
            feats["elo_expected_top1"] = exp_t1
            feats["top1_excess_over_elo"] = float(feats.get("top1_match", exp_t1)) - exp_t1
            feats["acpl_ratio_to_elo"] = float(feats.get("acpl", exp_ac)) / max(exp_ac, 1.0)

        x_dict = {f: feats.get(f, 0.0) for f in features}
        x = pd.DataFrame([x_dict], columns=features)
        prob = float(bundle["model"].predict_proba(x)[0, 1])

        est_pct = float(feats.get("est_engine_pct", prob * 100.0))
        calibrated_pct = round(0.55 * (prob * 100.0) + 0.45 * est_pct, 1)

        # Dampen false positives on noisy / high-blunder / very low-Elo play
        acpl_val = float(feats.get("acpl", 0.0))
        blunder_val = float(feats.get("blunder_rate", 0.0))
        if raw.get("rating", 1500) < 800 or acpl_val > 90.0 or blunder_val > 0.25:
            calibrated_pct = round(calibrated_pct * 0.25, 1)

        res = {
            "url": raw["url"],
            "opponent": raw["opponent"],
            "rating": raw["rating"],
            "time_class": raw["time_class"],
            "date": raw["date"],
            "probability": calibrated_pct,
            "engine_use_pct": round(est_pct, 1),
            "cached": raw.get("cached", False),
        }
        if "acpl" in feats:
            res["acpl"] = round(feats["acpl"], 1)
        if "top1_match" in feats:
            res["top1_match"] = round(feats["top1_match"] * 100, 1)
        if "non_trivial_top3_match" in feats:
            res["top3_match"] = round(feats["non_trivial_top3_match"] * 100, 1)
        if "blunder_rate" in feats:
            res["blunder_rate"] = round(feats["blunder_rate"] * 100, 1)
        return res

    for raw in cached_raw:
        results.append(_process_item(raw))
        yield {
            "type": "progress",
            "current": len(results),
            "total": n_games,
            "opponent": raw["opponent"],
            "cached": True,
            "step": 3 if len(results) < n_games else 4,
        }

    if uncached_tasks:
        n_workers = min(4, len(uncached_tasks))
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
            future_to_task = {
                executor.submit(_analyze_game_worker, task): task
                for task in uncached_tasks
            }
            for fut in concurrent.futures.as_completed(future_to_task):
                raw = fut.result()
                if raw is None:
                    continue
                game_cache.set_cached_features(raw["url"], raw["color"], engine_depth, raw["feats"])
                results.append(_process_item(raw))
                yield {
                    "type": "progress",
                    "current": len(results),
                    "total": n_games,
                    "opponent": raw["opponent"],
                    "cached": False,
                    "step": 3 if len(results) < n_games else 4,
                }

    if not results:
        raise ValueError("No usable games found for this player.")

    yield {"type": "step", "step": 4, "text": "Aggregating Player Suspicion Metrics..."}

    avg_rating = int(np.mean([r["rating"] for r in results]))
    if avg_rating > config.MAX_ELO:
        raise ValueError(f"Average rating {avg_rating} is above the supported limit of {config.MAX_ELO}.")

    probs = np.array([r["probability"] for r in results])
    score = float(0.5 * probs.mean() + 0.5 * np.percentile(probs, 85)) if len(probs) >= 3 else float(probs.mean())
    margin = 1.96 * probs.std(ddof=1) / math.sqrt(len(probs)) if len(probs) > 1 else 25.0

    avg_acpl = round(float(np.mean([r["acpl"] for r in results if "acpl" in r])), 1) if any("acpl" in r for r in results) else None
    avg_top1 = round(float(np.mean([r["top1_match"] for r in results if "top1_match" in r])), 1) if any("top1_match" in r for r in results) else None
    avg_blunder = round(float(np.mean([r["blunder_rate"] for r in results if "blunder_rate" in r])), 1) if any("blunder_rate" in r for r in results) else None

    # Damped sequential log-likelihood aggregation (prevents runaway 99.9% on clean multi-game runs)
    pi_0 = 0.02
    log_prior_odds = math.log(pi_0 / (1.0 - pi_0))
    llr_sum = 0.0
    for p_val in probs:
        p_c = max(0.05, min(0.95, float(p_val) / 100.0))
        llr_sum += 0.35 * math.log(p_c / (1.0 - p_c))

    post_log_odds = max(-15.0, min(15.0, log_prior_odds + llr_sum))
    bayes_confidence = round(100.0 / (1.0 + math.exp(-post_log_odds)), 1)
    th_val = bundle.get("threshold_1pct", 0.50) * 100.0 if bundle else 50.0

    result_data = {
        "username": username,
        "games_requested": n_games,
        "games_scored": len(results),
        "avg_rating": avg_rating,
        "suspicion": round(score, 1),
        "bayes_confidence": bayes_confidence,
        "ci_low": round(max(0, score - margin), 1),
        "ci_high": round(min(100, score + margin), 1),
        "verdict": verdict(score, threshold=th_val, bayes_prob=bayes_confidence),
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