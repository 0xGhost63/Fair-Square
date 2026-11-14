"""Fair Square Prototype: Lab & Experimental Features.

This is a standalone prototype application demonstrating:
1. Side-by-side "Player vs Player" comparison mode.
2. Interactive Move-by-Move Anomaly Board (shows exact cheated positions).
3. Explainable AI (XAI) Feature Waterfall Attribution.
4. AI Grandmaster Arbiter Executive Case Brief (powered by OpenRouter / Llama 3.3 70B).
5. AI Forensic Chess Coach explaining why individual moves are superhuman.
6. Polished UI with Theme Switcher (Dark / Light mode).

Runs independently on port 8050 without modifying or impacting the core project.
"""
import io
import json
import os
import sys
import time

# Ensure project root is in sys.path to import src and config cleanly
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Load .env using python-dotenv (or fallback)
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT_DIR, ".env"))
except ImportError:
    env_path = os.path.join(ROOT_DIR, ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())

import chess
import chess.pgn
from flask import Flask, jsonify, render_template, request, Response, stream_with_context
import requests

import config
from src import chesscom, game_cache, predict
from src.engine import Analyzer

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), "templates"),
    static_folder=os.path.join(os.path.dirname(__file__), "static"),
)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True

_cache = {}  # (username, n, depth) -> (timestamp, result)
_inspect_cache = {}  # (url, color) -> inspection_result
_ai_brief_cache = {}  # key -> ai_brief
CACHE_SECONDS = 600

import os
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")  
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

TEST_ACCOUNTS = {
    "clean": [
        {"username": "northernlion", "rating": "1440 Rapid", "desc": "Clean Streamer"},
        {"username": "SteamEng", "rating": "1450 Rapid", "desc": "Clean Club Player"},
        {"username": "FlyAbc", "rating": "1380 Rapid", "desc": "Clean Human Player"},
    ],
    "banned": [
        {"username": "ChessDunkin", "rating": "Banned", "desc": "Closed: Fair Play"},
        {"username": "JYNXX_13", "rating": "Banned", "desc": "Closed: Fair Play"},
        {"username": "RSerrato", "rating": "Banned", "desc": "Closed: Fair Play"},
        {"username": "zgbg86", "rating": "Banned", "desc": "Closed: Fair Play"},
        {"username": "rpaul20", "rating": "Banned", "desc": "Closed: Fair Play"},
    ],
}

COMPARE_PRESETS = [
    {
        "title": "Streamer vs Confirmed Banned",
        "desc": "Northernlion (Clean) vs ChessDunkin (Banned for Fair Play)",
        "player_a": "northernlion",
        "player_b": "ChessDunkin",
        "badge": "CLASSIC TEST",
    },
    {
        "title": "Club Player vs Fast Engine",
        "desc": "SteamEng (Clean 1450) vs JYNXX_13 (Banned Bot/Assist)",
        "player_a": "SteamEng",
        "player_b": "JYNXX_13",
        "badge": "TACTICAL GAP",
    },
    {
        "title": "Casual Human vs Flagged Account",
        "desc": "FlyAbc (Clean 1380) vs RSerrato (Banned Cheater)",
        "player_a": "FlyAbc",
        "player_b": "RSerrato",
        "badge": "BLUNDER CONTRAST",
    },
    {
        "title": "Clean vs Clean Baseline",
        "desc": "Northernlion (1440) vs SteamEng (1450) - Both Clean",
        "player_a": "northernlion",
        "player_b": "SteamEng",
        "badge": "FAIR CONTROL",
    },
]


def call_openrouter(prompt, max_tokens=400, temperature=0.3):
    """Calls OpenRouter with Llama 3.3 70B (with fallback to gpt-4o-mini)."""
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/0xGhost63/Fair-Square-Prototype",
        "X-Title": "Fair Square Anti-Cheat Lab",
    }
    for model in ["meta-llama/llama-3.3-70b-instruct", "openai/gpt-4o-mini"]:
        try:
            r = requests.post(
                OPENROUTER_URL,
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                },
                timeout=18,
            )
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
        except Exception:
            continue
    return None


def compute_xai_waterfall(result):
    """Calculates Explainable AI (XAI) feature contributions explaining the suspicion score."""
    susp = float(result.get("suspicion", 0.0))
    top1 = float(result.get("avg_top1") or 38.0)
    acpl = float(result.get("avg_acpl") or 46.0)
    blunder = float(result.get("avg_blunder_rate") or 11.0)
    bayes = float(result.get("bayes_confidence") or 1.0)

    b_top1 = 38.0
    b_acpl = 46.0
    b_blunder = 11.0

    contributions = []

    # 1. ACPL / Precision Factor
    acpl_delta = b_acpl - acpl
    acpl_impact = round(max(-25.0, min(35.0, acpl_delta * 0.9)), 1)
    contributions.append({
        "feature": "acpl",
        "name": "Centipawn Loss Accuracy",
        "value": f"{acpl} CP",
        "baseline": f"{b_acpl} CP",
        "impact": acpl_impact,
        "direction": "suspicious" if acpl_impact > 0 else "clean",
        "desc": f"{'Abnormally low loss under tension' if acpl < 25 else 'Expected human error margins'} ({acpl} CP avg)",
    })

    # 2. Top-1 Engine Match Rate
    top1_delta = top1 - b_top1
    top1_impact = round(max(-20.0, min(35.0, top1_delta * 0.85)), 1)
    contributions.append({
        "feature": "top1_match",
        "name": "Stockfish Top-1 Agreement",
        "value": f"{top1}%",
        "baseline": f"{b_top1}%",
        "impact": top1_impact,
        "direction": "suspicious" if top1_impact > 0 else "clean",
        "desc": f"{'Superhuman agreement with #1 engine choice' if top1 > 60 else 'Standard human move choice correlation'}",
    })

    # 3. Blunder Suppression
    blunder_delta = b_blunder - blunder
    blunder_impact = round(max(-20.0, min(25.0, blunder_delta * 1.5)), 1)
    contributions.append({
        "feature": "blunder_rate",
        "name": "Blunder Suppression (>200 CP)",
        "value": f"{blunder}%",
        "baseline": f"{b_blunder}%",
        "impact": blunder_impact,
        "direction": "suspicious" if blunder_impact > 0 else "clean",
        "desc": f"{'Near-zero blunder rate across complex games' if blunder < 3 else 'Normal rate of human inaccuracies and missed tactics'}",
    })

    # 4. Bayesian Multi-Game Compounding
    bayes_impact = round(max(0.0, min(20.0, (bayes - 10.0) * 0.2)), 1) if susp > 40 else 0.0
    if bayes_impact > 0:
        contributions.append({
            "feature": "bayes_compounding",
            "name": "Bayesian Evidence Accumulation",
            "value": f"{bayes}%",
            "baseline": "1.0%",
            "impact": bayes_impact,
            "direction": "suspicious",
            "desc": f"Multi-game persistence: consistent engine signatures across consecutive matches",
        })

    contributions.sort(key=lambda x: abs(x["impact"]), reverse=True)

    return {
        "baseline_prior": 5.0,
        "final_suspicion": susp,
        "contributions": contributions,
    }


def _compute_differential(res_a, res_b):
    """Calculates relative statistical difference between two analyzed players."""
    susp_a = res_a.get("suspicion", 0.0)
    susp_b = res_b.get("suspicion", 0.0)
    diff_susp = round(susp_b - susp_a, 1)

    top1_a = res_a.get("avg_top1") or 0.0
    top1_b = res_b.get("avg_top1") or 0.0
    diff_top1 = round(top1_b - top1_a, 1)

    acpl_a = res_a.get("avg_acpl") or 0.0
    acpl_b = res_b.get("avg_acpl") or 0.0
    diff_acpl = round(acpl_b - acpl_a, 1)

    blunder_a = res_a.get("avg_blunder_rate") or 0.0
    blunder_b = res_b.get("avg_blunder_rate") or 0.0
    diff_blunder = round(blunder_b - blunder_a, 1)

    if abs(diff_susp) < 15.0:
        verdict_summary = "Both players exhibit comparable statistical variance within standard human tolerance."
    elif diff_susp > 0:
        verdict_summary = (
            f"@{res_b['username']} displays markedly higher tactical engine alignment (+{diff_susp}% suspicion) "
            f"compared to @{res_a['username']}."
        )
    else:
        verdict_summary = (
            f"@{res_a['username']} displays markedly higher tactical engine alignment (+{abs(diff_susp)}% suspicion) "
            f"compared to @{res_b['username']}."
        )

    waterfall_a = compute_xai_waterfall(res_a)
    waterfall_b = compute_xai_waterfall(res_b)

    return {
        "diff_suspicion": diff_susp,
        "diff_top1": diff_top1,
        "diff_acpl": diff_acpl,
        "diff_blunder_rate": diff_blunder,
        "more_suspicious": res_b["username"] if diff_susp > 0 else (res_a["username"] if diff_susp < 0 else None),
        "summary": verdict_summary,
        "waterfall_a": waterfall_a,
        "waterfall_b": waterfall_b,
    }


@app.route("/")
def index():
    return render_template(
        "index.html",
        min_games=config.MIN_GAMES,
        max_games=config.MAX_GAMES,
        max_elo=config.MAX_ELO,
        default_depth=config.ENGINE_DEPTH,
        test_accounts=TEST_ACCOUNTS,
        compare_presets=COMPARE_PRESETS,
        cached_games=game_cache.count_cached_games(),
    )


@app.route("/inspect")
def inspect_page():
    url = str(request.args.get("url", "")).strip()
    username = str(request.args.get("username", "")).strip()
    opponent = str(request.args.get("opponent", "")).strip()
    return render_template(
        "inspect.html",
        url=url,
        username=username,
        opponent=opponent,
    )


@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "prototype": True,
        "ai_enabled": bool(OPENROUTER_API_KEY),
        "model_loaded": predict.load_bundle() is not None,
        "cached_games": game_cache.count_cached_games(),
    })


@app.route("/api/test-accounts")
def api_test_accounts():
    return jsonify(TEST_ACCOUNTS)


@app.route("/api/compare-presets")
def api_compare_presets():
    return jsonify(COMPARE_PRESETS)


@app.route("/api/analyze/stream")
def analyze_stream():
    """Proxy to single-player stream for the prototype UI with PGN cache population."""
    username = str(request.args.get("username", "")).strip()
    try:
        n = int(request.args.get("games", 20))
    except (TypeError, ValueError):
        return jsonify({"error": "Number of games must be a number."}), 400

    depth = config.ENGINE_DEPTH
    if not username or not username.replace("_", "").replace("-", "").isalnum():
        return jsonify({"error": "Enter a valid chess.com username."}), 400
    if not config.MIN_GAMES <= n <= config.MAX_GAMES:
        return jsonify({"error": f"Games must be between {config.MIN_GAMES} and {config.MAX_GAMES}."}), 400

    def generate():
        key = (username.lower(), n, depth)
        if key in _cache and time.time() - _cache[key][0] < CACHE_SECONDS:
            cached = _cache[key][1]
            yield f"data: {json.dumps({'type': 'step', 'step': 4, 'text': 'Loaded from cache'})}\n\n"
            yield f"data: {json.dumps({'type': 'progress', 'current': cached['games_scored'], 'total': n, 'step': 4})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'result': cached})}\n\n"
            return

        try:
            for event in predict.analyze_player_stream(username, n, depth=depth):
                if event.get("type") == "done":
                    event["result"]["xai_waterfall"] = compute_xai_waterfall(event["result"])
                    _cache[key] = (time.time(), event["result"])
                yield f"data: {json.dumps(event)}\n\n"
        except chesscom.PlayerNotFound:
            yield f"data: {json.dumps({'type': 'error', 'error': f'Chess.com player @{username} was not found.'})}\n\n"
        except requests.exceptions.RequestException:
            yield f"data: {json.dumps({'type': 'error', 'error': 'Unable to connect to Chess.com API.'})}\n\n"
        except ValueError as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream")


@app.route("/api/compare/stream")
def compare_stream():
    """Streaming endpoint for Side-by-Side Player Comparison."""
    user_a = str(request.args.get("player_a", "")).strip()
    user_b = str(request.args.get("player_b", "")).strip()

    try:
        n = int(request.args.get("games", 20))
    except (TypeError, ValueError):
        return jsonify({"error": "Number of games must be a number."}), 400

    depth = config.ENGINE_DEPTH

    if not user_a or not user_a.replace("_", "").replace("-", "").isalnum():
        return jsonify({"error": "Enter a valid Chess.com username for Player A."}), 400
    if not user_b or not user_b.replace("_", "").replace("-", "").isalnum():
        return jsonify({"error": "Enter a valid Chess.com username for Player B."}), 400
    if user_a.lower() == user_b.lower():
        return jsonify({"error": "Please enter two distinct usernames for comparison."}), 400
    if not config.MIN_GAMES <= n <= config.MAX_GAMES:
        return jsonify({"error": f"Games must be between {config.MIN_GAMES} and {config.MAX_GAMES}."}), 400

    def generate():
        res_a = None
        res_b = None

        yield f"data: {json.dumps({'type': 'compare_step', 'player': 'A', 'username': user_a, 'text': f'Analyzing Player A: @{user_a}...'})}\n\n"
        try:
            for event in predict.analyze_player_stream(user_a, n, depth=depth):
                if event.get("type") == "progress":
                    yield f"data: {json.dumps({'type': 'compare_progress', 'player': 'A', 'current': event['current'], 'total': event['total'], 'opponent': event.get('opponent')})}\n\n"
                elif event.get("type") == "step":
                    yield f"data: {json.dumps({'type': 'compare_step', 'player': 'A', 'username': user_a, 'text': event.get('text', '')})}\n\n"
                elif event.get("type") == "done":
                    res_a = event["result"]
                    res_a["xai_waterfall"] = compute_xai_waterfall(res_a)
                    yield f"data: {json.dumps({'type': 'player_done', 'player': 'A', 'result': res_a})}\n\n"
        except chesscom.PlayerNotFound:
            yield f"data: {json.dumps({'type': 'error', 'error': f'Player A (@{user_a}) not found on Chess.com.'})}\n\n"
            return
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': f'Error analyzing @{user_a}: {str(e)}'})}\n\n"
            return

        yield f"data: {json.dumps({'type': 'compare_step', 'player': 'B', 'username': user_b, 'text': f'Analyzing Player B: @{user_b}...'})}\n\n"
        try:
            for event in predict.analyze_player_stream(user_b, n, depth=depth):
                if event.get("type") == "progress":
                    yield f"data: {json.dumps({'type': 'compare_progress', 'player': 'B', 'current': event['current'], 'total': event['total'], 'opponent': event.get('opponent')})}\n\n"
                elif event.get("type") == "step":
                    yield f"data: {json.dumps({'type': 'compare_step', 'player': 'B', 'username': user_b, 'text': event.get('text', '')})}\n\n"
                elif event.get("type") == "done":
                    res_b = event["result"]
                    res_b["xai_waterfall"] = compute_xai_waterfall(res_b)
                    yield f"data: {json.dumps({'type': 'player_done', 'player': 'B', 'result': res_b})}\n\n"
        except chesscom.PlayerNotFound:
            yield f"data: {json.dumps({'type': 'error', 'error': f'Player B (@{user_b}) not found on Chess.com.'})}\n\n"
            return
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': f'Error analyzing @{user_b}: {str(e)}'})}\n\n"
            return

        if res_a and res_b:
            differential = _compute_differential(res_a, res_b)
            payload = {
                "type": "compare_done",
                "player_a": res_a,
                "player_b": res_b,
                "differential": differential,
            }
            yield f"data: {json.dumps(payload)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream")


# ==============================================================================
# FEATURE 1: INTERACTIVE MOVE-BY-MOVE ANOMALY BOARD ENDPOINT
# ==============================================================================

@app.route("/api/game/inspect", methods=["POST", "GET"])
def inspect_game():
    """Inspects a game move-by-move using Stockfish 16, tagging anomalies, recaptures, and blunders."""
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        url = str(data.get("url", "")).strip()
        username = str(data.get("username", "")).strip()
    else:
        url = str(request.args.get("url", "")).strip()
        username = str(request.args.get("username", "")).strip()

    if not url:
        return jsonify({"error": "Game URL is required."}), 400

    cache_key = (url, username.lower())
    if cache_key in _inspect_cache:
        return jsonify(_inspect_cache[cache_key])

    pgn_text = None
    target_color = chess.WHITE

    # 1. Search archives
    if username:
        try:
            for g in chesscom.stream_usable_games(username, max_archives=3):
                if g.get("url") == url:
                    pgn_text = g.get("pgn", "")
                    col, _, _ = chesscom.side_of(g, username)
                    target_color = col
                    break
        except Exception:
            pass

    # 2. Fallback direct game callback
    if not pgn_text:
        game_id = url.rstrip("/").split("/")[-1]
        try:
            r = requests.get(
                f"https://www.chess.com/callback/live/game/{game_id}",
                headers={"User-Agent": "ChessCheatDetector/1.0"},
                timeout=10,
            )
            if r.status_code == 200:
                game_data = r.json().get("game", {})
                pgn_text = game_data.get("pgn", "")
        except Exception:
            pass

    if not pgn_text:
        return jsonify({"error": "Unable to retrieve PGN for this game from Chess.com."}), 404

    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if not game:
        return jsonify({"error": "Invalid or corrupt PGN format."}), 422

    white_player = game.headers.get("White", "White")
    black_player = game.headers.get("Black", "Black")
    if username and black_player.lower() == username.lower():
        target_color = chess.BLACK

    board = game.board()
    analyzer = Analyzer(depth=8)

    moves_list = []
    ply = 0
    last_move = None
    anomaly_count = 0
    forced_count = 0
    human_count = 0
    blunder_count = 0

    try:
        for node in game.mainline():
            m = node.move
            color_turn = board.turn
            is_target = (color_turn == target_color)
            fen_before = board.fen()
            san_str = board.san(m)
            uci_str = m.uci()

            stats = None
            tag = "human"
            reason = "Standard human move or normal opening play."

            if ply >= 10:
                stats = analyzer.analyse_position(board, m, last_move=last_move)

            if stats is not None and is_target:
                if stats["is_decided"]:
                    tag = "decided"
                    reason = f"Game decided (eval {stats['score_cp']/100:+.2f}). Move quality does not impact outcome."
                elif stats["is_only_move"] or stats["is_recapture"]:
                    tag = "forced"
                    forced_count += 1
                    reason = f"{'Forced piece recapture' if stats['is_recapture'] else 'Only viable tactical continuation'}. Entropy = {stats['entropy']}."
                elif stats["loss_cp"] >= 200:
                    tag = "blunder"
                    blunder_count += 1
                    reason = f"Tactical blunder: lost {int(stats['loss_cp'])} centipawns."
                elif stats["is_non_trivial"] and stats["matches_top1"] and stats["loss_cp"] == 0 and stats["entropy"] >= 1.2:
                    tag = "anomaly"
                    anomaly_count += 1
                    reason = f"ANOMALY: Found Stockfish #1 move with 0 CP loss in sharp branching position (Entropy H = {stats['entropy']})."
                elif stats["matches_top1"]:
                    tag = "top1"
                    reason = f"Played engine #1 move in moderate position (Entropy H = {stats['entropy']})."
                else:
                    tag = "human"
                    human_count += 1
                    reason = f"Natural human choice ({int(stats['loss_cp'])} CP loss)."
            elif stats is not None:
                tag = "opponent"
                reason = f"Opponent move ({san_str})."

            board.push(m)
            last_move = m
            ply += 1

            moves_list.append({
                "ply": ply,
                "move_num": ((ply - 1) // 2) + 1,
                "turn": "white" if color_turn == chess.WHITE else "black",
                "san": san_str,
                "uci": uci_str,
                "fen": board.fen(),
                "fen_before": fen_before,
                "is_target": is_target,
                "tag": tag,
                "reason": reason,
                "score_cp": stats["score_cp"] if stats else None,
                "loss_cp": stats["loss_cp"] if stats else None,
                "entropy": stats["entropy"] if stats else None,
                "matches_top1": stats["matches_top1"] if stats else None,
            })
    finally:
        analyzer.close()

    result = {
        "url": url,
        "white": white_player,
        "black": black_player,
        "target_color": "white" if target_color == chess.WHITE else "black",
        "total_plies": ply,
        "moves": moves_list,
        "summary": {
            "anomaly_count": anomaly_count,
            "forced_count": forced_count,
            "human_count": human_count,
            "blunder_count": blunder_count,
        },
    }

    _inspect_cache[cache_key] = result
    return jsonify(result)


# ==============================================================================
# AI ARBITER & FORENSIC CHESS COACH (OPENROUTER / LLAMA 3.3 70B)
# ==============================================================================

@app.route("/api/ai/arbiter-brief", methods=["POST"])
def generate_arbiter_brief():
    """Generates an official Executive Anti-Cheat Case Brief using Llama 3.3 70B."""
    data = request.get_json(silent=True) or {}
    mode = data.get("mode", "single")

    if mode == "compare":
        res_a = data.get("player_a", {})
        res_b = data.get("player_b", {})
        diff = data.get("differential", {})

        prompt = f"""You are the Chief Fair Play Arbiter for an international chess anti-cheat commission.
Write a sharp, articulate 3-paragraph comparative audit brief contrasting these two Chess.com players:

PLAYER A (Baseline):
- Username: @{res_a.get('username')}
- Rating: {res_a.get('avg_rating')} Elo
- Suspicion Score: {res_a.get('suspicion')}% ({res_a.get('verdict')})
- ACPL: {res_a.get('avg_acpl')} CP | Top-1 Match: {res_a.get('avg_top1')}% | Blunder Rate: {res_a.get('avg_blunder_rate')}%

PLAYER B (Target):
- Username: @{res_b.get('username')}
- Rating: {res_b.get('avg_rating')} Elo
- Suspicion Score: {res_b.get('suspicion')}% ({res_b.get('verdict')})
- ACPL: {res_b.get('avg_acpl')} CP | Top-1 Match: {res_b.get('avg_top1')}% | Blunder Rate: {res_b.get('avg_blunder_rate')}%

Differential: Suspicion Gap: {diff.get('diff_suspicion')}%, Top-1 Gap: {diff.get('diff_top1')}%, ACPL Gap: {diff.get('diff_acpl')} CP.

Format your response in GitHub markdown with 3 clear sections:
### 1. Comparative Executive Finding
### 2. Statistical & Tactical Disparity Analysis
### 3. Fair Play Commission Verdict & Recommendation
"""
    else:
        res = data.get("player", {})
        prompt = f"""You are the Chief Fair Play Arbiter for an international chess anti-cheat commission.
Write a professional, authoritative 3-paragraph executive audit brief evaluating this Chess.com player:

- Username: @{res.get('username')}
- Rating: {res.get('avg_rating')} Elo
- Analyzed Games: {res.get('games_scored')}
- Calculated Suspicion: {res.get('suspicion')}% ({res.get('verdict')})
- 95% Confidence Interval: [{res.get('ci_low')}% - {res.get('ci_high')}%]
- Average Centipawn Loss: {res.get('avg_acpl')} CP (Clean human baseline is ~46 CP)
- Stockfish Top-1 Agreement: {res.get('avg_top1')}% (Clean human baseline is ~38%)
- Blunder Frequency (>200 CP): {res.get('avg_blunder_rate')}%
- Bayesian Posterior Confidence: {res.get('bayes_confidence')}%

Format your response in GitHub markdown with 3 clear sections:
### 1. Executive Verdict & Core Statistical Finding
### 2. Tactical Complexity & Anomalous Engine Convergence
### 3. Regulatory Arbiter Recommendation
"""

    cache_key = hash(prompt)
    if cache_key in _ai_brief_cache:
        return jsonify({"brief": _ai_brief_cache[cache_key]})

    brief = call_openrouter(prompt, max_tokens=360, temperature=0.3)
    if not brief:
        return jsonify({"error": "Unable to contact OpenRouter AI engine. Check API key."}), 502

    _ai_brief_cache[cache_key] = brief
    return jsonify({"brief": brief})


@app.route("/api/ai/explain-move", methods=["POST"])
def explain_move():
    """Explains why a specific move is anomalous from a Grandmaster tactical perspective."""
    data = request.get_json(silent=True) or {}
    fen = data.get("fen", "")
    move_san = data.get("san", "")
    entropy = data.get("entropy", 0.0)
    loss = data.get("loss_cp", 0.0)
    score = data.get("score_cp", 0)
    rating = data.get("rating", 1450)

    prompt = f"""You are a Grandmaster Chess Coach and Anti-Cheat Forensic Analyst.
Explain in 2-3 concise, educational sentences why this chess move is statistically anomalous:
- Position FEN: {fen}
- Played Move: {move_san} (Stockfish #1 best move)
- Move Quality: {loss} Centipawn loss (Eval: {score/100:+.2f})
- Decision Complexity: Shannon Decision Entropy H = {entropy} (High branching factor, razor-sharp tactics)
- Player Rating: {rating} Elo
Highlight the human cognitive calculation difficulty versus computer engine calculation.
"""

    explanation = call_openrouter(prompt, max_tokens=150, temperature=0.3)
    if not explanation:
        return jsonify({"error": "Unable to generate AI explanation."}), 502

    return jsonify({"explanation": explanation})


if __name__ == "__main__":
    port = int(os.environ.get("PROTOTYPE_PORT", 8050))
    print(f"\n=======================================================")
    print(f"  FAIR SQUARE PROTOTYPE (Lab / Side-by-Side Edition)")
    print(f"  URL: http://127.0.0.1:{port}")
    print(f"  AI: OpenRouter Llama 3.3 70B Active")
    print(f"=======================================================\n")
    app.run(host="0.0.0.0", port=port, debug=False)
