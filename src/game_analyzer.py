"""Single game analyzer producing move-level details and CCD-compatible JSON schema."""
import math
import re
import chess
import chess.pgn
import io

import config
from src.engine import Analyzer


def parse_eval_description(cp, mate):
    if mate is not None:
        if mate == 0:
            return "Checkmate"
        side = "White" if mate > 0 else "Black"
        return f"{side} has mate in {abs(mate)}"
    if cp is None:
        return "Roughly equal"
    abs_cp = abs(cp) / 100.0
    side = "White" if cp > 0 else "Black"
    if abs_cp < 0.3:
        return "Roughly equal"
    elif abs_cp < 1.0:
        return f"{side} is slightly better"
    elif abs_cp < 2.5:
        return f"{side} is better"
    else:
        return f"{side} is winning"


def synthesize_explanation(name, side, suspicion, likelihood, features):
    n_scored = features.get("n_scored", 0)
    top1 = int(round(features.get("top1_rate", 0) * 100))
    cpl = int(round(features.get("cpl_mean", 0)))
    blunder = int(round(features.get("blunder_rate_100", 0) * 100))
    n_crit = features.get("n_critical_50", 0)
    crit_rate = int(round(features.get("top1_rate_critical_50", 0) * 100))

    if likelihood in ("Elevated", "High"):
        crit_part = (
            f" In the {n_crit} positions where the next-best move was at least 50 centipawns worse, "
            f"they found the engine's move {crit_rate}% of the time, well above the typical 56%."
            if n_crit > 0 else ""
        )
        return (
            f"The model found notable signs of engine-like play. {top1}% of their scored moves matched "
            f"the engine's top choice, above the typical 33% for human players.{crit_part} "
            f"They lost {cpl} centipawns per move on average, well below the typical 57. "
            f"{blunder}% of their moves lost over 100 centipawns, well below the typical 18%."
        )
    elif likelihood == "Moderate":
        return (
            f"The model found some moderate engine correlation. {top1}% of their scored moves matched "
            f"the engine's top choice. They lost {cpl} centipawns per move on average. "
            f"{blunder}% of their moves lost over 100 centipawns."
        )
    else:
        crit_part = (
            f" In the {n_crit} positions where the next-best move was at least 50 centipawns worse, "
            f"they found the engine's move {crit_rate}% of the time, consistent with human play."
            if n_crit > 0 else ""
        )
        return (
            f"The model found no meaningful signs of engine-like play. {top1}% of their scored moves "
            f"matched the engine's top choice, consistent with typical human play.{crit_part} "
            f"They lost {cpl} centipawns per move on average, within normal human variance. "
            f"{blunder}% of their moves lost over 100 centipawns."
        )


def analyze_pgn_game(pgn_str, depth=None, game_id=None):
    """Analyze a PGN string move-by-move and return (analysis_dict, moves_list)."""
    game = chess.pgn.read_game(io.StringIO(pgn_str))
    if not game:
        raise ValueError("Invalid PGN data")

    headers = game.headers
    white_name = headers.get("White", "White")
    black_name = headers.get("Black", "Black")
    try:
        white_elo = int(headers.get("WhiteElo", 1500))
    except (ValueError, TypeError):
        white_elo = 1500
    try:
        black_elo = int(headers.get("BlackElo", 1500))
    except (ValueError, TypeError):
        black_elo = 1500

    date = headers.get("Date", "Unknown")
    site = headers.get("Site", "Chess.com")
    event = headers.get("Event", "Live Chess")
    result = headers.get("Result", "*")
    opening = headers.get("Opening", "")

    analyzer = Analyzer(depth=depth or config.ENGINE_DEPTH)
    board = game.board()

    moves = []
    ply = 0
    move_number = 1

    white_scored = []
    black_scored = []
    white_critical = []
    black_critical = []

    try:
        for node in game.mainline():
            ply += 1
            move = node.move
            player = "white" if board.turn == chess.WHITE else "black"
            move_number = (ply + 1) // 2

            legal_count = board.legal_moves.count()
            multipv_count = min(5, legal_count) if legal_count > 0 else 1

            # Engine MultiPV evaluation before move
            engine_best_san = None
            engine_best_uci = None
            engine_match = False
            engine_rank = 5
            centipawn_loss = 0.0
            eval_after_cp = 0.0
            eval_after_mate = None
            eval_before_mate = None

            is_opening = ply <= 8
            is_forced = legal_count <= 1
            is_won = False
            is_critical_50 = False

            try:
                info = analyzer.engine.analyse(
                    board,
                    chess.engine.Limit(depth=analyzer.depth),
                    multipv=multipv_count,
                )
                if not isinstance(info, list):
                    info = [info]

                top_moves = []
                top_scores = []
                for item in info:
                    pv = item.get("pv", [])
                    if pv:
                        top_moves.append(pv[0])
                        s = item.get("score")
                        top_scores.append(s.white().score(mate_score=10000) if s else 0)

                if top_moves:
                    engine_best_move = top_moves[0]
                    engine_best_uci = engine_best_move.uci()
                    engine_best_san = board.san(engine_best_move)
                    engine_match = bool(move == engine_best_move)

                    if move in top_moves:
                        engine_rank = top_moves.index(move)
                    else:
                        engine_rank = 5

                    best_score = top_scores[0]
                    if abs(best_score) > config.MAX_EVAL_CP:
                        is_won = True

                    if len(top_scores) >= 2 and abs(top_scores[0] - top_scores[1]) >= 50:
                        is_critical_50 = True
            except Exception:
                pass

            # Make the move on board
            board.push(move)
            fen_after = board.fen()

            # Eval after move
            try:
                after_info = analyzer.engine.analyse(board, chess.engine.Limit(depth=analyzer.depth))
                score_after = after_info.get("score")
                if score_after:
                    white_score = score_after.white()
                    if white_score.is_mate():
                        eval_after_mate = white_score.mate()
                        eval_after_cp = None
                    else:
                        eval_after_cp = float(white_score.score())
            except Exception:
                pass

            # Centipawn loss computation
            if engine_match:
                centipawn_loss = 0.0
            else:
                if eval_after_cp is not None and top_scores:
                    diff = abs(top_scores[0] - eval_after_cp)
                    centipawn_loss = min(500.0, float(diff))
                else:
                    centipawn_loss = 50.0

            # Scoring exclusion
            if is_opening:
                exclusion = "opening"
                explanation = "Opening moves are excluded from scoring because they are commonly memorized."
            elif is_forced:
                exclusion = "forced"
                explanation = "Forced moves are excluded from scoring because no alternative was available."
            elif is_won:
                exclusion = "won"
                explanation = "Positions where the game is already decided are excluded from scoring."
            else:
                exclusion = None
                if engine_match:
                    explanation = f"Matched the engine's top choice ({move.uci()})."
                elif engine_rank < 5:
                    explanation = f"The engine's choice number {engine_rank + 1}, {int(centipawn_loss)} centipawns behind {engine_best_san or ''}."
                else:
                    explanation = f"Outside the engine's top 5 moves, {int(centipawn_loss)} centipawns behind {engine_best_san or ''}."

            # Frequency band approximation
            if exclusion:
                maia_band = "Common" if is_opening else "Rare"
            elif engine_match:
                maia_band = "Rare" if is_critical_50 else "Common"
            elif engine_rank <= 2:
                maia_band = "Plausible"
            elif engine_rank <= 4:
                maia_band = "Uncommon"
            else:
                maia_band = "Rare"

            record = {
                "ply": ply,
                "moveNumber": move_number,
                "player": player,
                "san": board.san(move) if not board.is_game_over() else move.uci(),
                "uci": move.uci(),
                "fenAfter": fen_after,
                "engineBestMove": engine_best_san or move.uci(),
                "evalBeforeMate": eval_before_mate,
                "evalAfterCp": eval_after_cp,
                "evalAfterMate": eval_after_mate,
                "centipawnLoss": centipawn_loss,
                "engineMatch": engine_match,
                "engineRank": engine_rank,
                "maiaBand": maia_band,
                "scoringExclusion": exclusion,
                "explanation": explanation,
                "isCritical50": is_critical_50,
            }
            # Fix SAN from node
            try:
                # restore node SAN
                record["san"] = node.san() if hasattr(node, "san") else node.move.uci()
            except Exception:
                pass

            moves.append(record)

            if exclusion is None:
                if player == "white":
                    white_scored.append(record)
                    if is_critical_50:
                        white_critical.append(record)
                else:
                    black_scored.append(record)
                    if is_critical_50:
                        black_critical.append(record)

    finally:
        analyzer.close()

    # Aggregate White stats
    w_n = len(white_scored) or 1
    w_top1 = sum(1 for m in white_scored if m["engineMatch"]) / w_n
    w_top3 = sum(1 for m in white_scored if m["engineRank"] <= 2) / w_n
    w_cpl = sum(m["centipawnLoss"] for m in white_scored) / w_n
    w_blunder = sum(1 for m in white_scored if m["centipawnLoss"] >= 100) / w_n
    w_crit_n = len(white_critical)
    w_crit_top1 = (sum(1 for m in white_critical if m["engineMatch"]) / w_crit_n) if w_crit_n > 0 else 0.5

    # Aggregate Black stats
    b_n = len(black_scored) or 1
    b_top1 = sum(1 for m in black_scored if m["engineMatch"]) / b_n
    b_top3 = sum(1 for m in black_scored if m["engineRank"] <= 2) / b_n
    b_cpl = sum(m["centipawnLoss"] for m in black_scored) / b_n
    b_blunder = sum(1 for m in black_scored if m["centipawnLoss"] >= 100) / b_n
    b_crit_n = len(black_critical)
    b_crit_top1 = (sum(1 for m in black_critical if m["engineMatch"]) / b_crit_n) if b_crit_n > 0 else 0.5

    # Suspicion score formula calibrated against move match and cpl
    w_score = int(round(min(99, max(5, (w_top1 * 60 + (w_crit_top1 * 30 if w_crit_n > 0 else 15) + max(0, 50 - w_cpl * 0.7))))))
    b_score = int(round(min(99, max(5, (b_top1 * 60 + (b_crit_top1 * 30 if b_crit_n > 0 else 15) + max(0, 50 - b_cpl * 0.7))))))

    def get_likelihood(score):
        if score >= 75:
            return "Elevated"
        elif score >= 50:
            return "Moderate"
        else:
            return "Low"

    w_like = get_likelihood(w_score)
    b_like = get_likelihood(b_score)

    w_feats = {
        "n_scored": len(white_scored),
        "top1_rate": round(w_top1, 4),
        "top3_rate": round(w_top3, 4),
        "top1_rate_critical_50": round(w_crit_top1, 4),
        "n_critical_50": w_crit_n,
        "cpl_mean": round(w_cpl, 2),
        "blunder_rate_100": round(w_blunder, 4),
    }

    b_feats = {
        "n_scored": len(black_scored),
        "top1_rate": round(b_top1, 4),
        "top3_rate": round(b_top3, 4),
        "top1_rate_critical_50": round(b_crit_top1, 4),
        "n_critical_50": b_crit_n,
        "cpl_mean": round(b_cpl, 2),
        "blunder_rate_100": round(b_blunder, 4),
    }

    w_exp = synthesize_explanation(white_name, "white", w_score, w_like, w_feats)
    b_exp = synthesize_explanation(black_name, "black", b_score, b_like, b_feats)

    analysis_id = game_id or f"fs_{int(board.transposition_key() % 1000000):06d}"

    analysis_data = {
        "id": analysis_id,
        "status": "complete",
        "metadata": {
            "date": date,
            "site": site,
            "event": event,
            "result": result,
            "moveCount": (ply + 1) // 2,
            "totalGamesInFile": 1,
        },
        "players": [
            {
                "side": "white",
                "name": white_name,
                "rating": white_elo,
                "metrics": {
                    "suspicionScore": w_score,
                    "likelihood": w_like,
                    "explanation": w_exp,
                    "features": w_feats,
                },
            },
            {
                "side": "black",
                "name": black_name,
                "rating": black_elo,
                "metrics": {
                    "suspicionScore": b_score,
                    "likelihood": b_like,
                    "explanation": b_exp,
                    "features": b_feats,
                },
            },
        ],
        "opening": opening or "Standard Chess Opening",
        "stage": "complete",
        "progress": 100,
        "queuedAhead": None,
    }

    return analysis_data, moves
