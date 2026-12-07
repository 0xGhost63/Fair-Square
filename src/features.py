"""Turns games into move-level engine features using Stockfish 16, with Elo normalization and legacy clock support."""
import chess
import numpy as np

import config

ENGINE_FEATURE_NAMES = [
    "cem_top1",
    "cem_top3",
    "acpl_tense",
    "utility_loss",
    "pwas_8",
    "non_trivial_top3_match",
    "longest_top3_streak",
    "only_move_match_rate",
    "top1_match",
    "acpl",
    "blunder_rate",
    "elo",
    "elo_expected_top1",
    "top1_excess_over_elo",
    "acpl_ratio_to_elo",
]

CLOCK_FEATURES = [
    "n_moves", "mean_t", "median_t", "cv_t", "log_std", "near_median",
    "frac_sub_sec", "max_ratio", "corr_legal", "capture_ratio", "late_early",
]


def expected_human_top1(elo: float) -> float:
    """Smooth Elo baseline for top-1 engine agreement in non-decided play."""
    e = float(np.clip(elo if elo and elo > 0 else 1500.0, 800.0, 2600.0))
    return float(np.clip(0.18 + 0.24 * (1.0 / (1.0 + np.exp(-(e - 1550.0) / 300.0))), 0.15, 0.45))


def expected_human_acpl(elo: float) -> float:
    """Smooth Elo baseline for average centipawn loss."""
    e = float(np.clip(elo if elo and elo > 0 else 1500.0, 800.0, 2600.0))
    return float(np.clip(95.0 - 52.0 * (1.0 / (1.0 + np.exp(-(e - 1500.0) / 320.0))), 25.0, 110.0))


def estimate_engine_use_pct(records, elo: float = 1500.0) -> float:
    """Estimate percentage (0-100) of non-trivial moves showing strong engine alignment."""
    if not records:
        return 0.0
    pool = [r for r in records if not r.get("is_decided", False)]
    nt = [r for r in pool if r.get("is_non_trivial", False)]
    target = nt if len(nt) >= 4 else pool
    if not target:
        return 0.0

    exp_top1 = expected_human_top1(elo)
    flagged = 0
    for r in target:
        m1 = bool(r.get("matches_top1", False))
        m3 = bool(r.get("matches_top3", False))
        loss = float(r.get("loss_cp", 999.0))
        ent = float(r.get("entropy", 0.0))
        if (m1 and loss <= 10.0 and (ent >= 0.35 or exp_top1 < 0.35)) or (m3 and loss <= 15.0 and ent >= 0.75):
            flagged += 1

    raw_pct = (flagged / len(target)) * 100.0
    baseline_noise = exp_top1 * 25.0
    return float(round(np.clip((raw_pct - baseline_noise) * 1.25, 0.0, 100.0), 1))


def parse_time_control(tc):
    try:
        base, _, inc = str(tc).partition("+")
        return int(base), int(inc or 0)
    except ValueError:
        return 0, 0


def collect_moves(game, color, analyzer=None):
    base, inc = parse_time_control(game.headers.get("TimeControl", ""))
    if base == 0:
        return None, 1.0
    prev_clock = {chess.WHITE: float(base), chess.BLACK: float(base)}
    board = game.board()
    rows, own_idx = [], 0
    for node in game.mainline():
        mover = board.turn
        clk = node.clock()
        if clk is None:
            return None, 1.0
        if mover == color:
            if own_idx >= config.SKIP_OPENING_MOVES:
                rows.append({
                    "t": max(prev_clock[mover] - clk + inc, 0.0),
                    "legal": board.legal_moves.count(),
                    "cap": board.is_capture(node.move),
                })
            own_idx += 1
        prev_clock[mover] = clk
        board.push(node.move)
    budget = max((base + 40 * inc) / 40.0, 0.5)
    return rows, budget


def safe_corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def extract_features(game, color, analyzer=None):
    rows, budget = collect_moves(game, color, analyzer)
    if not rows or len(rows) < config.MIN_MOVES:
        return None
    t = np.array([r["t"] for r in rows])
    tn = t / budget
    legal = np.array([r["legal"] for r in rows])
    cap = np.array([r["cap"] for r in rows])
    med = float(np.median(tn))
    half = len(tn) // 2
    mean = tn.mean() + 1e-9
    feats = {
        "n_moves": len(t),
        "mean_t": tn.mean(),
        "median_t": med,
        "cv_t": tn.std() / mean,
        "log_std": float(np.log(t + 0.1).std()),
        "near_median": float(np.mean(np.abs(tn - med) <= 0.25 * med)) if med > 0 else 1.0,
        "frac_sub_sec": float(np.mean(t < 1.0)),
        "max_ratio": tn.max() / mean,
        "corr_legal": safe_corr(tn, legal),
        "capture_ratio": (tn[cap].mean() / (tn[~cap].mean() + 1e-9)) if cap.any() and (~cap).any() else 1.0,
        "late_early": (tn[half:].mean() + 1e-9) / (tn[:half].mean() + 1e-9),
    }
    return {k: float(v) for k, v in feats.items()}


def _compute_side_features(records, elo):
    if not records or len(records) < 5:
        return None

    non_decided = [r for r in records if not r["is_decided"]]
    if not non_decided:
        return None

    max_streak, curr_streak = 0, 0
    for r in non_decided:
        if r["matches_top3"]:
            curr_streak += 1
            max_streak = max(max_streak, curr_streak)
        else:
            curr_streak = 0

    non_trivial = [r for r in non_decided if r["is_non_trivial"]]
    only_moves = [r for r in non_decided if r["is_only_move"]]

    top1 = float(np.mean([r["matches_top1"] for r in non_decided]))
    non_trivial_top3 = float(np.mean([r["matches_top3"] for r in non_trivial])) if non_trivial else top1
    only_move_match = float(np.mean([r["matches_top1"] for r in only_moves])) if only_moves else top1
    acpl = float(np.mean([r["loss_cp"] for r in non_decided]))
    blunder = float(np.mean([r["loss_cp"] >= 200 for r in non_decided]))

    entropies = [r.get("entropy", 0.0) for r in non_decided]
    sum_h = float(sum(entropies))
    if sum_h > 1e-6:
        cem_top1 = float(sum(h * float(r["matches_top1"]) for h, r in zip(entropies, non_decided)) / sum_h)
        cem_top3 = float(sum(h * float(r["matches_top3"]) for h, r in zip(entropies, non_decided)) / sum_h)
    else:
        cem_top1 = top1
        cem_top3 = float(np.mean([r["matches_top3"] for r in non_decided]))

    tense_moves = [r for r in non_decided if abs(r.get("score_cp", 0)) <= 150 and not r.get("is_recapture", False)]
    acpl_tense = float(np.mean([min(300.0, r["loss_cp"]) for r in tense_moves])) if tense_moves else acpl

    def win_prob(v):
        return 1.0 / (1.0 + 10.0 ** (-float(v) / 400.0))

    u_losses = [
        win_prob(r.get("score_cp", 0)) - win_prob(r.get("score_cp", 0) - r["loss_cp"])
        for r in non_decided
    ]
    utility_loss = float(np.mean(u_losses)) if u_losses else 0.0

    move_acc = [
        0.6 * float(r["matches_top1"]) + 0.4 * max(0.0, (300.0 - r["loss_cp"]) / 300.0)
        for r in non_decided
    ]
    w = min(8, len(move_acc))
    pwas_8 = max(float(np.mean(move_acc[i:i + w])) for i in range(len(move_acc) - w + 1)) if w > 0 else 0.0

    exp_top1 = expected_human_top1(elo)
    exp_acpl = expected_human_acpl(elo)
    est_engine_pct = estimate_engine_use_pct(records, elo=elo)

    return {
        "cem_top1": float(round(cem_top1, 4)),
        "cem_top3": float(round(cem_top3, 4)),
        "acpl_tense": float(round(acpl_tense, 2)),
        "utility_loss": float(round(utility_loss, 4)),
        "pwas_8": float(round(pwas_8, 4)),
        "non_trivial_top3_match": float(round(non_trivial_top3, 4)),
        "longest_top3_streak": float(max_streak),
        "only_move_match_rate": float(round(only_move_match, 4)),
        "top1_match": float(round(top1, 4)),
        "acpl": float(round(acpl, 2)),
        "blunder_rate": float(round(blunder, 4)),
        "elo": float(elo),
        "elo_expected_top1": float(round(exp_top1, 4)),
        "top1_excess_over_elo": float(round(top1 - exp_top1, 4)),
        "acpl_ratio_to_elo": float(round(acpl / max(exp_acpl, 1.0), 4)),
        "est_engine_pct": float(est_engine_pct),
    }


def extract_game_engine_features(game, elo_w, elo_b, analyzer):
    board = game.board()
    records = {chess.WHITE: [], chess.BLACK: []}
    last_move = None
    ply_idx = 0
    skip_plies = 2 * config.SKIP_OPENING_MOVES

    for node in game.mainline():
        move = node.move
        color = board.turn
        if ply_idx >= skip_plies:
            stats = analyzer.analyse_position(board, move, last_move=last_move)
            if stats is not None:
                records[color].append(stats)
        last_move = move
        board.push(move)
        ply_idx += 1

    return _compute_side_features(records[chess.WHITE], elo_w), _compute_side_features(records[chess.BLACK], elo_b)


def extract_single_side_engine_features(game, target_color, elo, analyzer):
    board = game.board()
    records = []
    last_move = None
    ply_idx = 0
    skip_plies = 2 * config.SKIP_OPENING_MOVES

    for node in game.mainline():
        move = node.move
        color = board.turn
        if ply_idx >= skip_plies:
            stats = analyzer.analyse_position(board, move, last_move=last_move)
            if stats is not None and color == target_color:
                records.append(stats)
        last_move = move
        board.push(move)
        ply_idx += 1

    return _compute_side_features(records, elo)