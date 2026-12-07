"""Trains calibrated cheat detection models using chess-fraud move data + Fair-Square game features."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.features import (
    ENGINE_FEATURE_NAMES,
    _compute_side_features,
    expected_human_acpl,
    expected_human_top1,
)

ART_DIR = os.path.join(config.BASE_DIR, "tests", "artifacts")
FEATURES_CSV = os.path.join(config.BASE_DIR, "data", "engine_features.csv")
CF_DEFAULT_CSV = os.path.join(config.BASE_DIR, "data", "chess_fraud_stockfish.csv")
V1_CSV = os.path.join(config.BASE_DIR, "Old Models", "Version_01", "engine_features.csv")


def convert_chess_fraud_csv(cf_csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(cf_csv_path)
    rows = []

    for (gid, side), gdf in df.groupby(["game_id", "player_color"], dropna=False):
        gdf = gdf.sort_values("half_move") if "half_move" in gdf.columns else gdf
        elo = (
            float(gdf["player_elo"].dropna().iloc[0])
            if "player_elo" in gdf.columns and not gdf["player_elo"].dropna().empty
            else 1500.0
        )
        if elo > config.MAX_ELO:
            continue

        sub = gdf[gdf["half_move"] >= 20] if "half_move" in gdf.columns else gdf
        if len(sub) < 5:
            continue

        records = []
        used_flags = []
        last_move = None

        for _, r in sub.iterrows():
            fen = r.get("fen_before")
            uci_str = str(r.get("move_uci", "")).strip()
            played_move = None
            board = None

            if isinstance(fen, str) and fen:
                try:
                    board = chess.Board(fen)
                    if uci_str:
                        cand = chess.Move.from_uci(uci_str)
                        if cand in board.legal_moves:
                            played_move = cand
                except Exception:
                    board = None
                    played_move = None

            cp15 = r.get("eval_cp_15", r.get("eval_cp_11", r.get("eval_cp_9", 0.0)))
            cp15 = 0.0 if pd.isna(cp15) else float(cp15)
            cp5 = r.get("eval_cp_5", cp15)
            cp5 = cp15 if pd.isna(cp5) else float(cp5)

            sf15 = str(r.get("move_stockfish_15", "")).strip()
            sf11 = str(r.get("move_stockfish_11", "")).strip()
            sf9 = str(r.get("move_stockfish_9", "")).strip()
            sf5 = str(r.get("move_stockfish_5", "")).strip()
            sf1 = str(r.get("move_stockfish_1", "")).strip()

            m1 = bool(sf15 and uci_str and sf15 == uci_str)
            top3_cands = {m for m in (sf15, sf11, sf9, sf5) if m}
            m3 = m1 or bool(uci_str and uci_str in top3_cands)

            depth_shift_cp = abs(cp15 - cp5)
            if m1:
                loss_cp = 0.0
            elif m3:
                loss_cp = float(np.clip(8.0 + 0.15 * depth_shift_cp, 5.0, 45.0))
            else:
                loss_cp = float(
                    np.clip(
                        25.0 + 0.25 * abs(cp15) + 0.20 * depth_shift_cp,
                        15.0,
                        config.MAX_MOVE_LOSS_CP,
                    )
                )

            is_decided = abs(cp15) > config.MAX_EVAL_CP
            if board is not None and played_move is not None:
                legal_count = board.legal_moves.count()
                is_recapture = bool(
                    last_move is not None
                    and board.is_capture(played_move)
                    and played_move.to_square == last_move.to_square
                )
                is_only_move = legal_count <= 1 or (sf1 != sf15 and sf5 == sf15)
                is_non_trivial = (
                    (not is_decided)
                    and (not is_only_move)
                    and (not is_recapture)
                    and (legal_count >= 3)
                )
                last_move = played_move
            else:
                is_recapture = False
                is_only_move = False
                is_non_trivial = not is_decided

            entropy = 0.95 if (sf1 and sf15 and sf1 != sf15) else 0.45

            records.append({
                "score_cp": float(np.clip(cp15, -1000.0, 1000.0)),
                "is_decided": is_decided,
                "is_only_move": is_only_move,
                "is_recapture": is_recapture,
                "is_non_trivial": is_non_trivial,
                "matches_top1": m1,
                "matches_top3": m3,
                "loss_cp": loss_cp,
                "entropy": entropy,
            })

            if "is_used" in r:
                used_flags.append(str(r["is_used"]).strip().lower() in ("true", "1", "yes"))

        feats = _compute_side_features(records, elo)
        if feats is not None:
            assist_rate = float(np.mean(used_flags)) if used_flags else 0.0
            feats["game_id"] = f"cf_{gid}"
            feats["assist_rate"] = assist_rate
            feats["is_clean_vs_clean"] = assist_rate == 0.0
            rows.append(feats)

    return pd.DataFrame(rows)


def enrich_legacy_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "game_id" in df.columns:
        df["game_id"] = df["game_id"].astype(str)
    for col, default in [
        ("cem_top1", None),
        ("cem_top3", None),
        ("acpl_tense", None),
        ("utility_loss", 0.03),
        ("pwas_8", None),
    ]:
        if col not in df.columns:
            if col == "cem_top1":
                df[col] = df["top1_match"]
            elif col == "cem_top3":
                df[col] = df["non_trivial_top3_match"]
            elif col == "acpl_tense":
                df[col] = df["acpl"]
            elif col == "pwas_8":
                df[col] = np.clip(0.6 * df["top1_match"] + 0.4 * (1.0 - df["acpl"] / 300.0), 0.0, 1.0)
            else:
                df[col] = default

    df["elo_expected_top1"] = df["elo"].apply(expected_human_top1)
    df["top1_excess_over_elo"] = df["top1_match"] - df["elo_expected_top1"]
    df["acpl_ratio_to_elo"] = df["acpl"] / df["elo"].apply(expected_human_acpl).clip(lower=1.0)
    return df


def build_combined_dataset(cf_csv=None, features_csv=None):
    frames = []
    cf_path = cf_csv or CF_DEFAULT_CSV
    if os.path.exists(cf_path):
        print(f"Converting chess-fraud dataset: {cf_path}")
        frames.append(convert_chess_fraud_csv(cf_path))

    feat_path = features_csv or FEATURES_CSV
    if os.path.exists(feat_path):
        print(f"Loading Fair-Square features: {feat_path}")
        frames.append(enrich_legacy_df(pd.read_csv(feat_path)))

    if os.path.exists(V1_CSV):
        print(f"Loading Version_01 features: {V1_CSV}")
        frames.append(enrich_legacy_df(pd.read_csv(V1_CSV)))

    if not frames:
        raise FileNotFoundError(
            "No training datasets found. Copy chess-fraud 03_moves_stockfish.csv to data/chess_fraud_stockfish.csv."
        )

    combined = pd.concat(frames, ignore_index=True).dropna(subset=ENGINE_FEATURE_NAMES)
    combined["game_id"] = combined["game_id"].astype(str)
    os.makedirs(os.path.dirname(FEATURES_CSV), exist_ok=True)
    combined.to_csv(FEATURES_CSV, index=False)
    print(f"Saved combined dataset ({len(combined)} rows) to {FEATURES_CSV}")
    return combined


def train_and_evaluate(cf_csv=None, features_csv=None, random_seed=42):
    os.makedirs(ART_DIR, exist_ok=True)
    os.makedirs(os.path.join(config.BASE_DIR, "models"), exist_ok=True)

    df = build_combined_dataset(cf_csv=cf_csv, features_csv=features_csv)
    mask_clean = df["assist_rate"] == 0.0
    mask_assisted = df["assist_rate"] >= 0.25
    trainable_df = df[mask_clean | mask_assisted].copy()
    trainable_df["game_id"] = trainable_df["game_id"].astype(str)
    trainable_df["label"] = (trainable_df["assist_rate"] >= 0.25).astype(int)

    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=random_seed)
    train_val_idx, test_idx = next(gss_test.split(trainable_df, trainable_df["label"], trainable_df["game_id"]))
    train_val_df = trainable_df.iloc[train_val_idx].copy()
    test_df = trainable_df.iloc[test_idx].copy()

    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=random_seed)
    train_idx, val_idx = next(gss_val.split(train_val_df, train_val_df["label"], train_val_df["game_id"]))
    train_df = train_val_df.iloc[train_idx].copy()
    val_df = train_val_df.iloc[val_idx].copy()

    features = ENGINE_FEATURE_NAMES
    X_tr, y_tr = train_df[features], train_df["label"]
    X_val, y_val = val_df[features], val_df["label"]
    X_te, y_te = test_df[features], test_df["label"]

    candidates = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_seed),
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.06,
            max_leaf_nodes=15,
            min_samples_leaf=15,
            class_weight="balanced",
            random_state=random_seed,
        ),
    }

    val_scores, models = {}, {}
    for name, model in candidates.items():
        model.fit(X_tr, y_tr)
        auc = float(roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))
        val_scores[name] = auc
        models[name] = model
        print(f"  {name:<22}: Val ROC AUC = {auc:.4f}")

    best_name = max(val_scores, key=val_scores.get)
    best_model = models[best_name]
    test_auc = float(roc_auc_score(y_te, best_model.predict_proba(X_te)[:, 1]))
    print(f"Selected {best_name} | Test ROC AUC = {test_auc:.4f}")

    bundle = {
        "model": best_model,
        "features": features,
        "name": best_name,
        "depth": config.ENGINE_DEPTH,
        "max_elo": config.MAX_ELO,
        "val_auc": val_scores[best_name],
        "test_auc": test_auc,
    }
    joblib.dump(bundle, config.MODEL_PATH)
    with open(os.path.join(ART_DIR, "train_info.json"), "w") as f:
        json.dump({k: v for k, v in bundle.items() if k != "model"}, f, indent=2)
    print(f"Saved model bundle to {config.MODEL_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chess-fraud-csv", default=CF_DEFAULT_CSV)
    ap.add_argument("--features-csv", default=FEATURES_CSV)
    args = ap.parse_args()
    train_and_evaluate(cf_csv=args.chess_fraud_csv, features_csv=args.features_csv)