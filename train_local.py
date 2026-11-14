"""Local Training Pipeline for Fair Square — Crash-Safe & Resumable.

Saves a checkpoint after every CHUNK_SIZE games.
On restart, automatically skips already-processed games and picks up
from exactly where it left off.

Usage:
    ./ghost/bin/python train_local.py                        # default settings
    ./ghost/bin/python train_local.py --max-games 3000       # smaller run
    ./ghost/bin/python train_local.py --chunk-size 100       # more frequent saves
    ./ghost/bin/python train_local.py --workers 6            # more CPU cores
    ./ghost/bin/python train_local.py --extract-only         # stop after feature extraction
    ./ghost/bin/python train_local.py --train-only           # skip extraction, train from saved features

State files (safe to delete to start fresh):
    data/train_state.json              -- tracks overall progress
    data/features_checkpoint.parquet   -- accumulated features so far
"""

import argparse
import concurrent.futures
import io
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timedelta

import chess.pgn
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from src.engine import Analyzer
from src.features import ENGINE_FEATURE_NAMES, extract_game_engine_features

# -------------------------------------------------
# Paths
# -------------------------------------------------
DATA_DIR        = "data"
STATE_FILE      = os.path.join(DATA_DIR, "train_state.json")
CHECKPOINT_FILE = os.path.join(DATA_DIR, "features_checkpoint.parquet")
FEATURES_CSV    = os.path.join(DATA_DIR, "engine_features.csv")
MODEL_DIR       = "models"
MODEL_PATH      = os.path.join(MODEL_DIR, "cheat_model.joblib")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# -------------------------------------------------
# State helpers
# -------------------------------------------------

def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {}


def save_state(state: dict):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def fmt_eta(seconds: float) -> str:
    if seconds < 0 or seconds > 86400 * 7:
        return "unknown"
    return str(timedelta(seconds=int(seconds)))


# -------------------------------------------------
# Dataset loading
# -------------------------------------------------

def load_dataset_stratified(dataset_path="dataset.csv", max_games=5000, seed=42) -> pd.DataFrame:
    print(f"\n[1/3] Loading dataset: {dataset_path}")
    df = pd.read_csv(dataset_path, dtype=str)
    df["game_id"] = np.arange(len(df))

    df["Elo White"] = pd.to_numeric(df["Elo White"], errors="coerce")
    df["Elo Black"] = pd.to_numeric(df["Elo Black"], errors="coerce")
    valid_elo = (
        (df["Elo White"] >= 1000) & (df["Elo White"] <= 2000) &
        (df["Elo Black"] >= 1000) & (df["Elo Black"] <= 2000)
    )
    df = df[valid_elo].copy()

    w_valid = (df["Liste cheat white"] == "0") | (df["Liste cheat white"].str.len() > 3)
    b_valid = (df["Liste cheat black"] == "0") | (df["Liste cheat black"].str.len() > 3)
    df = df[w_valid & b_valid].copy()

    def calc_rate(s):
        return 0.0 if s == "0" else float(s.count("1")) / float(len(s))

    df["w_rate"] = df["Liste cheat white"].apply(calc_rate)
    df["b_rate"] = df["Liste cheat black"].apply(calc_rate)
    df["is_clean_vs_clean"] = (df["w_rate"] == 0.0) & (df["b_rate"] == 0.0)
    df["is_assisted"] = (df["w_rate"] > 0.0) | (df["b_rate"] > 0.0)

    clean_games    = df[df["is_clean_vs_clean"]].copy()
    assisted_games = df[df["is_assisted"]].copy()

    assisted_games["max_rate"] = assisted_games[["w_rate", "b_rate"]].max(axis=1)
    assisted_games["rate_tier"] = pd.cut(
        assisted_games["max_rate"],
        bins=[0.0, 0.30, 0.50, 0.70, 1.01],
        labels=["tier_10_30", "tier_30_50", "tier_50_70", "tier_70_100"],
    )

    n_clean    = min(len(clean_games), max_games // 2)
    n_assisted = min(len(assisted_games), max_games - n_clean)

    sampled_clean = clean_games.sample(n=n_clean, random_state=seed)
    sampled_assisted_list = []
    per_tier = max(1, n_assisted // 4)
    for tier in ["tier_10_30", "tier_30_50", "tier_50_70", "tier_70_100"]:
        sub = assisted_games[assisted_games["rate_tier"] == tier]
        if len(sub) > 0:
            sampled_assisted_list.append(sub.sample(n=min(len(sub), per_tier), random_state=seed))

    sampled_assisted = pd.concat(sampled_assisted_list, ignore_index=True)
    selected = pd.concat([sampled_clean, sampled_assisted], ignore_index=True).sample(frac=1.0, random_state=seed)
    print(f"   Selected {len(selected)} games  ({len(sampled_clean)} clean | {len(sampled_assisted)} assisted)")
    return selected


# -------------------------------------------------
# Single-game worker (top-level for multiprocessing)
# -------------------------------------------------

def _process_one_game(g: dict) -> list:
    try:
        game = chess.pgn.read_game(io.StringIO(g["Game"]))
        if not game:
            return []
        analyzer = Analyzer(depth=config.ENGINE_DEPTH)
        try:
            wf, bf = extract_game_engine_features(
                game, int(g["Elo White"]), int(g["Elo Black"]), analyzer
            )
        finally:
            analyzer.close()

        res = []
        if wf:
            res.append({
                "game_id": g["game_id"], "side": "white",
                "label": 1 if g["w_rate"] >= 0.30 else (0 if g["w_rate"] == 0.0 else -1),
                "assist_rate": g["w_rate"], "is_clean_vs_clean": g["is_clean_vs_clean"],
                **wf,
            })
        if bf:
            res.append({
                "game_id": g["game_id"], "side": "black",
                "label": 1 if g["b_rate"] >= 0.30 else (0 if g["b_rate"] == 0.0 else -1),
                "assist_rate": g["b_rate"], "is_clean_vs_clean": g["is_clean_vs_clean"],
                **bf,
            })
        return res
    except Exception:
        return []


# -------------------------------------------------
# Feature extraction with chunk-level checkpointing
# -------------------------------------------------

def run_extraction(selected_df: pd.DataFrame, workers: int = 4, chunk_size: int = 150) -> pd.DataFrame:
    print(f"\n[2/3] Feature Extraction  (workers={workers}, chunk_size={chunk_size})")

    existing_rows: list = []
    processed_ids: set = set()

    if os.path.exists(CHECKPOINT_FILE):
        try:
            cp_df = pd.read_parquet(CHECKPOINT_FILE)
            processed_ids = set(cp_df["game_id"].unique())
            existing_rows = cp_df.to_dict("records")
            print(f"   Checkpoint found -- {len(processed_ids)} games already done, resuming...")
        except Exception as e:
            print(f"   WARNING: Could not read checkpoint ({e}), starting fresh.")

    to_run = selected_df[~selected_df["game_id"].isin(processed_ids)].to_dict("records")
    total_chunks = max(1, (len(to_run) + chunk_size - 1) // chunk_size)

    if not to_run:
        print("   Nothing left to process -- all games already in checkpoint.")
        return pd.read_parquet(CHECKPOINT_FILE)

    print(f"   {len(to_run)} games remaining | {total_chunks} chunk(s) of {chunk_size}")

    all_rows  = existing_rows
    t_start   = time.time()
    done_games = 0
    state = load_state()
    completed_chunks = state.get("completed_chunks", 0)

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        for chunk_idx in range(0, len(to_run), chunk_size):
            chunk_num = chunk_idx // chunk_size + 1
            chunk     = to_run[chunk_idx : chunk_idx + chunk_size]

            print(f"\n   --- Chunk {chunk_num}/{total_chunks}  ({len(chunk)} games) ---")
            futures = {executor.submit(_process_one_game, g): g for g in chunk}

            chunk_rows, failed = [], 0
            for fut in tqdm(concurrent.futures.as_completed(futures),
                            total=len(chunk), desc=f"   chunk {chunk_num}",
                            ncols=80, leave=False):
                try:
                    res = fut.result()
                    if res:
                        chunk_rows.extend(res)
                    else:
                        failed += 1
                except Exception:
                    failed += 1

            all_rows.extend(chunk_rows)
            done_games += len(chunk)

            # Save checkpoint
            try:
                pd.DataFrame(all_rows).to_parquet(CHECKPOINT_FILE, index=False)
            except Exception as e:
                print(f"   WARNING: Checkpoint save failed ({e}). Data is still in memory.")

            # Update state
            elapsed   = time.time() - t_start
            rate      = done_games / elapsed if elapsed > 0 else 0
            remaining = (len(to_run) - done_games) / rate if rate > 0 else -1
            completed_chunks += 1
            save_state({
                "completed_chunks": completed_chunks,
                "total_games_target": len(selected_df),
                "games_processed_this_run": done_games,
                "games_processed_total": len(processed_ids) + done_games,
                "features_rows": len(all_rows),
                "last_chunk_saved": datetime.now().isoformat(),
                "eta": fmt_eta(remaining),
                "failed_games": failed,
            })

            print(f"   Checkpoint saved | rows={len(all_rows)} | ETA: {fmt_eta(remaining)}")

    final_df = pd.DataFrame(all_rows)
    final_df.to_csv(FEATURES_CSV, index=False)
    print(f"\n   Done! {len(final_df)} feature rows -> {FEATURES_CSV}")
    return final_df


# -------------------------------------------------
# Model training
# -------------------------------------------------

def train_models(df: pd.DataFrame):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    print("\n[3/3] Training Models")

    # 1. Split ALL games first (70% Train, 15% Val, 15% Test)
    games = df["game_id"].unique()
    rng = np.random.default_rng(42)
    rng.shuffle(games)
    n = len(games)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    train_games = set(games[:n_train])
    val_games = set(games[n_train:n_train + n_val])
    test_games = set(games[n_train + n_val:])

    train_raw = df[df["game_id"].isin(train_games)]
    val_df = df[df["game_id"].isin(val_games)].copy()
    test_df = df[df["game_id"].isin(test_games)].copy()

    # 2. Filter training set: clean-vs-clean (0) and assisted >= 25% (1)
    mask_train = ((train_raw["assist_rate"] == 0.0) & (train_raw["is_clean_vs_clean"] == True)) | (train_raw["assist_rate"] >= 0.25)
    train_df = train_raw[mask_train].copy()
    train_df["label"] = (train_df["assist_rate"] >= 0.25).astype(int)

    mask_val = ((val_df["assist_rate"] == 0.0) & (val_df["is_clean_vs_clean"] == True)) | (val_df["assist_rate"] >= 0.25)
    val_labeled = val_df[mask_val].copy()
    val_labeled["label"] = (val_labeled["assist_rate"] >= 0.25).astype(int)

    mask_test = ((test_df["assist_rate"] == 0.0) & (test_df["is_clean_vs_clean"] == True)) | (test_df["assist_rate"] >= 0.25)
    test_labeled = test_df[mask_test].copy()
    test_labeled["label"] = (test_labeled["assist_rate"] >= 0.25).astype(int)

    print(f"   Trainable rows: {len(train_df)} ({train_df['label'].sum()} cheat | {(train_df['label'] == 0).sum()} clean)")
    print(f"   Validation pool: {len(val_df)} rows | Test pool: {len(test_df)} rows (all assist tiers preserved)")

    features = [f for f in ENGINE_FEATURE_NAMES if f in df.columns]
    X_tr,  y_tr  = train_df[features], train_df["label"]
    X_val, y_val = val_labeled[features], val_labeled["label"]
    X_te,  y_te  = test_labeled[features], test_labeled["label"]

    # Sanity check
    y_shuf = np.random.default_rng(42).permutation(y_tr)
    m_shuf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", random_state=42))
    m_shuf.fit(X_tr, y_shuf)
    shuf_auc = roc_auc_score(y_val, m_shuf.predict_proba(X_val)[:, 1])
    print(f"   Shuffled-label AUC: {shuf_auc:.4f}  (expect ~0.50)")

    # Monotonic constraints: +1 for accuracy/match metrics, -1 for loss/blunder metrics, 0 for neutral
    cst_map = {
        "cem_top1": 1, "cem_top3": 1, "acpl_tense": -1, "utility_loss": -1, "pwas_8": 1,
        "non_trivial_top3_match": 1, "longest_top3_streak": 1, "only_move_match_rate": 0,
        "top1_match": 1, "acpl": -1, "blunder_rate": -1, "elo": 0
    }
    monotonic_cst = [cst_map.get(f, 0) for f in features]

    candidates = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        ),
        "gradient_boosting_monotone": HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=200,
            l2_regularization=5.0,
            class_weight="balanced",
            monotonic_cst=monotonic_cst,
            random_state=42
        ),
    }

    best_name, best_model, best_val_auc = None, None, -1.0
    for name, model in candidates.items():
        model.fit(X_tr, y_tr)
        val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        print(f"   {name:<26}  Val AUC = {val_auc:.4f}")
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_name    = name
            best_model   = model

    test_auc = roc_auc_score(y_te, best_model.predict_proba(X_te)[:, 1])
    print(f"\n   Best: {best_name}  |  Test AUC = {test_auc:.4f}")

    # Run player simulator to calibrate 1% FPR threshold and aggregation
    from tests.evaluate_model import tune_aggregation_and_threshold, evaluate_test_set
    best_agg, th_1, th_2 = tune_aggregation_and_threshold(val_df, best_model, features)
    results = evaluate_test_set(test_df, best_model, features, best_agg, th_1, th_2)

    bundle = {
        "model":          best_model,
        "features":       features,
        "name":           best_name,
        "depth":          config.ENGINE_DEPTH,
        "max_elo":        config.MAX_ELO,
        "val_auc":        best_val_auc,
        "test_auc":       test_auc,
        "aggregation":    best_agg,
        "threshold_1pct": th_1,
        "threshold_2pct": th_2,
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"\n   Saved -> {MODEL_PATH}")

    # Also save artifact splits for testing
    art_dir = os.path.join(config.BASE_DIR, "tests", "artifacts")
    os.makedirs(art_dir, exist_ok=True)
    val_df.to_csv(os.path.join(art_dir, "val_set.csv"), index=False)
    test_df.to_csv(os.path.join(art_dir, "test_set.csv"), index=False)
    print(f"   Saved full test and val sets to {art_dir}/")

    return best_model, val_df, test_df


# -------------------------------------------------
# Entry point
# -------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Fair Square -- local crash-safe trainer")
    parser.add_argument("--dataset",      default="dataset.csv",  help="Path to dataset CSV")
    parser.add_argument("--max-games",    type=int, default=5000, help="Max games to sample")
    parser.add_argument("--workers",      type=int, default=4,    help="Parallel worker processes")
    parser.add_argument("--chunk-size",   type=int, default=150,  help="Games per checkpoint chunk")
    parser.add_argument("--seed",         type=int, default=42,   help="Random seed")
    parser.add_argument("--extract-only", action="store_true",    help="Stop after feature extraction")
    parser.add_argument("--train-only",   action="store_true",    help="Skip extraction, train from saved features")
    parser.add_argument("--reset",        action="store_true",    help="Delete checkpoint and start fresh")
    args = parser.parse_args()

    if args.reset:
        backup_dir = os.path.join(DATA_DIR, "backups")
        os.makedirs(backup_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backed_up = []
        for src, name in [(CHECKPOINT_FILE, "features_checkpoint"), (STATE_FILE, "train_state"), (FEATURES_CSV, "engine_features")]:
            if os.path.exists(src):
                ext = os.path.splitext(src)[1]
                dst = os.path.join(backup_dir, f"{name}_{ts}{ext}")
                shutil.copy2(src, dst)
                backed_up.append(dst)
                os.remove(src)
        if backed_up:
            print(f"[SAFEGUARD] Backed up previous checkpoint files to {backup_dir}/ before resetting:")
            for b in backed_up:
                print(f"   -> {b}")
        print("Reset complete. Starting fresh.\n")

    print("=" * 60)
    print("  Fair Square -- Local Training Pipeline")
    print("=" * 60)

    state = load_state()
    if state:
        print(f"\n  Resuming previous run:")
        print(f"    Games processed : {state.get('games_processed_total', '?')}")
        print(f"    Feature rows    : {state.get('features_rows', '?')}")
        print(f"    Last saved      : {state.get('last_chunk_saved', '?')}")

    if not args.train_only:
        selected_df = load_dataset_stratified(args.dataset, args.max_games, args.seed)
        features_df = run_extraction(selected_df, workers=args.workers, chunk_size=args.chunk_size)
    else:
        if not os.path.exists(FEATURES_CSV):
            print(f"ERROR: {FEATURES_CSV} not found. Run without --train-only first.")
            sys.exit(1)
        print(f"\nLoading saved features from {FEATURES_CSV}...")
        features_df = pd.read_csv(FEATURES_CSV)
        print(f"   Loaded {len(features_df)} rows.")

    if args.extract_only:
        print("\nExtraction done. Stopping (--extract-only).")
        return

    train_models(features_df)

    print("\n" + "=" * 60)
    print("  All done!")
    print(f"  Model : {MODEL_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
