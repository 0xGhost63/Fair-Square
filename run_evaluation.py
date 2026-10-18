"""Standalone evaluation runner — loads engine_features.csv, splits it,
and runs the full Player Simulator evaluation with charts.

Usage:
    ./ghost/bin/python run_evaluation.py
"""
import os, sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.features import ENGINE_FEATURE_NAMES
from tests.evaluate_model import tune_aggregation_and_threshold, evaluate_test_set

FEATURES_CSV = "data/engine_features.csv"
MODEL_PATH   = "models/cheat_model.joblib"
REPORTS_DIR  = "tests/reports"

def main():
    # ── Load features ──────────────────────────────────────────────
    print(f"Loading {FEATURES_CSV}...")
    df = pd.read_csv(FEATURES_CSV)
    print(f"  {len(df)} rows loaded.")

    # ── Same 70/15/15 split as train_local.py (seed=42) ────────────
    games = df["game_id"].unique()
    rng = np.random.default_rng(42)
    rng.shuffle(games)
    n = len(games)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    val_games = set(games[n_train:n_train + n_val])
    test_games = set(games[n_train + n_val:])

    val_df = df[df["game_id"].isin(val_games)].copy()
    test_df = df[df["game_id"].isin(test_games)].copy()

    print(f"  Val  : {len(val_df)} rows | Test : {len(test_df)} rows (all assist tiers preserved)")

    # ── Load model ─────────────────────────────────────────────────
    print(f"\nLoading model from {MODEL_PATH}...")
    bundle   = joblib.load(MODEL_PATH)
    model    = bundle["model"]
    features = bundle["features"]
    print(f"  Model  : {bundle['name']}")
    print(f"  Val AUC: {bundle.get('val_auc', 'N/A')}")
    print(f"  Test AUC: {bundle.get('test_auc', 'N/A')}")

    # ── Run evaluation ─────────────────────────────────────────────
    print("\n" + "=" * 75)
    print("  Tuning aggregation method on Validation set...")
    print("=" * 75)
    best_agg, th_1, th_2 = tune_aggregation_and_threshold(val_df, model, features)

    print("\n" + "=" * 75)
    print("  Evaluating on Test set (1000 bootstraps)...")
    print("=" * 75)
    results = evaluate_test_set(test_df, model, features, best_agg, th_1, th_2)

    # ── Print report location ──────────────────────────────────────
    print(f"\nReports saved to {REPORTS_DIR}/")
    for f in os.listdir(REPORTS_DIR):
        path = os.path.join(REPORTS_DIR, f)
        size = os.path.getsize(path)
        print(f"  {f}  ({size:,} bytes)")

if __name__ == "__main__":
    main()
