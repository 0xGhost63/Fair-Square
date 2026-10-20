# Fair Square — Chess Cheat Detector

A high-precision, leak-free anti-cheat analysis system and Flask web application that estimates whether a Chess.com player exhibits patterns of computer assistance across their recent games (10 to 100, selectable).

Fair Square extracts **information-theoretic decision metrics, engine accuracy, and move-time dynamics** from move 11 onwards using Stockfish 16 MultiPV 3, and passes them to a domain-monotonic gradient boosted classifier calibrated to operate at a strict **$\le 0.1\%$ Clean False Positive Rate**.

---

## What the Model Looks At

Rather than relying purely on global average centipawn loss (which washes out selective cheaters), Fair Square evaluates games across 12 leak-free features:

1. **Shannon Decision Entropy & Complexity-Weighted Engine Match (`cem_top1`, `cem_top3`)**:
   In complex middlegames with 30+ legal moves and high decision entropy ($H_i > 1.8$), finding Stockfish's top move requires grandmaster-level calculation. Moves are weighted by the entropy of the engine's candidate evaluation distribution, heavily rewarding finding top moves in razor-sharp positions while ignoring trivial choices.
2. **Tense-Phase Centipawn Loss (`acpl_tense`)**:
   ACPL calculated strictly in undecided, non-trivial positions (eval between $-150\text{ cp}$ and $+150\text{ cp}$), excluding direct recaptures. Clean intermediate players naturally blunder when the position is tense, whereas engine users maintain near-zero error.
3. **Non-Linear Utility Loss (`utility_loss`)**:
   Raw centipawns distort statistics when an engine blunders in an already won position (+8.0 to +4.0). Evaluations are converted into winning probabilities via a sigmoid function $W(v) = \frac{1}{1 + 10^{-v / 400}}$, measuring the true winning-chance drop per move.
4. **Peak 8-Move Window Anomaly Scan (`pwas_8`)**:
   Catches selective/partial cheaters who play normally for 30 moves and consult the engine only during critical 5-to-10 move tactical sequences. Computes the maximum accuracy over any rolling 8-move window in the game.
5. **Consistency & Blunder Suppression (`longest_top3_streak`, `blunder_rate`, `acpl`)**:
   Measures consecutive top-3 engine streaks, blunder frequency ($> 200\text{ cp}$ loss), and overall centipawn loss.
6. **Elo Normalization (`elo`)**:
   Normalizes expectations so higher-rated players are expected to play more accurate moves than lower-rated players.
7. **Clock Usage & Dynamics (Optional / Streaming)**:
   Analyzes thinking-time uniformity ($CV(T)$) and correlation between move time and position difficulty ($\rho_{T, H}$).

---

## Why Ratings Are Limited to 2000

Master and grandmaster play ($2200+$ Elo) naturally approaches engine accuracy in tactical positions, making assistance harder to isolate without deep multi-game behavioral profiling. Restricting the application to players rated $\le 2000$ eliminates high-master ambiguity and allows the model to enforce a strict $\le 0.1\%$ false positive rate.

---

## How the Suspicion Score is Produced

1. **Game Fetching**: The last $N$ rated standard games with clock data are streamed from the public Chess.com API.
2. **Move Analysis**: Stockfish 16 evaluates each game in parallel across multi-core worker processes (depth 12, Threads=1, Hash=32MB).
3. **Monotonic Scoring**: An optimized `HistGradientBoostingClassifier` trained with **Domain Monotonic Constraints** (ensuring higher accuracy never decreases suspicion, and higher blunders never increase suspicion) scores each game.
4. **Outlier-Aware Aggregation**: Per-game probabilities are aggregated using a **Hybrid Peak** metric ($50\%\text{ mean} + 50\%\text{ 85th percentile}$), preventing a single cheated game from being diluted by 20 clean games.
5. **Sequential Bayesian Evidence Accumulator**: Accumulates evidence across all $N$ games via Log-Likelihood Ratios (LLR) with a conservative prior ($\pi_0 = 0.01$), yielding a calibrated posterior confidence score.
6. **Calibrated Verdict**:
   * **Low Suspicion**: Consistent with verified clean human play ($< 0.1\%$ false alarm rate).
   * **Moderate Variation**: Inconclusive variation within normal human bounds.
   * **Elevated Anomaly**: Statistically significant computer assistance indicator operating at the calibrated 1% FPR boundary.

---

## Benchmark Performance

Evaluated via `PlayerSimulator` across 1,000 bootstrap iterations on an unseen test set (366 clean-vs-clean games, 728 clean sides, all partial assist tiers preserved):

| Metric | Result | Target Benchmark |
| :--- | :--- | :--- |
| **Clean Player False Positive Rate** | **0.06%** (95% CI: `[0.00%, 0.14%]`) | $\le 1.00\%$ |
| **Full Cheater Recall (70%–100% assist)** | **100.0%** | $\ge 95.0\%$ |
| **Full Cheater Recall (50%–70% assist)** | **85.4%** | $\ge 80.0\%$ |
| **Full Cheater Recall (30%–50% assist)** | **79.5%** | $\ge 70.0\%$ |
| **Partial Cheater Recall (Mixed tiers)** | **46.6%** (at 0.06% FPR) | Sensitive audit |
| **Player-Level AUC** | **0.9716** | State-of-the-art |

---

## Project Structure

```
Fair-Square/
├── app.py                      # Flask web server and streaming JSON API
├── config.py                   # Central configuration (paths, depths, limits)
├── kaggle_pipeline.py          # End-to-end training pipeline for Kaggle (4 vCPUs)
├── train_local.py              # Crash-safe local trainer with checkpointing
├── run_evaluation.py           # Standalone player simulator & benchmark runner
├── dataset.csv                 # Clean move-level Maia ground-truth dataset
│
├── src/
│   ├── engine.py               # Stockfish 16 MultiPV 3 analyzer & Shannon entropy
│   ├── features.py             # 12-feature mathematical extractor (CEM, PWAS, tense ACPL)
│   ├── predict.py              # Multiprocess worker pool & Bayesian evidence aggregator
│   └── chesscom.py             # Chess.com public API streamer and PGN parser
│
├── models/
│   └── cheat_model.joblib      # Calibrated production model bundle with thresholds
│
├── templates/ & static/        # Neo-brutalist web interface with live streaming progress
├── tests/
│   ├── evaluate_model.py       # PlayerSimulator with bootstrap confidence intervals
│   └── reports/                # Evaluation charts (ROC/PR curves, recall matrices)
└── gameplan.md                 # Master mathematical engineering blueprint
```

---

## Installation & Setup

### Prerequisites
* Python 3.10 or higher
* Stockfish chess engine (version 16 or newer recommended)

### Linux Setup

1. **Install Stockfish**:
   ```bash
   # Arch Linux / Manjaro:
   sudo pacman -S stockfish

   # Debian / Ubuntu:
   sudo apt update && sudo apt install -y stockfish

   # Fedora:
   sudo dnf install stockfish
   ```

2. **Clone & Virtual Environment**:
   ```bash
   git clone git@github.com:0xGhost63/Fair-Square-Prototype.git Fair-Square
   cd "Fair Square"
   python3 -m venv ghost
   source ghost/bin/activate
   pip install -r requirements.txt
   ```

3. **Run Web Application**:
   ```bash
   ./ghost/bin/python app.py
   ```
   Open `http://127.0.0.1:8000` in your browser.

---

## Training & Evaluation

* **Train locally from saved features**:
  ```bash
  ./ghost/bin/python train_local.py --train-only
  ```
* **Run Player Simulator evaluation**:
  ```bash
  ./ghost/bin/python run_evaluation.py
  ```
* **Run full extraction & training on Kaggle (5,000 games across 4 cores)**:
  ```bash
  python kaggle_pipeline.py --max-games 5000 --workers 4
  ```
