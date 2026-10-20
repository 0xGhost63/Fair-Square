# Fair Square — How It All Works (Plain English Edition)

> A complete beginner-friendly walkthrough of the codebase, from dataset to suspicion score.

---

## The Big Picture

Fair Square is a web app that looks at a Chess.com player's recent games and asks:
**"Do these games look like a human played them, or does something feel off?"**

It does not look at the player's account age or chat logs.
It **only** looks at the moves themselves — and compares them to what a chess engine (Stockfish) would have played across different levels of position complexity.

The full journey looks like this:

```
User types username
       ↓
App fetches their recent games from Chess.com
       ↓
Stockfish 16 analyses every move (Depth 12, MultiPV 3)
       ↓
Information-theoretic and engine features are extracted
       ↓
Monotonic Gradient Boosting model scores each game (0–100%)
       ↓
Scores are aggregated via Hybrid Peak + Bayesian Evidence Accumulation
       ↓
Calibrated verdict & suspicion metrics shown on screen
```

---

## Part 1 — The Dataset (Training Data)

Before the app can detect anything, a **model** needs to be trained.
To train it, we need examples of **clean games** and **cheated games**.

### Where does the data come from?

The dataset (`dataset.csv`) contains ~49,000 chess games (~97,000 player sides) originating from the ACM SIGKDD *ChessFraud* benchmark.
Both the clean moves and the non-cheated moves of assisted players were generated from the **Maia Chess** neural network. This ensures the model learns true Stockfish assistance patterns rather than superficial human-vs-synthetic noise.

Each side contains a `"Liste cheat"` string (from move 11 onwards):
- `0` = that move was played by Maia (human-like baseline)
- `1` = that move was played by Stockfish (engine assistance)

### How is "cheating" defined for training?

We calculate an **assist rate** per player per game:

```
assist_rate = (number of 1s in the cheat string) / (total moves)
```

- `assist_rate == 0.0` & `is_clean_vs_clean == True` → **Clean** (labeled 0)
- `assist_rate >= 0.25` → **Cheater** (labeled 1)
- Validation and Test sets preserve **all** assist tiers (`10-30%`, `30-50%`, `50-70%`, `70-100%`) so we can measure partial cheater detection realistically.

---

## Part 2 — How Moves Are Analysed

### What does Stockfish tell us per move?

For every move (starting from move 11, skipping memorised openings), Stockfish evaluates the position with MultiPV 3 (top-3 candidate moves):

| Question | Answer stored as |
|---|---|
| What's the best score in this position? | `score_cp` |
| Is the game already decided ($\pm 600\text{ cp}$)? | `is_decided` (True/False) |
| Is there only one viable move here? | `is_only_move` (True/False) |
| Was the played move a simple recapture? | `is_recapture` (True/False) |
| Is this a genuinely tricky position? | `is_non_trivial` (True/False) |
| Did the player play Stockfish's #1 move? | `matches_top1` (True/False) |
| Did the player play one of Stockfish's top 3? | `matches_top3` (True/False) |
| How many centipawns did the player lose? | `loss_cp` (0–300) |
| How complex/sharp is this decision? | `entropy` ($H_i$, Shannon Decision Entropy) |

> **Key insight (Shannon Decision Entropy):** If Stockfish says three moves have evaluations $+0.30, +0.28, +0.25$, the position is tactically complex ($H_i > 1.5$). Finding the exact #1 move requires deep calculation. If move #1 is $+3.5$ and move #2 is $-1.0$, the decision is obvious ($H_i \approx 0$).

---

## Part 3 — Feature Extraction (The 12 Numbers)

After running Stockfish on all moves in a game, we summarise the data into a **12-feature vector**:

| Feature | What it measures | Why it matters |
|---|---|---|
| `cem_top1` | Complexity-weighted Top-1 match rate | Finding #1 moves in razor-sharp positions is extremely rare for humans |
| `cem_top3` | Complexity-weighted Top-3 match rate | Overall engine agreement in complex branching situations |
| `acpl_tense` | Centipawn loss strictly in positions between $-150$ and $+150\text{ cp}$ | Intermediate humans blunder in tense positions; engine users keep error near zero |
| `utility_loss` | Sigmoid-transformed win-probability drop $W(v)$ | Measures actual drop in winning chances rather than raw centipawn swings |
| `pwas_8` | Peak 8-move sliding window anomaly score | Catches partial cheaters who only use Stockfish for 5–8 crucial moves |
| `non_trivial_top3_match` | Top-3 match rate on tricky, non-forced positions | Standard engine alignment on non-obvious moves |
| `longest_top3_streak` | Longest consecutive streak of top-3 engine moves | Cheaters often go on long unbroken runs of engine accuracy |
| `only_move_match_rate` | Accuracy on forced positions with only one legal/good move | Distinguishes routine forced moves from creative moves |
| `top1_match` | Overall % of moves matching Stockfish #1 | Global agreement benchmark |
| `acpl` | Average Centipawn Loss across all non-decided moves | Overall quality drop per move |
| `blunder_rate` | % of moves that lost $200+\text{ cp}$ | Cheaters almost never blunder |
| `elo` | The player's Elo rating | Normalizes expectations (a 1900 plays better than an 1100) |

---

## Part 4 — Training the Model

### 1. Leak-Free Game-Level Split
The data is split strictly by `game_id` (70% Train, 15% Validation, 15% Test). No game or position can ever appear in multiple splits.

### 2. Domain Monotonic Constraints
To prevent trees from learning spurious noise (e.g. "blundering more makes you look like a cheater"), the `HistGradientBoostingClassifier` is trained with **monotonic direction constraints**:
* Accuracy and streak metrics are constrained to **$+1$** (higher accuracy can never decrease cheat probability).
* Centipawn loss and blunder metrics are constrained to **$-1$** (higher error can never increase cheat probability).

### 3. Verification Baseline
Before trusting any model, we run a **shuffled-label test**: labels are randomly permuted. If the model scores $\approx 0.50$ AUC on scrambled labels, the features are genuine signals free of artificial data leakage.

---

## Part 5 — Live Analysis & Scoring

When you analyze a username in the web interface:

1. **API Streaming**: Up to $N$ recent rated standard games with clock data are downloaded from Chess.com.
2. **Parallel Stockfish Evaluation**: Moves are evaluated in parallel worker processes at depth 12.
3. **Per-Game Probability**: The trained monotonic model evaluates each game and outputs a probability ($0\%\dots 100\%$).
4. **Outlier-Aware Hybrid Peak**:
   ```python
   suspicion = 0.5 * mean(probs) + 0.5 * percentile(probs, 85)
   ```
   This prevents a cheater who only cheated in 3 out of 20 games from being diluted into looking clean.
5. **Sequential Bayesian Evidence Accumulator**:
   Computes sequential Log-Likelihood Ratios across all games with a prior cheating prevalence of $\pi_0 = 0.01$. This yields a posterior `bayes_confidence` score to prevent single-game statistical flukes from flagging clean players.

---

## Part 6 — Calibrated Verdicts

Verdicts are calibrated against the test set operating at a **$0.06\%$ False Positive Rate**:

| Metric Level | Verdict | Meaning |
|---|---|---|
| Below 35% | **Low suspicion** | Consistent with clean human play ($< 0.1\%$ false alarm risk). |
| 35% – Threshold | **Moderate variation** | Normal human variation; inconclusive. |
| Above Threshold ($\ge 70\%$) | **Elevated anomaly** | Statistically significant anomaly indicator for arbiter review. |

---

## Part 7 — Configuration Reference (`config.py`)

| Constant | Value | Description |
|---|---|---|
| `ENGINE_DEPTH` | 12 | Stockfish search depth per move |
| `SKIP_OPENING_MOVES` | 10 | Plies skipped to exclude memorised opening book |
| `MAX_EVAL_CP` | 600 | Decided positions beyond $\pm 600\text{ cp}$ are excluded |
| `ONLY_MOVE_GAP_CP` | 75 | Centipawn gap to top-2 to designate an "only-move" |
| `MAX_MOVE_LOSS_CP` | 300 | Maximum centipawn loss cap per move |
| `MIN_MOVES` | 15 | Minimum plies required after the opening |
| `MAX_ELO` | 2000 | Upper rating threshold for supported analysis |
| `CACHE_SECONDS` | 600 | Result caching window for repeat lookups |
