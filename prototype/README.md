# Fair Square — Prototype Lab (PvP, Anomaly Board & XAI)

This folder contains the **experimental prototype** for Fair Square, completely decoupled from the production application.

---

## Added Prototype Features

### 1. ♟️ Interactive Move-by-Move Anomaly Board
* **Visual Chessboard**: In any game results table, click the **"♟️ Inspect"** button to open an interactive modal with a full 64-square chessboard.
* **Color-Coded Move Badges**:
  * 🔴 **Flashing Red/Pink**: Anomaly Move (Stockfish #1 move played with 0 CP loss in sharp positions with Shannon Entropy $H_i \ge 1.2$).
  * 🟡 **Yellow**: Forced Move or Direct Recapture.
  * 🟢 **Green**: Natural Human Inaccuracy.
  * 🟠 **Orange**: Tactical Blunder ($\ge 200\text{ CP}$ loss).
* **Live Telemetry Card**: For every single move, inspects:
  * Move notation & turn (e.g. `19. ... Qf6`)
  * Stockfish 16 Evaluation (e.g. `+0.42`)
  * Centipawn Loss (e.g. `0 CP`)
  * Shannon Decision Entropy $H_i$ (e.g. `1.84 - High Complexity`)
  * Plain-English explanation.
* **Navigation Controls**: First `|◀`, Prev `◀`, Next `▶`, Last `▶|`, Auto-Play toggle `▶ Play / ⏸ Pause`, plus **Left / Right Arrow Key** keyboard navigation.

### 2. 🔍 Explainable AI (XAI) Feature Waterfall Attribution
* Transparent, bar-chart breakdown showing the exact factors driving the suspicion score away from the clean human baseline ($5.0\%$):
  * **Stockfish Top-1 Agreement** (+% impact)
  * **Centipawn Loss Accuracy** (+% impact)
  * **Blunder Suppression** (+% impact)
  * **Bayesian Multi-Game Compounding** (+% impact)
* Available in both **Single Player Mode** and **Player vs Player Compare Mode**!

### 3. ⚔️ Player vs Player (PvP) Side-by-Side Comparison
* Compare two Chess.com accounts simultaneously with dual streaming progress bars.
* Confrontation dashboard with differential delta card and metric battle bars.

### 4. ☀️ / 🌙 Dark & Light Theme Switcher
* High-contrast Neo-Brutalist themes persisted in `localStorage`.

---

## How to Run the Prototype

Run the prototype independently on port **8050**:

```bash
./ghost/bin/python prototype/app.py
```

Then visit:
```
http://localhost:8050
```
