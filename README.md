<div align="center">

# Fair Square: A Chess.com Fair-Play Analyzer

**Fast, local Chess.com fair-play & cheat-detection web app powered by Stockfish and a Hybrid Engine + Timing Neural Network.**

[![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.x-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![NumPy](https://img.shields.io/badge/NumPy-2.x-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![SQLite](https://img.shields.io/badge/SQLite-WAL%20Cache-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://www.sqlite.org/)

[![Stockfish](https://img.shields.io/badge/Stockfish-UCI%20Engine-333333?style=for-the-badge&logo=chessdotcom&logoColor=white)](https://stockfishchess.org/)
[![Chess.com API](https://img.shields.io/badge/Chess.com-Public%20API-81B64C?style=for-the-badge&logo=chessdotcom&logoColor=white)](https://www.chess.com/news/view/published-data-api)
[![HTML5](https://img.shields.io/badge/HTML5-Jinja2-E34F26?style=for-the-badge&logo=html5&logoColor=white)](https://developer.mozilla.org/en-US/docs/Web/HTML)
[![CSS3](https://img.shields.io/badge/CSS3-Smoked%20Glass-1572B6?style=for-the-badge&logo=css3&logoColor=white)](https://developer.mozilla.org/en-US/docs/Web/CSS)
[![JavaScript](https://img.shields.io/badge/JavaScript-Vanilla%20%2B%20SSE-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)](https://developer.mozilla.org/en-US/docs/Web/JavaScript)
[![WebGL](https://img.shields.io/badge/WebGL-Shaders-990000?style=for-the-badge&logo=webgl&logoColor=white)](https://get.webgl.org/)
[![Chart.js](https://img.shields.io/badge/Chart.js-4.4-FF6384?style=for-the-badge&logo=chartdotjs&logoColor=white)](https://www.chartjs.org/)
[![Groq](https://img.shields.io/badge/Groq-AI%20Summary%20(Optional)-F55036?style=for-the-badge&logo=openai&logoColor=white)](https://groq.com/)

</div>

---

## What It Does

Fair Square pulls a player's recent Chess.com games, runs multi-worker Stockfish analysis (top-5 MultiPV + move accuracy), and feeds both **tactical precision** and **move timing (EMT)** into a pre-trained **Conv1D + LSTM** neural network (`modules/fairplay/models/analysedGame.h5`) to estimate statistical suspicion.

- **Web Dashboard (`app.py`)**: Clean Chess.com Smoked-Glass UI with live Server-Sent Events (SSE) progress, ACPL / Top-1% / Blunder Rate metrics, interactive Chart.js graphs, and optional plain-English AI summaries via Groq.
- **High-Speed SQLite Cache (`cache/fairsquare_cache.db`)**: WAL-mode SQLite database caching parsed Chess.com archives, per-game Stockfish evaluations, and recent reports so repeat lookups load in milliseconds.
- **Batched Inference & Warm Engine Pool**: Pre-compiled `@tf.function` batched TensorFlow inference and persistent Stockfish worker processes tuned to your CPU threads.

> [!WARNING]
> The underlying neural network was trained on Lichess data. Statistical suspicion is a screening signal (~50% calibrated around a 1% false-positive rate), **not** proof of cheating. High scores warrant manual review rather than automatic conclusions.

---

## Screenshots

| Main Dashboard | Configuration Controls |
| :---: | :---: |
| ![Main Dashboard](static/ss/main_page.png) | ![Configuration Controls](static/ss/configs.png) |

| Live Analysis Progress | Suspicion Report & AI Summary |
| :---: | :---: |
| ![Live Analysis Progress](static/ss/processing.png) | ![Suspicion Report and AI Summary](static/ss/sample_output1.png) |

<div align="center">

**Statistical Review Charts**

![Statistical Review Charts](static/ss/sample_output2.png)

</div>

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Web Server & Streaming** | Python `3.11-3.13`, Flask (`threaded=True`), Server-Sent Events (SSE) |
| **ML & Engine Analysis** | TensorFlow / Keras (Conv1D + LSTM), NumPy, Stockfish (UCI), `python-chess` |
| **Database & Data** | SQLite (WAL + `WITHOUT ROWID` + mmap), Chess.com Public API |
| **Frontend** | Jinja2, Vanilla JS, CSS3 (Smoked Glass), WebGL shaders, Chart.js, Lottie |
| **Optional AI** | Groq Chat Completions API (`GROQ_API_KEY`) |

---

## Setup & Installation

### Prerequisites
- **Python 3.11 - 3.13** *(recommended: 3.11 or 3.12 for TensorFlow compatibility)*
- **Git**

### Linux / macOS

1. **Clone the repository**
   ```bash
   git clone https://github.com/0xGhost63/Fair-Square.git
   cd Fair-Square
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **(Optional) Configure `.env` for Groq AI Summaries**
   ```bash
   cp .env.example .env
   # Add GROQ_API_KEY=your_key_here to .env if you want AI report summaries
   ```

4. **Start the Web App**
   ```bash
   ./start
   # or: .venv/bin/python app.py
   ```
   Open **http://localhost:8000** in your browser.

### Windows (PowerShell / Command Prompt)

1. **Clone the repository**
   ```powershell
   git clone https://github.com/0xGhost63/Fair-Square.git
   cd Fair-Square
   ```

2. **Create a virtual environment and install dependencies**
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   *(If PowerShell blocks script execution, run `.\.venv\Scripts\activate.bat` in Command Prompt instead.)*

3. **(Optional) Configure `.env` for Groq AI Summaries**
   ```powershell
   copy .env.example .env
   # Open .env and add: GROQ_API_KEY=your_key_here
   ```

4. **Start the Web App**
   ```powershell
   .\.venv\Scripts\python.exe app.py
   ```
   Open **http://localhost:8000** in your browser.

> [!NOTE]
> The repository bundles `stockfish-x86_64-bmi2` for Linux x86-64 (BMI2) systems, so `conf/config.toml` defaults to `update = false`. If you are running on **Windows**, **macOS**, or a Linux CPU without BMI2 support, set `update = true` under `[stockfish]` in `conf/config.toml` before starting the app so it automatically downloads the matching Stockfish binary (`BMI2` / `modern` / standard) on first run.

---

## Configuration

Main backend settings live in [`conf/config.toml`](conf/config.toml) (see [`conf/config.example.toml`](conf/config.example.toml) for all options and comments):

```toml
[stockfish]
threads = 2          # Fallback config value (web UI defaults to CPU core count, 1-16)
memory = 1024        # Total hash memory budget in MB (shared across Stockfish workers)
nodes = 350000       # Default search nodes per position (UI slider: 50k-1M)
update = false       # Bundled stockfish-x86_64-bmi2 is used when false; set true to auto-download

[chesscom]
start_date = ""      # "YYYY/MM" (empty = 1 year ago)
end_date = ""        # "YYYY/MM" (empty = current month)
time_control = "rapid"
max_games = 200

[analysis]
min_ply = 18         # Skip games shorter than 18 half-moves
max_ply = 144        # Skip games longer than 144 half-moves

[model.basic]
file = "modules/fairplay/models/basicGame.h5"

[model.analysed]
file = "modules/fairplay/models/analysedGame.h5"
```

> [!TIP]
> In the web dashboard, the **Games** slider defaults to `50` (optimal screening sample: `30-50` games of `20-60` moves / `18-144` ply with clock data), **Time Control** defaults to `all`, **Nodes** defaults to `stockfish.nodes` (`350,000`), and **Threads** defaults to your detected CPU cores (capped at `16`). The `stockfish.memory` budget (`1024` MB) is automatically divided across active Stockfish workers (up to `128` MB per worker, or `256` MB at `750k+` nodes), so keep it under ~40% of free RAM.

Optional environment variables (via `.env`):
- `PORT`: Web server port (default: `8000`)
- `GROQ_API_KEY`: Enables plain-English AI report summaries
- `GROQ_MODEL`: Override Groq model (default: `openai/gpt-oss-20b`)

---

## Interpreting Scores

| Suspicion Score | Verdict | Meaning |
| :---: | :--- | :--- |
| **0 - 34%** | `LOW SUSPICION` | Play & timing look normal |
| **35 - 49%** | `MODERATE / WATCH` | Slightly elevated tactical/timing consistency |
| **50 - 69%** | `ELEVATED SUSPICION` | Crosses the ~1% FPR threshold; worth reviewing |
| **70 - 100%** | `HIGH SUSPICION` | Strong engine-like move & timing patterns |

---

## Credits & License

- **Contributors**: [x-AR2](https://github.com/x-AR2), [hamza486245-art](https://github.com/hamza486245-art), and [asad031-031](https://github.com/asad031-031)
- **Powered by**: [Stockfish](https://stockfishchess.org/), [python-chess](https://python-chess.readthedocs.io/), [TensorFlow](https://www.tensorflow.org/), and the [Chess.com Public API](https://www.chess.com/news/view/published-data-api)
- **License**: **AGPL-3.0**

in