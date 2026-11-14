# Fair Square / Chess Cheat Detector Frontend Design System
**Extracted from Reference Target:** `https://chesscheatdetector.com/analysis/kgU4rp`  
**Reverse Engineered via REA & CDP Analysis**

---

## 1. Visual & Aesthetic Architecture

The design follows an editorial, warm-tactile "physical paper meets computational rigor" aesthetic. It deliberately avoids generic SaaS dark modes, neon glows, and default Bootstrap/Tailwind looks. Instead, it pairs a warm oatmeal/parchment background with a subtle checkered pattern, crisp typography (Figtree + Inter), and precise color-coded statistical indicators.

### 1.1 Canvas & Spatial Texture
- **Page Background Color:** `#ece6db` (warm parchment/linen tone)
- **Background Texture:** A subtle 96×96px repeating checkerboard pattern using CSS conic gradients:
  ```css
  background-color: var(--background);
  background-image: conic-gradient(
    #3c2d1408 25%,
    transparent 0 50%,
    #3c2d1408 0 75%,
    transparent 0
  );
  background-size: 96px 96px;
  ```
- **Layout Widths & Gutters:**
  - Content container max width: `1240px` (`max-w-310` in 4px scale, `77.5rem`)
  - Horizontal gutters: `clamp(16px, 4vw, 32px)`
  - Card max width for standalone states: `560px` (`max-w-140`)

---

## 2. Design Tokens & Palette

### 2.1 CSS Custom Properties (`:root`)

```css
:root {
  /* Surfaces & Canvas */
  --background: #ece6db;
  --foreground: #1c1e22;
  --emphasis: #15171a;
  --body: #2e3137;
  --secondary-foreground: #3d4047;
  --muted-foreground: #4f5259;
  --subtle: #5c5f66;
  --faint: #7c7871;
  --faded: #b3a999;

  /* Card & Surface Tokens */
  --card: #fffdf9;
  --card-border: #3c2d1412;
  --tile: #f3eee5;
  --surface: #f6f2ea;
  --secondary: #efeae1;
  --selected: #e8e1d4;
  --border: #ddd4c5;
  --input: #d8d0c2;
  --border-strong: #cfc6b6;
  --border-heavy: #c4baa8;
  --divider: #eae4da;
  --footer-background: #e2dbce;

  /* Brand / Action Accents */
  --primary: #24477f;
  --primary-hover: #1c3a6b;
  --primary-foreground: #ffffff;
  --primary-tint: #eef1f6;
  --primary-tint-border: #c9d3e3;
  --primary-tint-foreground: #1f2e48;
  --primary-ink: #1f3d6e;

  /* System Semantics */
  --success: oklch(50% 0.13 150);      /* Crisp forest green */
  --warning: oklch(45% 0.1 70);        /* Deep amber */
  --destructive: oklch(50% 0.18 27);   /* Red */

  /* Chessboard Specific */
  --board-light: #ebddc3;              /* Warm cream wood */
  --board-dark: #8b6b4f;               /* Rich walnut wood */
  --board-highlight: #c6ca3f8a;        /* Translucent olive highlight */

  /* Suspicion Likelihood Scale & Maia Frequencies */
  --level-normal: oklch(56% 0.1 170);     /* Low suspicion / Common move: Emerald/Teal (~#2ea884) */
  --level-unusual: oklch(58% 0.12 80);    /* Moderate / Plausible: Warm amber (~#bfa136) */
  --level-suspicious: oklch(56% 0.16 50); /* Elevated / Uncommon: Warm Coral Orange (~#d97332) */
  --level-critical: oklch(50% 0.19 27);   /* High / Rare move: Crimson Red (~#c83b3b) */
  --no-rating-data: oklch(68% 0.09 225);  /* Sky slate (~#6da6c8) */
  --not-scored: #b8afa3;                  /* Muted parchment grey */

  /* Shadows & Elevation */
  --card-shadow: 0 1px 2px #3c2d140d, 0 4px 10px #3c2d140d, 0 14px 36px #3c2d1414;
  --elevated-shadow: 0 2px 6px #3c2d1414, 0 16px 32px #3c2d141f, 0 32px 64px #3c2d141a;
  --lifted-shadow: 0 2px 4px #3c2d140f, 0 10px 22px #3c2d1414, 0 24px 48px #3c2d141a;
  --board-shadow: 0 0 0 1px rgb(60 45 20 / 0.14), 0 2px 4px rgb(60 45 20 / 0.1), 0 10px 24px rgb(60 45 20 / 0.14);
}
```

### 2.2 Typography Hierarchy
- **Body & Controls Font:** `"Inter", ui-sans-serif, system-ui, sans-serif`
  - Base size: `15px`, line-height: `1.5`, letter-spacing: normal.
- **Headings & Display Figures:** `"Figtree", ui-sans-serif, system-ui, sans-serif`
  - Font weight: `600`, letter-spacing: `-0.02em` (`-0.03em` for extra large metrics).
- **Code & Engine Move Notation:** `ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace`
- **Typographic Scale:**
  - **Giant ML Suspicion Score:** `64px`, `leading-[0.9]`, `tracking-[-0.03em]`, `tabular-nums`, `font-semibold`
  - **Hero Title (`H1`):** `clamp(28px, 4.4vw, 44px)`, `leading-[1.1]`, `font-semibold`
  - **Section Headings (`H2`):** `24px` to `30px`, `tracking-[-0.01em]`, `font-semibold`
  - **Player Name:** `22px`, `font-semibold`
  - **Metric Stat Number:** `24px`, `leading-[1.1]`, `font-semibold`, `tabular-nums`
  - **Metric Stat Label:** `12.5px`, `leading-[1.35]`, `text-muted-foreground`
  - **Metadata Row:** `14px`, `text-muted-foreground`

---

## 3. Structural Component Blueprint

```
+----------------------------------------------------------------------------------------+
| Announcement Banner: "New for Premium: watch a profile... Read what's new ->"          |
+----------------------------------------------------------------------------------------+
| Sticky Navigation Header (90% background + backdrop blur)                              |
| [Fair Square Logo 2x2 board]   [How it works]  [Blog]  [Premium]  [Analyze a game] [Login] |
+----------------------------------------------------------------------------------------+
| MAIN CONTAINER (max-w-[1240px])                                                        |
|                                                                                        |
| Header: "0xGhost63 vs Phillips3600"                          [Share Analysis Button]   |
| Metadata: "Live Chess / 2026.09.12 / White won / 33 moves"                             |
|                                                                                        |
| [ DUAL VERDICT CARDS SECTION (2 columns, auto-fit min 460px) ]                         |
| +------------------------------------+    +------------------------------------+       |
| | WHITE               0xGhost63 1521 |    | BLACK             Phillips3600 1504|       |
| |                                    |    |                                    |       |
| | 78%   Elevated                     |    | 8%    Low                          |       |
| |       ML suspicion score (?)       |    |       ML suspicion score (?)       |       |
| | [======= Progress Meter ========]  |    | [= Progress Meter ===============]  |       |
| |                                    |    |                                    |       |
| | [6-Tile Stats Grid]                |    | [6-Tile Stats Grid]                |       |
| |  - 45% Top Move     - 79% Top 3    |    |  - 43% Top Move     - 61% Top 3    |       |
| |  - 100% Critical    - 15 ACPL      |    |  - 60% Critical     - 39 ACPL      |       |
| |  - 3% Blunder Rate  - 29 Scored    |    |  - 7% Blunder Rate  - 28 Scored    |       |
| |                                    |    |                                    |       |
| | Paragraph explanation of engine-   |    | Paragraph explanation of clean-    |       |
| | like deviations.                   |    | human play.                        |       |
| +------------------------------------+    +------------------------------------+       |
|                                                                                        |
| Notice: "Statistical suspicion only. This is not proof of cheating."                   |
| Multi-game Context Aside: "One game isn't proof..."                 [See Premium]      |
|                                                                                        |
| [ MOVES ACROSS THE GAME TIMELINE ]                                                     |
| Title: "Moves across the game"                                                         |
| Subtitle: "Longer bars sit closer to engine's top choice..."                           |
| Legend: [Common] [Plausible] [Uncommon] [Rare] [Not scored]                            |
| +------------------------------------------------------------------------------------+ |
| | White Name  |  ||||||||||||||||||||||||||||||||||||||||||||||||||||||||            | |
| | Move        |  1          10          20          30                               | |
| | Black Name  |  ||||||||||||||||||||||||||||||||||||||||||||||||||||||||            | |
| +------------------------------------------------------------------------------------+ |
|                                                                                        |
| [ MOVE DEEP-DIVE & INTERACTIVE CHESSBOARD ]                                            |
| +-------------------------+ +----------------------------+ +-------------------------+ |
| | Opening Caption         | | Move 29. Nf6+              | |  Move Notation List     | |
| | [ 8x8 Chessboard ]      | | Engine rank: 1st           | |  1.  e4     e6          | |
| | Move highlight squares  | | Engine move: Nf6+ (played) | |  2.  Nf3    d5          | |
| |                         | | Engine eval: +4.16 White   | |  ...                    | |
| | Caption: Position after | | Centipawn loss: 0          | |  28. Nxd5   Ng3         | |
| | [<- Prev] [Flip] [Next->| | Played at rating: [Rare]   | | >29. Nf6+   Rxf6<       | |
| |                         | | Counted: Yes               | |  ...                    | |
| |                         | | Detailed explanation text  | | (Tip: use <- -> keys)   | |
| +-------------------------+ +----------------------------+ +-------------------------+ |
+----------------------------------------------------------------------------------------+
| FOOTER (border-t border-[#D6CDBE] bg-[#e2dbce])                                        |
| [Fair Square Logo]  "Results are statistical anomalies, not proof of cheating."        |
+----------------------------------------------------------------------------------------+
```

---

## 4. Move Scoring & Visual Encoding Rules

### 4.1 Timeline Bar Heights (`G(e)`)
Bar height represents closeness to the engine's top candidate:
- **Rank 0 (Engine Top Choice):** `100%` height (104px maximum height)
- **Rank 1–2 (Top 3):** `74%` height (`77px`)
- **Rank 3–4 (Top 5):** `52%` height (`54px`)
- **Centipawn loss < 50:** `32%` height (`33px`)
- **Centipawn loss < 150:** `20%` height (`21px`)
- **Outside Top 5 or excluded:** `12%` height (`12px`)

### 4.2 Timeline Bar Colors (`of(e)`)
- If move is excluded (`e.scoringExclusion !== null`): `--not-scored` (`#b8afa3`)
- If game has no rating data (`e.maiaBand === null`): `--no-rating-data` (`oklch(68% 0.09 225)`)
- Otherwise by Maia human frequency band:
  - `Common`: `var(--level-normal)` (Teal/Emerald)
  - `Plausible`: `var(--level-unusual)` (Amber)
  - `Uncommon`: `var(--level-suspicious)` (Coral Orange)
  - `Rare`: `var(--level-critical)` (Crimson Red)

### 4.3 Move Exclusion Badges
- `opening`: `"No — opening book"`
- `forced`: `"No — forced move"`
- `won`: `"No — game already decided"`
- `null`: `"Yes"` (included in mathematical scoring)

---

## 5. In-Progress Pipeline UI Specification

When an analysis is running or streaming, the UI switches to the dedicated 7-stage card:
1. **Queued for processing** (displays queue position if waiting)
2. **Parsing game**
3. **Identifying chess opening**
4. **Analyzing positions with the engine**
5. **Extracting per-move features**
6. **Custom ML scoring**
7. **Generating report**

- **Active step indicator:** Animated expanding pulse ring (`animate-pulse-ring`) in primary indigo with step index.
- **Completed step indicator:** Circular emerald checkmark (`bg-success/18 text-success`).
- **Progress bar:** Animated linear fill with rounded caps and exact percentage readout.
