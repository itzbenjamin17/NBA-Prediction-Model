# NBA Game Prediction Model


## Architecture

```
NBA API
  └── LeagueGameFinder      (raw box scores, 2 seasons)
  └── PlayerGameLog         (per-player game-by-game logs)
  └── BoxScoreAdvancedV3    (OffRtg, DefRtg, Pace, TS%)
  └── BoxScoreTraditionalV3 (actual starting lineups)
  └── PlayerEstimatedMetrics(Player Impact Estimate — PIE)
        |
        v
Feature Engineering (pandas)
  ├── 5-game rolling box-score averages  (leakage-safe: shift(1))
  ├── 10-game rolling win percentage
  ├── Chronological Elo Power Ratings    (Margin-of-Victory adjusted)
  ├── Starting Lineup Strength           (sum of starters' PIE ratings)
  ├── 10-game rolling OffRtg/DefRtg/Pace (per-team advanced stats)
  ├── Player availability proxy          (top-3 scorer participation rate)
  ├── Rest advantage / back-to-back flags
  └── Altitude/schedule context          (Denver, Utah)
        |
        v
XGBoost Classifier
  └── Class imbalance correction     (scale_pos_weight)
  └── Probability calibration        (CalibratedClassifierCV)
  └── Baseline comparisons           (Home Prior, Win% Rule, Logistic Regression)
  └── Feature importance analysis
```

---

## Repository Structure

```
.
├── Data Collection.ipynb                  # Step 1: Build the training dataset
├── fetch_historical_api_features.py       # Step 2: Download advanced API features (~45 min)
├── Model Training and Backtesting.ipynb   # Step 3: Train and evaluate the XGBoost model
│
└── requirements.txt
```

---

## How to Run

### 1. Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Collect Base Data

Open **`Data Collection.ipynb`** and click **Run All**.

- Downloads raw game logs for all configured seasons from the NBA API
- Engineers rolling features, Elo ratings, and schedule context
- Outputs: `rolling stats.csv`, `advanced_stats.csv`, `games to predict.csv`

### 3. Download Advanced API Features *(~45 minutes)*

```bash
python fetch_historical_api_features.py
```

- Fetches actual starting lineups and advanced box scores for every historical game
- Computes lineup PIE strength and 10-game rolling OffRtg/DefRtg/Pace per team
- Auto-saves a checkpoint every 50 games — safe to interrupt and resume
- Outputs: `advanced_stats_merged.csv`

### 4. Train & Evaluate the Model

Open **`Model Training and Backtesting.ipynb`** and click **Run All**.

- Splits data chronologically at `SPLIT_DATE` to prevent target leakage
- Trains an XGBoost classifier with class imbalance correction
- Calibrates output probabilities so confidence scores are trustworthy
- Compares against three baselines (Home Prior, Win% Rule, Logistic Regression)
- Saves timestamped predictions to the `predictions/` folder

---

## Configuration

Both notebooks have a **CONFIGURATION** cell at the top — the first code cell. All tunable values live there:

| Variable | Where | Default | Description |
|---|---|---|---|
| `SEASONS` | Data Collection | `["2025-26", "2024-25"]` | Seasons to download |
| `ROLLING_WINDOW` | Data Collection | `10` | Box score moving average span |
| `API_DELAY` | Both | `0.65` | Rate limiting for `nba_api` |
| `SPLIT_DATE` | ML Notebook | `"2026-01-01"` | Train/test cutoff date |
| `N_ESTIMATORS` | ML Notebook | `100` | XGBoost trees |
| `LEARNING_RATE` | ML Notebook | `0.05` | XGBoost learning rate |
| `MAX_DEPTH` | ML Notebook | `4` | XGBoost tree depth |

---

## Dependencies

```bash
pip install -r requirements.txt
```

Core libraries: `pandas`, `numpy`, `xgboost`, `scikit-learn`, `nba_api`, `matplotlib`, `seaborn`, `pdfplumber`, `tqdm`

