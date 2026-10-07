# Design Document: Betting EV Engine

## Overview

The Betting EV Engine adds a decision-and-evaluation layer on top of the existing NBA Prediction Model. The existing model already produces calibrated per-game home-win probabilities and writes them to timestamped CSVs in `predictions/`. This feature consumes those probabilities, aligns bookmaker moneyline odds to the same games, removes the bookmaker vig to recover fair-market probabilities, computes edge and expected value, selects qualifying bets, sizes them against a tracked bankroll, and runs a chronological, leakage-safe profit backtest that emits profit-based metrics and a per-bet log CSV.

The engine does **not** retrain or replace the model. It is a new, self-contained Python/pandas module (`betting_ev_engine`) plus a thin driver notebook/cell that fits the existing notebook + CSV workflow:

- **Inputs**: an existing prediction CSV (the `Home Win Probability` column is the `Model_Probability` source) and an odds CSV (one moneyline record per game).
- **Outputs**: a timestamped per-bet-log CSV written to `predictions/`, a backtest metrics summary, and two exclusion reports (unmatched-odds and unmatched-games). The existing prediction CSVs are left byte-for-byte unchanged.

### How it fits the existing architecture

| Existing artifact | Role for the engine |
| --- | --- |
| `predictions/Predictions_*.csv` | Source of `Model_Probability` (`Home Win Probability` column) and realized outcomes (`Actual Winner`). Read-only. |
| `advanced_stats_merged.csv` | Optional source of `GAME_ID` for `GAME_ID`-based alignment. Read-only. |
| `SPLIT_DATE` config value | Reused unchanged to define the out-of-sample backtest set (games on/after `SPLIT_DATE`). |
| `PREDICTION_OUTPUT_DIR = "predictions"` | Reused as the output location for the per-bet log. |
| Timestamp pattern `%d%m%Y_%H%M%S` | Reused for per-bet-log filenames (`BetLog_<timestamp>.csv`). |
| Top-of-notebook CONFIGURATION cell (`ALL_CAPS` vars) | Extended with a betting configuration block in the same style. |

The engine is designed as pure functions over pandas DataFrames so the math is unit- and property-testable in isolation, with a thin orchestration layer for the backtest loop and file I/O.

### Prediction CSV contract (verified)

The existing prediction CSVs have exactly these columns:

```
Date,Team,Opp,Home Win Probability,Predicted Winner,Actual Winner,Correct
```

- `Date` — ISO `yyyy-mm-dd`.
- `Team` — **home** team, 3-letter abbreviation (e.g. `BKN`).
- `Opp` — **away** team, 3-letter abbreviation (e.g. `CLE`).
- `Home Win Probability` — calibrated home-win probability in `[0, 1]`; the `Model_Probability` source.
- `Actual Winner` — realized winner abbreviation; used to settle bets.
- `Predicted Winner`, `Correct` — not needed by the engine.

## MVP vs Post-MVP Phasing

The work is split into a **thin, working, end-to-end vertical slice (MVP)** and **extensions (Post-MVP)**. The MVP produces a complete, honest profit backtest: ROI, drawdown, bankroll curve, and a per-bet log. The hard data-sourcing work (clean historical opening + closing odds snapshots required for CLV) is deferred to Post-MVP. The MVP runs fully without CLV by marking it **not available**.

The component boundaries are stable across both phases: Post-MVP items extend the MVP **behind existing seams** (the odds-ingestion boundary, the de-vig method seam) and add reporting, so no rewrite is required.

### Phase mapping

| Area / Requirement | MVP | Post-MVP |
| --- | --- | --- |
| **Odds_Ingestion** — CSV import, decimal default, Game_Key + GAME_ID alignment, team-name mapping (case/whitespace-insensitive), unmatched-odds / unmatched-games reports (Req 1; Req 2.7 input errors) | ✅ | |
| **Odds_Ingestion** — `nba_api` live Odds endpoint for upcoming/live daily path, behind the same boundary (Assumption 1) | | ✅ |
| **De_Vig** — decimal→implied, American→decimal, proportional (multiplicative) normalization as the only method, method seam present (Req 2.1–2.5, 2.7, 2.8) | ✅ | |
| **De_Vig** — additional methods (e.g. Shin) behind the seam (Req 2.6) | | ✅ |
| **EV_Engine** — edge + EV both sides, threshold selection with tie-breaks (Req 3, Req 4) | ✅ | |
| **Staking** — flat-stake AND fractional Kelly, stake cap, bankroll limiting (Req 5) | ✅ | |
| **Backtest** — chronological, leakage-safe, games ≥ SPLIT_DATE; ROI, units won/lost, bet count, win rate, bankroll curve, max drawdown; per-bet log CSV (Req 6; Req 7.1–7.6, 7.9; Req 8) | ✅ | |
| **CLV (Closing_Line_Value)** — opening+closing snapshots, CLV per bet, CLV in summary and per-bet log (Req 7.7–7.8, Req 8.3, Req 10.4) | marked *not available* | ✅ |
| **Reliability / calibration measure** over the backtest set (Req 10.5) | | ✅ |
| **Integration** — read `Home Win Probability`, config block, separate outputs, existing CSVs unchanged (Req 9) | ✅ | |
| **Risk reporting** — ROI, drawdown, calibration-dependence note, personal-use framing in summary (Req 10.1–10.3, 10.6) | ✅ | |
| **Richer risk reporting** beyond MVP summary (Req 10, extended) | basic summary | ✅ |

MVP acceptance criteria that reference CLV are satisfied in the MVP by the "not available" branch (Req 7.8, Req 8.3's not-available clause, Req 10.4 reports the CLV summary as not-available). The not-available path is designed in from day one so the Post-MVP CLV work only populates values, never restructures outputs.

## Architecture

```mermaid
flowchart TD
    subgraph Inputs
        P[Prediction CSV<br/>Date, Team=home, Opp=away,<br/>Home Win Probability, Actual Winner]
        O[Odds CSV<br/>one moneyline record per game<br/>home/away price + Game_Key<br/>+ optional open/close]
        C[Configuration block<br/>ALL_CAPS variables]
    end

    P --> ING[Odds_Ingestion_Component<br/>load + align by Game_Key / GAME_ID<br/>team-name mapping]
    O --> ING
    C --> ING

    ING -->|aligned game-odds frame| DV[De_Vig_Component<br/>American→decimal, decimal→implied,<br/>proportional de-vig]
    ING -->|unmatched odds| UOR[(unmatched-odds report)]
    ING -->|games w/o odds| UGR[(unmatched-games report)]

    DV -->|devigged market probs| EV[EV_Engine_Component<br/>edge, expected value]
    DV -->|vig<0 / bad price| UGR

    EV --> SEL[Bet Selection<br/>thresholds + tie-breaks]
    EV -->|missing/invalid model prob| UGR

    SEL -->|qualifying bets| BT[Backtest_Component<br/>chronological loop ≥ SPLIT_DATE]
    STK[Staking_Component<br/>flat / fractional Kelly<br/>stake cap + bankroll limit] <--> BT

    BT --> MET[Metrics summary<br/>ROI, units, bet count, win rate,<br/>bankroll curve, max drawdown,<br/>CLV = N/A in MVP]
    BT --> LOG[(Per_Bet_Log CSV<br/>predictions/BetLog_timestamp.csv)]
```

Data flows left to right as a pipeline of pure transformations, with the backtest loop driving the staking component statefully (bankroll evolves bet by bet). Exclusions are funneled into the two reports at every stage, so a game or odds record that cannot be evaluated is always accounted for with a reason.

### Module layout

```
betting_ev_engine/
    config.py        # BettingConfig dataclass + validation
    ingestion.py     # Odds_Ingestion_Component
    devig.py         # De_Vig_Component (method seam)
    ev.py            # EV_Engine_Component (edge, EV, selection)
    staking.py       # Staking_Component (flat / Kelly, caps)
    backtest.py      # Backtest_Component (loop, metrics, per-bet log)
    reports.py       # unmatched-odds / unmatched-games report helpers
```

A driver cell in a notebook (or a `run_backtest.py` script) wires these together using the CONFIGURATION block. The pure functions take and return DataFrames/dataclasses; only `backtest.py` and the driver perform file I/O.

## Components and Interfaces

Signatures use pandas (`pd`) and standard typing. All odds are normalized to `Decimal_Odds` internally; the ingestion/de-vig boundary is the only place where format matters.

### Odds_Ingestion_Component (`ingestion.py`)

**Responsibilities:** load the odds CSV, normalize team names via the configurable mapping (case/whitespace-insensitive), align each odds record to exactly one game by `GAME_ID` when present on both sides otherwise by `Game_Key` (Date + mapped home/away), and route unmatched records and odds-less games to the exclusion reports. Validates the input source up front.

```python
@dataclass
class AlignmentResult:
    aligned: pd.DataFrame            # one row per game with model + odds columns
    unmatched_odds: pd.DataFrame     # excluded odds records + reason
    unmatched_games: pd.DataFrame    # excluded games + reason

def load_odds(config: BettingConfig) -> pd.DataFrame:
    """Load the odds CSV. Raise OddsSourceError if missing/unreadable or
    required columns (home price, away price, Game_Key fields) absent. (Req 1.1, 1.8)"""

def normalize_team(name: str, mapping: dict[str, str]) -> str | None:
    """Case/whitespace-insensitive map to dataset abbreviation; None if unmapped. (Req 1.7)"""

def align_odds_to_games(
    predictions: pd.DataFrame,   # the prediction CSV frame
    odds: pd.DataFrame,
    config: BettingConfig,
) -> AlignmentResult:
    """Align by GAME_ID where present on both, else by Game_Key.
    Zero/multiple matches -> unmatched_odds with reason (no_match / multiple_matches).
    Games with no aligned odds -> unmatched_games. (Req 1.3-1.6)"""
```

**Inputs:** prediction frame, odds frame, config. **Outputs:** `AlignmentResult`. Error: `OddsSourceError` (Req 1.8) leaves the game dataset unchanged.

### De_Vig_Component (`devig.py`)

**Responsibilities:** convert American→decimal (when configured), decimal→implied probability, compute vig, and remove it with the configured method (proportional by default). The method is dispatched through a registry seam so Post-MVP methods slot in without touching callers.

```python
def american_to_decimal(american: float) -> float:
    """|american| >= 100 required. +odds -> 1 + a/100; -odds -> 1 + 100/|a|. Result > 1.0. (Req 2.1)"""

def decimal_to_implied(decimal_odds: float) -> float:
    """1 / decimal_odds; strictly in (0,1) for decimal_odds > 1.0. (Req 2.2)"""

def compute_vig(home_implied: float, away_implied: float) -> float:
    """home_implied + away_implied - 1. (Req 2.3)"""

DeVigMethod = Callable[[float, float], tuple[float, float]]  # (home_implied, away_implied) -> (home_fair, away_fair)

DEVIG_METHODS: dict[str, DeVigMethod] = {"proportional": proportional_devig}  # seam (Req 2.6)

def proportional_devig(home_implied: float, away_implied: float) -> tuple[float, float]:
    """Each side / (home_implied + away_implied). Sums to 1 within 1e-4. (Req 2.4, 2.5)"""

def devig_game(home_price, away_price, config) -> tuple[float, float] | DevigExclusion:
    """Full pipeline per game. Returns (home_fair, away_fair, home_decimal, away_decimal)
    or a DevigExclusion(reason) for bad price / vig<0. (Req 2.7, 2.8)"""
```

**Inputs:** two prices + config. **Outputs:** devigged home/away market probabilities and the decimal odds, or an exclusion marker routed to the unmatched-games report.

### EV_Engine_Component (`ev.py`)

**Responsibilities:** derive both-side model probabilities from `Home Win Probability`, compute edge and EV per side, and select the qualifying bet with tie-breaks.

```python
def model_probabilities(home_win_prob: float) -> tuple[float, float]:
    """(home, away) = (p, 1 - p); validate p in [0,1]. (Req 3.1, 3.2)"""

def edge(model_prob: float, devig_prob: float) -> float:
    """model_prob - devig_prob, bounded to [-1, 1]. (Req 3.3)"""

def expected_value(model_prob: float, decimal_odds: float) -> float:
    """model_prob * (decimal_odds - 1) - (1 - model_prob). (Req 3.4)"""

@dataclass
class SideEval:
    side: str            # "home" | "away"
    model_prob: float
    devig_prob: float
    edge: float
    decimal_odds: float
    ev: float

def select_bet(home: SideEval, away: SideEval, config) -> SideEval | None:
    """Qualify where edge >= EDGE_THRESHOLD and ev >= EV_THRESHOLD.
    Both qualify -> higher EV; tie within 1e-4 -> higher edge. None if neither. (Req 4.3-4.6)"""
```

**Thresholds** are validated once before selection; invalid/missing thresholds raise `ThresholdConfigError` (Req 4.2) rather than running selection.

### Staking_Component (`staking.py`)

**Responsibilities:** size each qualifying bet by the active strategy, apply the stake cap, then the bankroll limit, and update the bankroll on settlement. Stateful across the backtest (bankroll is the only mutable state).

```python
def flat_stake(config) -> float:
    """Configured flat amount. (Req 5.3)"""

def full_kelly_fraction(model_prob: float, decimal_odds: float) -> float:
    """(model_prob*(decimal_odds-1) - (1-model_prob)) / (decimal_odds - 1). (Req 5.4)"""

def kelly_stake(model_prob, decimal_odds, bankroll, config) -> float:
    """full_kelly_fraction * KELLY_FRACTION * bankroll; 0 if full fraction <= 0. (Req 5.4, 5.5)"""

def apply_caps(raw_stake: float, bankroll: float, config) -> float:
    """stake = min(raw_stake, STAKE_CAP * bankroll)  (cap first, Req 5.6)
       stake = min(stake, bankroll)                   (bankroll limit, Req 5.7)
       returns 0 if bankroll <= 0 (Req 5.8)."""

def settle(bankroll: float, stake: float, won: bool, decimal_odds: float) -> float:
    """won -> bankroll + stake*(decimal_odds-1); lost -> bankroll - stake. (Req 5.9)"""
```

**Stake ordering (critical):** strategy stake → cap against `STAKE_CAP * bankroll` → limit to `bankroll` → zero if `bankroll <= 0`. This exact order is enforced and property-tested.

### Backtest_Component (`backtest.py`)

**Responsibilities:** iterate the out-of-sample games in deterministic chronological order, drive staking statefully, settle each bet from `Actual Winner`, accumulate metrics, and write the per-bet log. Never consults a current or future game's outcome when sizing (leakage-safe).

```python
@dataclass
class BacktestMetrics:
    bet_count: int
    units_won: float
    units_lost: float
    roi: float | None            # None when bet_count == 0 (Req 7.9)
    win_rate: float | None       # None when bet_count == 0
    max_drawdown: float | None   # None when bet_count == 0; else in [0,1]
    bankroll_curve: list[float]
    starting_bankroll: float
    ending_bankroll: float
    clv_summary: str | float     # "not available" in MVP (Req 10.4)
    excluded_count: int

def run_backtest(predictions: pd.DataFrame, odds: pd.DataFrame, config) -> tuple[BacktestMetrics, pd.DataFrame]:
    """Filter to Date >= SPLIT_DATE (Req 6.1); sort by (Date, GAME_ID) (Req 6.2);
    for each game: devig -> EV -> select -> size with pre-game bankroll (Req 6.3) ->
    settle -> append per-bet-log row. Returns (metrics, per_bet_log). (Req 6, 7, 8)"""

def save_bet_log(per_bet_log: pd.DataFrame, config) -> str:
    """Save predictions/BetLog_<%d%m%Y_%H%M%S>.csv; raise BetLogSaveError on failure
    but retain computed metrics. (Req 8.4, 8.5)"""
```

## Data Models

### Odds CSV input schema

One row per game. Prices default to decimal; `ODDS_FORMAT = "american"` switches interpretation. Opening/closing columns are optional in MVP (reserved for Post-MVP CLV).

| Column | Type | Required | Notes |
| --- | --- | --- | --- |
| `Date` | ISO `yyyy-mm-dd` | yes | Game_Key field. |
| `HomeTeam` | string | yes | Odds-source name; mapped to abbreviation. Game_Key field. |
| `AwayTeam` | string | yes | Odds-source name; mapped to abbreviation. Game_Key field. |
| `HomePrice` | float | yes | Home moneyline (decimal by default). |
| `AwayPrice` | float | yes | Away moneyline (decimal by default). |
| `GAME_ID` | string | no | Zero-padded 10-char; used for alignment when present on both sides. |
| `HomeOpenPrice` / `AwayOpenPrice` | float | no (Post-MVP) | Opening lines; reserved for CLV. |
| `HomeClosePrice` / `AwayClosePrice` | float | no (Post-MVP) | Closing lines; reserved for CLV. |

Missing source, unreadable file, or missing required columns → `OddsSourceError` (Req 1.8).

#### Source adapter: OddsHarvester (OddsPortal) format

Real historical odds for this project are produced by **OddsHarvester** (scraping OddsPortal), whose CSV does not match the clean internal schema above. An **adapter at the ingestion boundary** transforms the raw export into the clean schema before alignment, so every downstream component (de-vig, EV, staking, backtest) is unaffected. This keeps the messy, source-specific parsing contained at the one boundary designed for it.

Raw OddsHarvester columns (relevant subset):

| Raw column | Maps to | Notes |
| --- | --- | --- |
| `match_date` | `Date` | Format `YYYY-MM-DD HH:MM:SS UTC`; the date portion is extracted. |
| `home_team` / `away_team` | `HomeTeam` / `AwayTeam` | Full names (e.g. `Oklahoma City Thunder`); mapped to 3-letter abbreviations via `TEAM_NAME_MAP`. |
| `home_away_market` | `HomePrice` / `AwayPrice` | **Stringified Python list** of per-bookmaker dicts. Parsed with `ast.literal_eval` (single-quoted → not JSON). Each dict has `'1'` = home decimal price, `'2'` = away decimal price, `'bookmaker_name'`, `'period'`. |
| `home_score` / `away_score` | (outcome cross-check) | Optional; the backtest settles from the prediction CSV's `Actual Winner`, not from here. |

Adapter rules:

- **Single-bookmaker selection.** The configured primary book (`ODDS_PRIMARY_BOOK`, default `"bet365"`) is selected from the parsed list; `'1'`/`'2'` become `HomePrice`/`AwayPrice`. If the primary book is absent for a game, the game is excluded and recorded in the unmatched-games report with reason `primary_book_missing` (no silent substitution). Only `period == "FullIncludingOT"` entries are used.
- **No `GAME_ID`.** OddsPortal carries none, so alignment uses the `Game_Key` (Date + mapped home/away) path.
- **Date/timezone caveat.** Times are UTC; a late local game can land on the adjacent UTC date, which may cause a `Game_Key` miss surfaced in the unmatched reports rather than a silent mismatch.
- **Config additions:** `ODDS_SCHEMA` (`"oddsharvester"` | `"clean"`, default `"oddsharvester"`) selects the adapter; `ODDS_PRIMARY_BOOK` (default `"bet365"`) selects the book. The `"clean"` schema path reads `HomePrice`/`AwayPrice` directly for synthetic data and future sources.

### Aligned game-odds frame

Result of joining the prediction frame to aligned odds (one row per evaluable game):

| Column | Source | Notes |
| --- | --- | --- |
| `Date` | prediction | |
| `HomeTeam` | prediction `Team` | home abbreviation |
| `AwayTeam` | prediction `Opp` | away abbreviation |
| `GAME_ID` | odds / merged dataset | optional |
| `ModelProbHome` | prediction `Home Win Probability` | `Model_Probability` (home) |
| `HomeDecimalOdds` / `AwayDecimalOdds` | de-vig output | normalized to decimal |
| `DevigProbHome` / `DevigProbAway` | de-vig output | sum to 1 within 1e-4 |
| `ActualWinner` | prediction `Actual Winner` | settles the bet |

### Per-Bet Log schema

Exactly one row per placed bet (Req 8.1), matching Req 8.2 fields plus the CLV column (Req 8.3):

| Column | Meaning | Req |
| --- | --- | --- |
| `Date` | game date | 8.2 |
| `HomeTeam` | home team | 8.2 |
| `AwayTeam` | away team | 8.2 |
| `BetSide` | `home` / `away` | 8.2 |
| `ModelProbability` | model prob for the bet side | 8.2 |
| `DevigMarketProbability` | devigged market prob for the bet side | 8.2 |
| `Edge` | edge for the bet side | 8.2 |
| `DecimalOdds` | decimal odds taken | 8.2 |
| `Stake` | stake in units | 8.2 |
| `Result` | `win` / `loss` | 8.2 |
| `ProfitLossUnits` | net P/L in units | 8.2 |
| `RunningBankroll` | bankroll after settlement | 8.2 |
| `ClosingLineValue` | CLV, or `not available` (MVP) | 8.3 |

Saved as `predictions/BetLog_<%d%m%Y_%H%M%S>.csv` (Req 8.4), consistent with the existing timestamp convention and leaving existing prediction CSVs untouched (Req 9.7).

### Metrics summary schema

`BacktestMetrics` (above). When `bet_count == 0`, `roi`, `win_rate`, and `max_drawdown` are `None`/undefined rather than numeric (Req 7.9). `clv_summary` is `"not available"` in MVP (Req 10.4).

### Configuration block (CONFIGURATION cell, `ALL_CAPS`)

Added to the notebook config cell in the existing style; mirrored by a validated `BettingConfig` dataclass.

```python
# ===== BETTING EV ENGINE CONFIGURATION =====
PREDICTION_CSV      = "predictions/Predictions_10062026_180102.csv"  # Model_Probability source
ODDS_CSV            = "odds/moneyline_history.csv"                   # Req 1.1
ODDS_FORMAT         = "decimal"      # "decimal" (default) | "american"   Req 1.2
TEAM_NAME_MAP       = {}             # odds-source name -> abbreviation    Req 1.7
DEVIG_METHOD        = "proportional" # seam; only method in MVP            Req 2.5, 2.6
EDGE_THRESHOLD      = 0.02           # in [-1, 1]                          Req 4.1
EV_THRESHOLD        = 0.0            # min EV to bet                        Req 4.1
STAKING_STRATEGY    = "kelly"        # "flat" | "kelly"                     Req 5.1
KELLY_FRACTION      = 0.25           # in [0, 1]                            Req 5.1
FLAT_STAKE          = 1.0            # units, >= 0                          Req 5.1
STAKE_CAP           = 0.05           # fraction of bankroll, in [0, 1]      Req 5.1
STARTING_BANKROLL   = 100.0          # > 0                                  Req 5.1
# SPLIT_DATE reused from the existing config (Req 6.1)
# PREDICTION_OUTPUT_DIR reused as output location (Req 8.4)
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

The math at the core of this engine (odds conversion, de-vigging, EV, Kelly sizing, bankroll evolution, ROI/drawdown) is pure, input-varying logic — the ideal case for property-based testing. The properties below are the consolidated, non-redundant set produced from the acceptance-criteria prework. File I/O, config wiring, and the Post-MVP CLV/reliability work are covered by unit/integration tests in the Testing Strategy, not by these properties.

### Property 1: Odds conversion round-trip and range

*For any* American price with absolute value ≥ 100, converting to Decimal_Odds yields a value > 1.0, and *for any* Decimal_Odds > 1.0, converting to an Implied_Probability yields a value strictly in (0, 1); converting American → decimal → implied → decimal returns the original decimal within tolerance.

**Validates: Requirements 2.1, 2.2**

### Property 2: De-vig produces a normalized probability pair

*For any* pair of valid prices whose implied probabilities sum to at least 1 (Vig ≥ 0), the home and away Devigged_Market_Probability values are each in (0, 1) and sum to 1 within a tolerance of 0.0001.

**Validates: Requirements 2.3, 2.4**

### Property 3: Proportional de-vig preserves the implied-probability ratio

*For any* pair of valid implied probabilities with Vig ≥ 0, proportional normalization preserves their relative ratio, i.e. `home_fair / away_fair == home_implied / away_implied` within tolerance.

**Validates: Requirements 2.5**

### Property 4: Negative-vig and invalid-price games are excluded with a reason

*For any* game whose two prices imply a Vig < 0, or whose price is missing, non-numeric, implies Decimal_Odds ≤ 1.0, or has American absolute value < 100 under the configured format, the game is excluded from betting calculations and recorded in the unmatched-games report with a reason.

**Validates: Requirements 2.7, 2.8**

### Property 5: Edge is the bounded model-minus-market difference

*For any* side with a Model_Probability and a Devigged_Market_Probability, the Edge equals `model_prob - devig_prob` clamped to [-1, 1] and therefore always lies in [-1, 1]; the away Model_Probability equals 1 minus the home Model_Probability.

**Validates: Requirements 3.1, 3.3**

### Property 6: Expected value matches the one-unit formula and is sign-consistent with edge at fair odds

*For any* side with a Model_Probability and Decimal_Odds > 1, the Expected_Value equals `model_prob * (decimal_odds - 1) - (1 - model_prob)`; when the odds are fair (Devigged_Market_Probability = 1 / Decimal_Odds), the sign of the Expected_Value matches the sign of the Edge.

**Validates: Requirements 3.4**

### Property 7: Every evaluated side records all five decision fields

*For any* evaluated side, the recorded evaluation contains the Model_Probability, the Devigged_Market_Probability, the Edge, the Decimal_Odds, and the Expected_Value, all populated.

**Validates: Requirements 3.5**

### Property 8: Bet qualification respects both thresholds

*For any* side with a computed Edge and Expected_Value, the side qualifies as a bet if and only if its Edge ≥ Edge_Threshold and its Expected_Value ≥ EV_Threshold; a game where no side qualifies produces no bet.

**Validates: Requirements 4.3, 4.6**

### Property 9: Two-side selection prefers higher EV, breaking ties by edge

*For any* game where both sides qualify, the selected Qualifying_Bet is the side with the higher Expected_Value; when the two Expected_Value values are equal within 0.0001, the selected side is the one with the higher Edge.

**Validates: Requirements 4.4, 4.5**

### Property 10: Flat strategy assigns the configured stake

*For any* Qualifying_Bet under the Flat_Stake_Strategy, the strategy stake (before caps) equals the configured flat stake amount.

**Validates: Requirements 5.3**

### Property 11: Kelly fraction matches the formula and is zero at or below fair value

*For any* Model_Probability and Decimal_Odds > 1, the full Kelly stake fraction equals `(model_prob * (decimal_odds - 1) - (1 - model_prob)) / (decimal_odds - 1)` and the recommended stake fraction equals that value multiplied by the Kelly_Fraction; whenever the full Kelly fraction is ≤ 0 (including when the Model_Probability equals the fair-odds probability 1 / Decimal_Odds), the recommended stake is 0 and no bet is placed.

**Validates: Requirements 5.4, 5.5**

### Property 12: Stake is bounded by the cap, the bankroll, and non-negativity

*For any* strategy stake, current bankroll, and Stake_Cap, the final stake satisfies `0 ≤ stake ≤ min(STAKE_CAP * bankroll, bankroll)`, with the cap applied before the bankroll limit; when the current bankroll is ≤ 0 the stake is 0.

**Validates: Requirements 5.6, 5.7, 5.8**

### Property 13: Settlement updates the bankroll by the realized profit or loss

*For any* settled bet, a win increases the bankroll by `stake * (decimal_odds - 1)` and a loss decreases it by `stake`, and the resulting bankroll equals the previous bankroll plus the bet's signed profit/loss.

**Validates: Requirements 5.9**

### Property 14: The backtest evaluates only out-of-sample games in deterministic order

*For any* dataset spanning the Split_Date, every game the backtest evaluates has a Date on or after the Split_Date, and the processing order is non-decreasing by Date with GAME_ID as a deterministic secondary key.

**Validates: Requirements 6.1, 6.2**

### Property 15: Bet sizing is leakage-safe

*For any* game in the backtest, its stake is a function only of the bankroll produced by bets settled on earlier dates; perturbing the outcomes of the current or any later game does not change the stake sized for that game.

**Validates: Requirements 6.3, 6.4**

### Property 16: Games missing a model probability or odds are excluded and counted

*For any* game lacking either a Model_Probability or aligned odds, the backtest excludes it, records the exclusion with a reason, and includes it in the reported excluded-game count.

**Validates: Requirements 6.5, 9.4**

### Property 17: Alignment attaches each odds record to its matching game with GAME_ID precedence

*For any* set of games with distinct Game_Keys and a matching odds record per game, each odds record aligns to its own game; where a GAME_ID is present on both the odds record and the game, alignment uses the GAME_ID even if the Date or team fields differ.

**Validates: Requirements 1.3, 1.4**

### Property 18: Unmatched odds and odds-less games are routed to the correct report with a reason

*For any* odds record that aligns to zero or to more than one game, the record is excluded and recorded in the unmatched-odds report with a reason distinguishing no-match from multiple-match; *for any* game with no aligned odds record, the game is excluded and recorded in the unmatched-games report with a reason.

**Validates: Requirements 1.5, 1.6**

### Property 19: Team-name mapping is case- and whitespace-insensitive, excluding unmapped names

*For any* odds-source team name that differs from a mapped key only by letter case or leading/trailing whitespace, the mapping returns the same game-dataset abbreviation; *for any* odds-source team name with no mapping entry, the odds record is excluded and recorded in the unmatched-odds report with a reason.

**Validates: Requirements 1.7**

### Property 20: ROI and unit totals reconcile with the per-bet log

*For any* completed backtest with at least one placed bet, the reported ROI equals the net profit across all placed bets divided by the total amount staked, and the total units won minus the total units lost equals that same net profit.

**Validates: Requirements 7.1, 7.2**

### Property 21: Placed-bet count and win rate derive from the per-bet log

*For any* completed backtest, the reported bet count equals the number of rows in the Per_Bet_Log and equals the number of placed bets, and the win rate equals the count of winning bets divided by the bet count and lies in [0, 1].

**Validates: Requirements 7.3, 7.4, 8.1**

### Property 22: The bankroll curve tracks per-bet profit and loss

*For any* completed backtest, the Bankroll_Curve has one entry per placed bet and each entry equals the previous bankroll plus that bet's signed profit/loss.

**Validates: Requirements 7.5**

### Property 23: Max drawdown is a fraction in [0, 1] matching the reference computation

*For any* Bankroll_Curve, the reported Max_Drawdown lies in [0, 1] and equals the largest peak-to-trough fractional decline computed by a straightforward reference implementation over the curve.

**Validates: Requirements 7.6**

### Property 24: The per-bet log contains every required field for each placed bet

*For any* completed backtest, each row of the Per_Bet_Log contains the Date, home team, away team, bet side, Model_Probability, Devigged_Market_Probability, Edge, Decimal_Odds, stake, result, profit/loss in units, running bankroll, and a Closing_Line_Value field (marked not available in the MVP), all populated.

**Validates: Requirements 8.2, 8.3**

### Property 25: Running the engine leaves the existing prediction CSVs unchanged

*For any* run of the engine, every existing prediction CSV it reads is byte-for-byte identical before and after the run.

**Validates: Requirements 9.7**

## Error Handling

The engine fails loudly on configuration and I/O problems, and excludes-with-a-reason on per-game data problems. Every excluded game or odds record lands in one of the two reports so nothing is silently dropped.

| Condition | Behavior | Requirement |
| --- | --- | --- |
| Odds source missing/unreadable, or missing required columns | Raise `OddsSourceError`; load no odds; leave game dataset unchanged | 1.8 |
| Odds record matches 0 or >1 games | Exclude; add to unmatched-odds report with reason `no_match` / `multiple_matches` | 1.5 |
| Game has no aligned odds | Exclude; add to unmatched-games report | 1.6 |
| Odds-source team name unmapped | Exclude odds record; unmatched-odds report with reason | 1.7 |
| Price missing/non-numeric/decimal ≤ 1.0/American \|a\| < 100 | Exclude game; unmatched-games report with reason | 2.7 |
| Computed Vig < 0 | Exclude game; unmatched-games report with reason | 2.8 |
| `Home Win Probability` column absent | Halt; write no betting output; raise `MissingProbabilityColumnError` | 9.3 |
| Model probability missing/non-numeric/outside [0,1] | Exclude row; unmatched-games report with reason | 3.2, 9.4 |
| Edge_Threshold / EV_Threshold missing/non-numeric/out of range | Do not run selection; raise `ThresholdConfigError` | 4.2 |
| Staking config missing/out of range, or unknown strategy | Do not initialize; leave bankroll unchanged; raise `StakingConfigError` | 5.2 |
| Full Kelly fraction ≤ 0 | Place no bet for that side | 5.5 |
| Current bankroll ≤ 0 | Place no bet | 5.8 |
| No bets placed in the backtest | Report bet count 0; ROI, win rate, Max_Drawdown undefined (not numeric) | 7.9 |
| Closing odds unavailable (MVP always) | Mark Closing_Line_Value `not available`; still report all other metrics | 7.8, 8.3, 10.4 |
| Per-bet-log save fails | Raise `BetLogSaveError`; retain the computed metrics object | 8.5 |

Custom exception types (`OddsSourceError`, `MissingProbabilityColumnError`, `ThresholdConfigError`, `StakingConfigError`, `BetLogSaveError`) make failure causes explicit and testable.

## Testing Strategy

The engine uses a dual approach: **property-based tests** for the universal math/logic invariants (Correctness Properties 1–25) and **example/unit tests** for specific scenarios, error conditions, and config wiring, plus a small **fixture-based integration test** of the full backtest.

### Property-based testing

- **Library:** [Hypothesis](https://hypothesis.readthedocs.io/) (the standard Python PBT library; adds cleanly to the existing stack). Property tests are **not** implemented from scratch.
- **Iterations:** each property test runs a minimum of 100 generated examples (`@settings(max_examples=100)` or higher).
- **Tagging:** each property test carries a comment referencing its design property, in the format `Feature: betting-ev-engine, Property {number}: {property_text}`.
- **One test per property:** each of the 25 Correctness Properties is implemented by a single property-based test.
- **Generators:** valid decimal odds (`> 1.0`), American odds (`|a| >= 100`), probabilities in `[0, 1]`, price pairs constrained to Vig ≥ 0 (and a separate generator for Vig < 0), bankrolls, stake caps, Kelly fractions, and synthetic game/odds frames with controllable key collisions, team-name case/whitespace variants, and missing-input scenarios. Edge cases flagged in prework (empty content, non-numeric prices, out-of-range probabilities, near-equal EV ties, bankroll ≤ 0) are produced by these generators.

### Unit / example tests

- Odds-source errors (missing file, missing columns) raise `OddsSourceError` and leave the game dataset unchanged (2.7/1.8 edge paths).
- `Home Win Probability` column absent raises `MissingProbabilityColumnError` and writes no output (9.3).
- Invalid thresholds and invalid staking config raise their typed errors without side effects (4.2, 5.2).
- Empty backtest (no qualifying bets) reports count 0 with ROI/win-rate/drawdown undefined (7.9).
- De-vig method dispatch selects a registered method over the default (2.6 seam).
- Config block exposes every tunable; probabilities read from the `Home Win Probability` column (9.2, 9.6).
- Per-bet-log save failure raises `BetLogSaveError` while the metrics object remains intact (8.5).
- CLV is present and marked `not available` throughout MVP outputs (7.8, 8.3, 10.4).

### Integration test

A tiny synthetic fixture — a handful of prediction rows (`Date, Team, Opp, Home Win Probability, Actual Winner`) spanning `SPLIT_DATE` and a matching odds CSV — drives `run_backtest` end-to-end and asserts: only post-split games are evaluated and in `(Date, GAME_ID)` order; the per-bet log is written to `predictions/BetLog_<timestamp>.csv`; ROI, bankroll curve, and max drawdown match a hand-computed reference; the existing prediction CSV is unchanged after the run (9.7); and CLV is reported as not available.

### Environment note

Tests run on **Windows** (the development environment). File paths in fixtures and output use `os.path.join` / `pathlib` so path handling is OS-agnostic, and the timestamped filename pattern (`%d%m%Y_%H%M%S`) matches the existing workflow. Temporary CSVs created by tests are written to a temp directory and cleaned up.

### Post-MVP testing (deferred)

- CLV computation (with opening/closing snapshots): round-trip and sign properties once closing odds exist (7.7).
- Reliability/calibration measure over the backtest set (10.5).
- `nba_api` live Odds ingestion behind the same boundary: mock-based unit tests for the adapter; the ingestion contract (same `AlignmentResult`) is already exercised by the MVP property tests.
