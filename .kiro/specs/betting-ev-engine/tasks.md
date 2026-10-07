# Implementation Plan

Tasks are ordered so that **all MVP tasks (1–9) come first and together produce a runnable, end-to-end profit backtest**. Post-MVP tasks (10–13) extend the working slice behind the stable component seams and can be deferred without blocking the MVP. Each task is test-driven: math and logic are covered by property-based tests (Hypothesis) and example/unit tests as specified in the design's Testing Strategy.

Odds are normalized to decimal internally; the engine reads `Model_Probability` from the existing `Home Win Probability` column and never retrains the model. Existing prediction CSVs are left byte-for-byte unchanged.

## MVP — Working end-to-end profit backtest

- [x] 1. Scaffold the `betting_ev_engine` package and configuration
  - Create the `betting_ev_engine/` package with empty modules: `config.py`, `ingestion.py`, `devig.py`, `ev.py`, `staking.py`, `backtest.py`, `reports.py`.
  - Implement `BettingConfig` dataclass in `config.py` holding all tunables: `PREDICTION_CSV`, `ODDS_CSV`, `ODDS_FORMAT` (default `"decimal"`), `TEAM_NAME_MAP`, `DEVIG_METHOD` (default `"proportional"`), `EDGE_THRESHOLD`, `EV_THRESHOLD`, `STAKING_STRATEGY`, `KELLY_FRACTION`, `FLAT_STAKE`, `STAKE_CAP`, `STARTING_BANKROLL`, `SPLIT_DATE`, output location.
  - Define the custom exception types: `OddsSourceError`, `MissingProbabilityColumnError`, `ThresholdConfigError`, `StakingConfigError`, `BetLogSaveError`.
  - Add `hypothesis` to `requirements.txt` for property-based testing.
  - _Requirements: 9.5, 9.6_

- [x] 2. Implement odds conversion and proportional de-vigging (`devig.py`)
  - Implement `american_to_decimal`, `decimal_to_implied`, `compute_vig`, `proportional_devig`, and the `DEVIG_METHODS` registry seam, and `devig_game` returning either the devigged probabilities + decimal odds or a `DevigExclusion(reason)`.
  - Enforce input validation: American `|a| >= 100`, decimal `> 1.0`, exclusion on missing/non-numeric/`decimal <= 1.0`/`|american| < 100` prices and on computed `Vig < 0`.
  - Write property-based tests for Properties 1, 2, 3, 4 (round-trip & range, normalized pair summing to 1 within 1e-4, ratio preservation, negative-vig/invalid-price exclusion).
  - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.7, 2.8_

- [x] 3. Implement edge, EV, and bet selection (`ev.py`)
  - Implement `model_probabilities` (validate home prob in `[0,1]`, away = 1 − home), `edge` (bounded to `[-1,1]`), `expected_value` (`p*(dec-1) - (1-p)`), the `SideEval` dataclass, and `select_bet` with the threshold rule and tie-breaks (higher EV, then higher edge within 1e-4).
  - Validate thresholds once up front; raise `ThresholdConfigError` on missing/invalid/out-of-range thresholds instead of running selection.
  - Write property-based tests for Properties 5, 6, 7, 8, 9 (bounded edge & away prob, EV formula + sign consistency at fair odds, all five decision fields recorded, qualification respects both thresholds, two-side selection prefers higher EV then edge).
  - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6_

- [x] 4. Implement staking and bankroll sizing (`staking.py`)
  - Implement `flat_stake`, `full_kelly_fraction`, `kelly_stake`, `apply_caps` (strategy stake → cap at `STAKE_CAP * bankroll` → limit to `bankroll` → 0 when `bankroll <= 0`, in that exact order), and `settle`.
  - Validate staking config; raise `StakingConfigError` on missing/out-of-range values or unknown strategy, leaving bankroll unchanged.
  - Write property-based tests for Properties 10, 11, 12, 13 (flat stake assignment, Kelly fraction formula + zero at/below fair value, stake bounded by `min(cap*bankroll, bankroll)` and non-negative, settlement updates bankroll by signed P/L).
  - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9_

- [x] 5. Implement odds CSV ingestion and source validation (`ingestion.py`)
  - Implement `load_odds` reading the odds CSV per the input schema (decimal default, `Game_Key` fields, optional GAME_ID and reserved open/close columns); raise `OddsSourceError` when the source is missing/unreadable or required columns are absent, leaving the game dataset unchanged.
  - Implement `normalize_team` (case/whitespace-insensitive mapping via `TEAM_NAME_MAP`, `None` when unmapped).
  - Write unit tests for the source-error paths and property-based test for Property 19 (team-name mapping case/whitespace-insensitivity + unmapped exclusion).
  - _Requirements: 1.1, 1.2, 1.7, 1.8_

- [x] 6. Implement game↔odds alignment and exclusion reports (`ingestion.py`, `reports.py`)
  - Implement `align_odds_to_games` returning `AlignmentResult(aligned, unmatched_odds, unmatched_games)`: align by GAME_ID when present on both sides, else by `Game_Key` (Date + mapped home/away); route zero/multiple odds matches to the unmatched-odds report (reason `no_match`/`multiple_matches`) and odds-less games to the unmatched-games report.
  - Implement the report helpers in `reports.py` that record each exclusion with a reason.
  - Write property-based tests for Properties 17, 18 (per-game alignment with GAME_ID precedence; unmatched routing with correct reasons).
  - _Requirements: 1.3, 1.4, 1.5, 1.6_

- [x] 7. Implement the prediction-CSV integration layer (`ingestion.py`)
  - Read `Model_Probability` from the existing `Home Win Probability` column of the prediction CSV; map `Team`→home, `Opp`→away, parse `Date`, carry `Actual Winner` for settlement.
  - Raise `MissingProbabilityColumnError` and write no output when the `Home Win Probability` column is absent; exclude rows with missing/non-numeric/out-of-range probabilities into the unmatched-games report.
  - Write unit test for the missing-column halt and property-based test for Property 16 (games missing a model prob or odds are excluded and counted).
  - _Requirements: 9.1, 9.2, 9.3, 9.4_

- [x] 8. Implement the chronological backtest loop and metrics (`backtest.py`)
  - Implement `run_backtest`: filter to `Date >= SPLIT_DATE`, sort deterministically by `(Date, GAME_ID)`, and for each game run devig → EV → select → size with the pre-game bankroll → settle from `Actual Winner` → append a per-bet-log row; never consult the current/future game's outcome when sizing.
  - Implement `BacktestMetrics` and compute ROI (`net profit / total staked`), units won/lost, bet count, win rate, bankroll curve, and max drawdown (largest peak-to-trough fractional decline, in `[0,1]`); set `clv_summary = "not available"` and report ROI/win-rate/drawdown as undefined when `bet_count == 0`.
  - Write property-based tests for Properties 14, 15, 20, 21, 22, 23 (out-of-sample deterministic ordering, leakage-safe sizing, ROI/unit reconciliation, bet-count/win-rate derivation, bankroll-curve tracking, max-drawdown correctness & range).
  - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.9_

- [x] 9. Implement per-bet-log output, driver, and end-to-end integration
  - Implement `save_bet_log` writing `predictions/BetLog_<%d%m%Y_%H%M%S>.csv` with the full per-bet-log schema (CLV column present and marked `not available` in MVP); raise `BetLogSaveError` on save failure while retaining the computed metrics.
  - Add the `BETTING EV ENGINE CONFIGURATION` block (ALL_CAPS) to the notebook config cell and a thin driver (cell or `run_backtest.py`) that wires config → ingestion → backtest → metrics summary → bet-log save, printing a summary with the calibration-dependence note and personal-use framing.
  - Write unit test for the save-failure path (Property set + 8.5) and property test for Property 24 (per-bet log contains every required field) and Property 25 (existing prediction CSVs byte-for-byte unchanged after a run); add the fixture-based end-to-end integration test over a tiny synthetic prediction + odds dataset spanning `SPLIT_DATE`.
  - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 9.7, 10.1, 10.2, 10.3, 10.6_

## Post-MVP — Extensions behind stable seams

- [ ] 10. Add Closing Line Value (CLV) support
  - Extend ingestion to read opening/closing price columns, compute per-bet CLV (devigged market prob at placement vs. closing), populate the CLV column in the per-bet log, and replace the `not available` summary with a numeric CLV summary where closing odds exist; keep the not-available branch where they do not.
  - Write property/unit tests for CLV computation (round-trip and sign) and the mixed available/not-available cases.
  - _Requirements: 7.7, 7.8, 8.3, 10.4_

- [ ] 11. Add additional de-vig methods behind the method seam
  - Register at least one additional `De_Vig_Method` (e.g. Shin) in `DEVIG_METHODS` and make `DEVIG_METHOD` config select it; verify callers are unchanged.
  - Write tests for method dispatch and the new method's normalization property (sums to 1 within 1e-4).
  - _Requirements: 2.6_

- [ ] 12. Add the model-probability reliability/calibration measure to the backtest summary
  - Compute a reliability/calibration measure of `Model_Probability` over the backtest set and report it in the summary alongside ROI, drawdown, and CLV.
  - Write a unit test on a fixture with known calibration behavior.
  - _Requirements: 10.5_

- [ ] 13. Add the `nba_api` live Odds ingestion adapter for the upcoming/live path
  - Implement an ingestion adapter for the `nba_api` live `Odds` endpoint that produces the same `AlignmentResult` contract behind the existing `Odds_Ingestion_Component` boundary (no changes to downstream components).
  - Write mock-based unit tests for the adapter; the shared ingestion contract is already exercised by the MVP property tests.
  - _Requirements: (future live path per Assumptions 1)_
