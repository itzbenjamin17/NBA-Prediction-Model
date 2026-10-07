# Requirements Document

## Introduction

The NBA Prediction Model currently produces calibrated per-game home-win probabilities (via an XGBoost classifier calibrated with `CalibratedClassifierCV`) and saves timestamped predictions to the `predictions/` folder. It has no betting layer: there is no concept of odds, edge, expected value, staking, or profit.

This feature — the **Betting EV Engine** — adds a decision-and-evaluation layer on top of the existing calibrated probabilities so the model can be used for real-money moneyline betting. It covers three tightly coupled capabilities:

1. **Odds ingestion, de-vigging, and the EV/edge engine** — align bookmaker moneyline odds to each game, convert them to implied probabilities, remove the bookmaker vig to recover fair market probabilities, and compute edge and expected value for the home and away sides of each game.
2. **Profit-based backtest** — replace accuracy with profit-oriented metrics (ROI, units won/lost, bet count, win rate on placed bets, bankroll curve, max drawdown, closing-line value), run chronologically and leakage-safe consistent with the existing `SPLIT_DATE` split, and emit a per-bet log.
3. **Staking / bankroll model** — size bets with fractional Kelly (configurable fraction, per-bet stake caps) and a flat-stake baseline for comparison, tracking a configurable starting bankroll over the backtest.

The engine integrates with the existing calibrated probabilities and the notebook + CSV workflow rather than replacing the model. Because real money and financial risk are involved, the requirements emphasize correctness of probability/odds math, explicit dependence on calibration quality, and honest reporting (including CLV and drawdown). This is a personal-use analytical tool, not a gambling-promotion product.

The historical backtest sources odds via CSV import of a historical odds archive, with the `nba_api` live Odds endpoint intended as the future source for the upcoming-games/live path; the design keeps the odds source behind an ingestion boundary and must not hard-depend on a single paid provider (see Assumptions and Open Questions).

## Glossary

- **Betting_EV_Engine**: The system defined by this specification, comprising the odds ingestion, de-vig, EV/edge, backtest, and staking components, implemented in Python/pandas consistent with the existing notebook + CSV architecture.
- **Odds_Ingestion_Component**: The part of the Betting_EV_Engine that loads moneyline odds and aligns each odds record to a game.
- **De_Vig_Component**: The part of the Betting_EV_Engine that converts odds to implied probabilities and removes bookmaker vig.
- **EV_Engine_Component**: The part of the Betting_EV_Engine that computes edge and expected value and selects qualifying bets.
- **Backtest_Component**: The part of the Betting_EV_Engine that simulates betting chronologically and produces profit-based metrics and the per-bet log.
- **Staking_Component**: The part of the Betting_EV_Engine that computes stake size from the configured staking strategy and bankroll.
- **Moneyline_Odds**: A price offered by a bookmaker on a team to win a given game outright, expressed in American or decimal format.
- **American_Odds**: Moneyline price in American format (for example, +150 or -200).
- **Decimal_Odds**: Moneyline price in decimal format (for example, 2.50), where total return per unit staked equals the decimal odds and net profit per unit equals the decimal odds minus 1.
- **Implied_Probability**: The probability of an outcome implied directly by a bookmaker price before vig removal.
- **Vig**: The bookmaker margin (also called hold or juice) embedded in a set of odds, equal to the sum of the two sides' implied probabilities minus 1.
- **Devigged_Market_Probability**: A fair-market probability for an outcome after Vig has been removed from the two-sided moneyline market, such that the home and away Devigged_Market_Probability values for a game sum to 1.
- **De_Vig_Method**: The configurable algorithm used to remove Vig; the default is proportional (multiplicative) normalization, which divides each side's Implied_Probability by the sum of the two sides' implied probabilities.
- **Model_Probability**: The calibrated probability that a given side wins, derived from the existing model's `Home Win Probability` output (the away probability is 1 minus the home probability).
- **Edge**: For a given side, Model_Probability minus Devigged_Market_Probability for that same side.
- **Expected_Value**: For a given side and a one-unit stake, the probability-weighted net return, computed as `Model_Probability * (Decimal_Odds - 1) - (1 - Model_Probability)`.
- **Edge_Threshold**: The configurable minimum Edge a side must have to qualify as a bet.
- **EV_Threshold**: The configurable minimum Expected_Value a side must have to qualify as a bet.
- **Qualifying_Bet**: A home or away side whose Edge and Expected_Value both satisfy the configured thresholds and that has valid aligned odds and a Model_Probability.
- **Flat_Stake_Strategy**: A staking strategy that wagers a fixed, configured stake on every Qualifying_Bet.
- **Kelly_Strategy**: A staking strategy that sizes each stake using the fractional Kelly criterion.
- **Kelly_Fraction**: The configurable multiplier applied to the full Kelly stake (for example, 0.25 for quarter Kelly, 0.5 for half Kelly).
- **Stake_Cap**: The configurable maximum stake allowed on any single bet, expressed as a fraction of the current bankroll or as an absolute unit amount.
- **Starting_Bankroll**: The configurable bankroll amount at the beginning of the backtest.
- **Bankroll_Curve**: The time-ordered series of bankroll values after each settled bet across the backtest.
- **Max_Drawdown**: The largest peak-to-trough decline in the Bankroll_Curve over the backtest.
- **ROI**: Return on investment, computed as net profit divided by total amount staked across all placed bets.
- **Closing_Line_Value**: The difference between the Devigged_Market_Probability at bet placement time and the Devigged_Market_Probability implied by the closing odds for the same side, used as a measure of bet quality independent of outcome.
- **CLV**: Abbreviation for Closing_Line_Value.
- **Per_Bet_Log**: A tabular record with one row per placed bet, saved as a CSV consistent with the existing `predictions/` workflow.
- **Split_Date**: The existing chronological train/test cutoff (the `SPLIT_DATE` configuration value) used to prevent target leakage.
- **Game_Key**: The set of fields used to align an odds record to a game, consisting of Date, home team, and away team, with GAME_ID used when available.
- **unmatched-odds report**: A record of odds records that were excluded from betting calculations because they could not be aligned to exactly one game or had an unmapped team name, including the reason for each exclusion.
- **unmatched-games report**: A record of games that were excluded from bet selection because they lacked aligned odds, had invalid odds or probability inputs, or otherwise could not be evaluated, including the reason for each exclusion.

## Requirements

### Requirement 1: Odds Ingestion and Game Alignment

**User Story:** As the model owner, I want to load historical moneyline odds and align each odds record to the correct game, so that model probabilities and market prices refer to the same matchup.

#### Acceptance Criteria

1. THE Odds_Ingestion_Component SHALL load Moneyline_Odds from a configurable input source whose location is set in the configuration, reading one odds record per game consisting of a home-side price and an away-side price together with the Game_Key fields.
2. THE Odds_Ingestion_Component SHALL interpret each price as Decimal_Odds by default, and SHALL interpret each price as American_Odds only WHERE the configuration specifies the American_Odds format.
3. WHEN an odds record is loaded, THE Odds_Ingestion_Component SHALL align the odds record to a game using the Game_Key, matching on identical Date and on the mapped home and away team identifiers.
4. WHERE a GAME_ID is present on both the odds record and the game dataset, THE Odds_Ingestion_Component SHALL align the odds record to the game by GAME_ID instead of by the Date and team identifiers.
5. IF an odds record aligns to zero games or to more than one game, THEN THE Odds_Ingestion_Component SHALL exclude the odds record from betting calculations and SHALL record the odds record in an unmatched-odds report with the reason for exclusion identifying whether the cause was no match or multiple matches.
6. IF a game in the evaluated set has no aligned odds record, THEN THE Betting_EV_Engine SHALL exclude the game from bet selection and SHALL record the game in an unmatched-games report with the reason for exclusion.
7. WHERE team naming in the odds source differs from the team identifiers in the game dataset, THE Odds_Ingestion_Component SHALL map odds-source team names to the game dataset team identifiers using a configurable mapping, ignoring differences in letter case and leading or trailing whitespace, and IF an odds-source team name has no entry in the configurable mapping, THEN THE Odds_Ingestion_Component SHALL exclude the odds record and SHALL record it in the unmatched-odds report with the reason for exclusion.
8. IF the configured input source is missing, cannot be read, or does not contain the home-side price, away-side price, and Game_Key fields, THEN THE Odds_Ingestion_Component SHALL load no Moneyline_Odds, SHALL raise an error indicating the input source could not be read or is missing required fields, and SHALL leave the game dataset unchanged.

### Requirement 2: Odds Conversion and De-Vigging

**User Story:** As the model owner, I want bookmaker odds converted to fair-market probabilities with the vig removed, so that I compare my model against the market's true opinion rather than its padded prices.

#### Acceptance Criteria

1. WHEN a price is provided in American_Odds format with an absolute value greater than or equal to 100, THE De_Vig_Component SHALL convert the price to Decimal_Odds greater than 1.0.
2. WHEN a price is provided in Decimal_Odds format greater than 1.0, THE De_Vig_Component SHALL convert the price to an Implied_Probability strictly between 0 and 1.
3. WHEN both sides of a game have an Implied_Probability, THE De_Vig_Component SHALL compute the Vig as the sum of the two sides' implied probabilities minus 1.
4. WHEN the Vig has been computed and is greater than or equal to 0, THE De_Vig_Component SHALL compute a Devigged_Market_Probability for the home side and the away side such that the two Devigged_Market_Probability values for a game sum to 1 within a tolerance of 0.0001.
5. THE De_Vig_Component SHALL use proportional normalization as the default De_Vig_Method.
6. WHERE a De_Vig_Method is specified in configuration, THE De_Vig_Component SHALL apply the specified De_Vig_Method instead of the default.
7. IF a price value is missing, non-numeric, implies a Decimal_Odds less than or equal to 1.0 when interpreted as Decimal_Odds, or has an absolute value less than 100 when interpreted as American_Odds per the configuration, THEN THE De_Vig_Component SHALL exclude the affected game from betting calculations and record the game in the unmatched-games report with the reason for exclusion.
8. IF the computed Vig is less than 0, THEN THE De_Vig_Component SHALL exclude the affected game from betting calculations and record the game in the unmatched-games report with the reason for exclusion.

### Requirement 3: Edge and Expected Value Computation

**User Story:** As the model owner, I want edge and expected value computed for both sides of each game, so that I can identify where my model disagrees with the market in my favor.

#### Acceptance Criteria

1. THE EV_Engine_Component SHALL derive the home Model_Probability (a value between 0 and 1 inclusive) from the existing `Home Win Probability` output and the away Model_Probability as 1 minus the home Model_Probability.
2. IF the `Home Win Probability` for a game is missing, non-numeric, or outside the range 0 to 1 inclusive, THEN THE EV_Engine_Component SHALL exclude the game from betting calculations and record the game in the unmatched-games report with the reason for exclusion.
3. WHEN a game has aligned odds with Decimal_Odds greater than 1 and a Model_Probability, THE EV_Engine_Component SHALL compute the Edge for the home side and the away side as Model_Probability minus Devigged_Market_Probability for that side, bounded to the range -1 to 1.
4. WHEN a game has aligned odds with Decimal_Odds greater than 1 and a Model_Probability, THE EV_Engine_Component SHALL compute the Expected_Value for the home side and the away side as Model_Probability multiplied by (Decimal_Odds minus 1) minus (1 minus Model_Probability).
5. THE EV_Engine_Component SHALL record, for each evaluated side, the Model_Probability, the Devigged_Market_Probability, the Edge, the Decimal_Odds, and the Expected_Value.

### Requirement 4: Bet Selection

**User Story:** As the model owner, I want the engine to select only bets that clear my configured thresholds, so that I place bets where I have a measured advantage.

#### Acceptance Criteria

1. THE EV_Engine_Component SHALL read an Edge_Threshold (a value from -1 to 1 inclusive) and an EV_Threshold from the configuration.
2. IF the Edge_Threshold or the EV_Threshold is missing, non-numeric, or outside its permitted range, THEN THE EV_Engine_Component SHALL not perform bet selection and SHALL return an error indicating the invalid or missing threshold.
3. WHERE a side has a computed Edge and Expected_Value AND the side's Edge is greater than or equal to the Edge_Threshold AND the side's Expected_Value is greater than or equal to the EV_Threshold, THE EV_Engine_Component SHALL mark the side as a Qualifying_Bet.
4. IF both sides of a game qualify under the thresholds, THEN THE EV_Engine_Component SHALL select the side with the higher Expected_Value as the Qualifying_Bet for that game.
5. IF both sides of a game qualify and their Expected_Value values are equal within 0.0001, THEN THE EV_Engine_Component SHALL select the side with the higher Edge as the Qualifying_Bet for that game.
6. WHERE no side of a game satisfies both thresholds, THE EV_Engine_Component SHALL place no bet on that game.

### Requirement 5: Staking and Bankroll Model

**User Story:** As the model owner, I want to size bets with fractional Kelly and a flat-stake baseline against a tracked bankroll, so that I control risk and can compare staking strategies.

#### Acceptance Criteria

1. THE Staking_Component SHALL read from the configuration the Starting_Bankroll (a value greater than 0), the active staking strategy (either Flat_Stake_Strategy or Kelly_Strategy), the Kelly_Fraction (a value from 0 to 1 inclusive), the Flat_Stake_Strategy stake amount (a value greater than or equal to 0), and the Stake_Cap (a value from 0 to 1 inclusive expressed as a fraction of the current bankroll).
2. IF any required configuration value is missing, or any value falls outside its permitted range, or the active staking strategy is not one of the two defined strategies, THEN THE Staking_Component SHALL not initialize, SHALL leave the current bankroll unchanged, and SHALL return an error indicating the invalid or missing configuration value.
3. WHERE the active staking strategy is Flat_Stake_Strategy, THE Staking_Component SHALL assign the configured flat stake amount to each Qualifying_Bet.
4. WHERE the active staking strategy is Kelly_Strategy, THE Staking_Component SHALL compute the full Kelly stake fraction for the side as (Model_Probability multiplied by (Decimal_Odds minus 1) minus (1 minus Model_Probability)) divided by (Decimal_Odds minus 1), and SHALL set the recommended stake fraction equal to the full Kelly stake fraction multiplied by the Kelly_Fraction.
5. IF the full Kelly stake fraction for a side is less than or equal to 0, THEN THE Staking_Component SHALL place no bet for that side.
6. THE Staking_Component SHALL cap each stake so that it does not exceed the Stake_Cap multiplied by the current bankroll, applying this cap after determining the strategy stake and before applying the current-bankroll limit.
7. WHEN a stake would exceed the current bankroll, THE Staking_Component SHALL reduce the stake to equal the current bankroll.
8. IF the current bankroll is less than or equal to 0, THEN THE Staking_Component SHALL place no bet.
9. WHEN a bet is settled, THE Staking_Component SHALL update the current bankroll by adding the bet's profit or subtracting the bet's loss.

### Requirement 6: Chronological, Leakage-Safe Backtest

**User Story:** As the model owner, I want the backtest to run strictly in time order and only on out-of-sample games, so that reported profitability is not inflated by leakage.

#### Acceptance Criteria

1. THE Backtest_Component SHALL evaluate only games dated on or after the Split_Date.
2. THE Backtest_Component SHALL process games in ascending chronological order by Date, and SHALL apply a deterministic secondary ordering by GAME_ID for games sharing the same Date.
3. WHEN sizing a bet for a game, THE Backtest_Component SHALL use only the bankroll resulting from bets on games settled on earlier dates and SHALL NOT use the current or any later game's outcome or bankroll.
4. THE Backtest_Component SHALL align each game's Model_Probability with the aligned odds for that same game before computing Edge and Expected_Value.
5. IF a game lacks either a Model_Probability or aligned odds, THEN THE Backtest_Component SHALL exclude the game from the backtest, SHALL record the exclusion with its reason, and SHALL report the count of excluded games.

### Requirement 7: Profit-Based Metrics

**User Story:** As the model owner, I want profit-oriented metrics instead of accuracy, so that I evaluate the engine by money rather than by classification correctness.

#### Acceptance Criteria

1. THE Backtest_Component SHALL report the ROI computed as net profit across all placed bets divided by the total amount staked across all placed bets.
2. THE Backtest_Component SHALL report the total units won and total units lost across all placed bets.
3. THE Backtest_Component SHALL report the number of placed bets.
4. THE Backtest_Component SHALL report the win rate on placed bets computed as the count of winning bets divided by the number of placed bets.
5. THE Backtest_Component SHALL produce the Bankroll_Curve as the ordered series of bankroll values after each settled bet.
6. THE Backtest_Component SHALL report the Max_Drawdown computed as the largest peak-to-trough fractional decline on the Bankroll_Curve.
7. WHERE closing odds are available for a game, THE Backtest_Component SHALL compute and report the Closing_Line_Value for each placed bet on that game.
8. IF closing odds are not available for a game, THEN THE Backtest_Component SHALL mark the Closing_Line_Value for each placed bet on that game as not available rather than reporting a numeric value.
9. IF no bets are placed during the backtest, THEN THE Backtest_Component SHALL report a zero bet count and SHALL report the ROI, the win rate, and the Max_Drawdown as undefined rather than reporting numeric values.

### Requirement 8: Per-Bet Log Output

**User Story:** As the model owner, I want a detailed per-bet log saved to disk, so that I can audit every betting decision and its outcome.

#### Acceptance Criteria

1. THE Backtest_Component SHALL produce a Per_Bet_Log containing exactly one row per placed bet.
2. THE Per_Bet_Log SHALL include, for each placed bet, the Date, the home team, the away team, the bet side, the Model_Probability, the Devigged_Market_Probability, the Edge, the Decimal_Odds, the stake, the bet result, the profit or loss in units, and the running bankroll after the bet is settled.
3. WHERE Closing_Line_Value is computed for a bet, THE Per_Bet_Log SHALL include the Closing_Line_Value for that bet, and WHERE Closing_Line_Value is not available, THE Per_Bet_Log SHALL mark it as not available.
4. THE Backtest_Component SHALL save the Per_Bet_Log as a timestamped CSV file in the predictions output location consistent with the existing predictions workflow.
5. IF saving the Per_Bet_Log fails, THEN THE Backtest_Component SHALL raise an error indicating the save failure and SHALL retain the computed profit-based metrics.

### Requirement 9: Integration with the Existing Model and Workflow

**User Story:** As the model owner, I want the betting engine to consume the existing calibrated probabilities and fit the current notebook + CSV workflow, so that I add a betting layer without rebuilding the model.

#### Acceptance Criteria

1. THE Betting_EV_Engine SHALL consume Model_Probability values from the existing calibrated model output rather than retraining or replacing the model.
2. WHEN the Betting_EV_Engine runs, THE Betting_EV_Engine SHALL read Model_Probability values from the `Home Win Probability` column produced by the existing prediction workflow.
3. IF the `Home Win Probability` column is absent from the prediction output, THEN THE Betting_EV_Engine SHALL halt without writing betting output and SHALL raise an error indicating the required column is missing.
4. IF a Model_Probability value is missing or outside the range 0.0 to 1.0 inclusive, THEN THE Betting_EV_Engine SHALL exclude the affected row and SHALL record it in the unmatched-games report.
5. THE Betting_EV_Engine SHALL be implemented using the existing Python and pandas stack.
6. THE Betting_EV_Engine SHALL expose all tunable values through a configuration cell or configuration block consistent with the existing notebook CONFIGURATION convention.
7. THE Betting_EV_Engine SHALL write its outputs to separate files and SHALL leave the existing prediction CSV outputs byte-for-byte unchanged.

### Requirement 10: Calibration Dependence and Risk Reporting

**User Story:** As the model owner, I want the engine to make its dependence on calibration explicit and to report honest risk metrics, so that I understand the reliability of its profitability estimates before risking real money.

#### Acceptance Criteria

1. THE Betting_EV_Engine SHALL document that Edge and Expected_Value accuracy depends on the Model_Probability being well calibrated.
2. WHEN the backtest completes, THE Backtest_Component SHALL report the ROI in the backtest summary.
3. WHEN the backtest completes, THE Backtest_Component SHALL report the Max_Drawdown in the backtest summary.
4. WHEN the backtest completes, THE Backtest_Component SHALL report the Closing_Line_Value summary alongside the ROI and Max_Drawdown so that risk and bet quality are visible together with return.
5. WHERE a reliability measure of the Model_Probability over the backtest set is produced, THE Backtest_Component SHALL report the reliability measure in the backtest summary.
6. THE Betting_EV_Engine SHALL present outputs as personal-use analytical results and SHALL NOT present betting recommendations as guaranteed outcomes.

## Assumptions and Open Questions

1. **Odds data source (resolved).** The first/historical implementation targets CSV import of a historical odds archive (one row per game with home and away moneyline prices plus Game_Key fields), containing both opening and closing moneyline lines, kept behind the Odds_Ingestion_Component boundary. The `nba_api` library was evaluated: its live Odds endpoint (`nba_api.live.nba.endpoints.odds.Odds`) returns only current/upcoming games' odds and provides no historical odds, so it cannot supply the past-season closing lines needed for the backtest — CSV import is therefore used for the historical backtest. The `nba_api` live Odds endpoint is the intended future source for the upcoming-games/live path and must be able to slot in behind the same Odds_Ingestion_Component boundary without a rewrite.
2. **Odds format (resolved).** Decimal_Odds is the default; American_Odds is supported via configuration.
3. **De-vig method (resolved).** Proportional (multiplicative) normalization is the chosen default De_Vig_Method, with the method kept configurable so Shin and other methods can be added later.
4. **Closing-line odds (resolved).** The CSV archive is expected to carry both opening and closing lines. CLV is reported only where closing odds are present and is otherwise marked not available, consistent with Requirements 7 and 8.
5. **Market scope (resolved).** This spec covers moneyline (win/lose) bets only. Spreads and totals are out of scope for this iteration.
6. **Units vs currency (resolved).** Bankroll and stakes are tracked in abstract units (capital-agnostic); mapping units to currency is left to the owner.
