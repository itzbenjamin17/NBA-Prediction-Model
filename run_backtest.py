"""Driver for the Betting EV Engine profit backtest.

Wires the configuration block to the pipeline: load predictions + odds ->
align -> chronological, leakage-safe backtest -> metrics summary -> per-bet log
save. Mirrors the notebook ``CONFIGURATION`` convention (ALL_CAPS variables at
the top), so the same values can be lifted into a notebook cell unchanged.

This is a personal-use analytical tool. The reported figures are backtest
estimates, not guaranteed outcomes, and their accuracy depends on the model's
``Home Win Probability`` being well calibrated (Req 10.1, 10.6).

Run:  python run_backtest.py
"""

from __future__ import annotations

from betting_ev_engine import backtest, ingestion
from betting_ev_engine.config import BettingConfig
from betting_ev_engine.team_names import ODDSPORTAL_TEAM_TO_ABBR

# ===== BETTING EV ENGINE CONFIGURATION =====
# Odds source: the full OddsHarvester (OddsPortal) export carrying every
# bookmaker per game; ODDS_PRIMARY_BOOK selects the one book used for betting
# (bet365 for the real backtest). The "preview" and "clean" schemas remain
# available for the quick aggregated export and synthetic data respectively.
PREDICTION_CSV    = "predictions/Predictions_10062026_180102.csv"  # Model_Probability source (Req 9.2)
ODDS_CSV          = "nba_odds_2025_26.csv"        # moneyline odds CSV (Req 1.1)
ODDS_FORMAT       = "decimal"                     # "decimal" | "american" (Req 1.2)
ODDS_SCHEMA       = "oddsharvester"               # "oddsharvester" (bet365) | "preview" | "clean"
ODDS_PRIMARY_BOOK = "bet365"                      # primary bookmaker (oddsharvester path only)
TEAM_NAME_MAP     = ODDSPORTAL_TEAM_TO_ABBR       # odds-source name -> abbreviation (Req 1.7)
DEVIG_METHOD      = "proportional"                # de-vig seam (Req 2.5, 2.6)
EDGE_THRESHOLD    = 0.02                           # in [-1, 1] (Req 4.1)
EV_THRESHOLD      = 0.0                            # min EV to bet (Req 4.1)
STAKING_STRATEGY  = "kelly"                        # "flat" | "kelly" (Req 5.1)
KELLY_FRACTION    = 0.25                           # in [0, 1] (Req 5.1)
FLAT_STAKE        = 1.0                            # units, >= 0 (Req 5.1)
STAKE_CAP         = 0.05                           # fraction of bankroll, in [0, 1] (Req 5.1)
STARTING_BANKROLL = 100.0                          # > 0 (Req 5.1)
SPLIT_DATE        = "2026-03-01"                   # out-of-sample cutoff (Req 6.1)
OUTPUT_DIR        = "predictions"                  # reused output location (Req 8.4)


def build_config() -> BettingConfig:
    """Build a validated BettingConfig from the configuration block."""
    return BettingConfig(
        prediction_csv=PREDICTION_CSV,
        odds_csv=ODDS_CSV,
        split_date=SPLIT_DATE,
        odds_format=ODDS_FORMAT,
        odds_schema=ODDS_SCHEMA,
        odds_primary_book=ODDS_PRIMARY_BOOK,
        team_name_map=TEAM_NAME_MAP,
        devig_method=DEVIG_METHOD,
        edge_threshold=EDGE_THRESHOLD,
        ev_threshold=EV_THRESHOLD,
        staking_strategy=STAKING_STRATEGY,
        kelly_fraction=KELLY_FRACTION,
        flat_stake=FLAT_STAKE,
        stake_cap=STAKE_CAP,
        starting_bankroll=STARTING_BANKROLL,
        output_dir=OUTPUT_DIR,
    )


def _fmt(value, pct=False):
    """Format an optional numeric metric, honoring the undefined (None) case."""
    if value is None:
        return "undefined"
    return f"{value * 100:.2f}%" if pct else f"{value:.4f}"


def run(config: BettingConfig | None = None, *, save: bool = True):
    """Run the full pipeline and print a backtest summary.

    Returns ``(metrics, bet_log, alignment)`` for programmatic use.
    """
    config = config or build_config()

    predictions = ingestion.load_predictions(config)
    loaded = ingestion.load_odds(config)
    alignment = ingestion.align_odds_to_games(
        predictions, loaded.odds, config,
        carried_unmatched_games=loaded.unmatched_games,
    )

    excluded_upstream = len(alignment.unmatched_games)
    metrics, bet_log = backtest.run_backtest(
        predictions, alignment.aligned, config, extra_excluded=excluded_upstream,
    )

    saved_path = None
    if save and metrics.bet_count > 0:
        saved_path = backtest.save_bet_log(bet_log, config)

    _print_summary(metrics, alignment, saved_path)
    return metrics, bet_log, alignment


def _print_summary(metrics, alignment, saved_path):
    """Print the honest, risk-forward backtest summary. (Req 10.1-10.4, 10.6)"""
    print("=" * 60)
    print("BETTING EV ENGINE - BACKTEST SUMMARY (personal-use analytics)")
    print("=" * 60)
    print(f"Bets placed:          {metrics.bet_count}")
    print(f"ROI:                  {_fmt(metrics.roi, pct=True)}")
    print(f"Win rate:             {_fmt(metrics.win_rate, pct=True)}")
    print(f"Units won / lost:     {metrics.units_won:.4f} / {metrics.units_lost:.4f}")
    print(f"Starting bankroll:    {metrics.starting_bankroll:.4f}")
    print(f"Ending bankroll:      {metrics.ending_bankroll:.4f}")
    print(f"Max drawdown:         {_fmt(metrics.max_drawdown, pct=True)}")
    print(f"Closing line value:   {metrics.clv_summary}")
    print(f"Excluded games:       {metrics.excluded_count}")
    print(f"Unmatched odds:       {len(alignment.unmatched_odds)}")
    print(f"Unmatched games:      {len(alignment.unmatched_games)}")
    if saved_path:
        print(f"Per-bet log saved to: {saved_path}")
    print("-" * 60)
    print(
        "Note: edge and EV accuracy depend on the model's Home Win Probability\n"
        "being well calibrated. These are backtest estimates for personal\n"
        "analysis only, not guaranteed outcomes."
    )
    print("=" * 60)


if __name__ == "__main__":
    run()
