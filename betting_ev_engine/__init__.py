"""Betting EV Engine.

A decision-and-evaluation layer on top of the existing NBA Prediction Model.
It consumes the calibrated per-game home-win probabilities already produced by
the model (the ``Home Win Probability`` column of the prediction CSVs), aligns
bookmaker moneyline odds to the same games, removes the bookmaker vig to recover
fair-market probabilities, computes edge and expected value, selects qualifying
bets, sizes them against a tracked bankroll, and runs a chronological,
leakage-safe profit backtest.

The engine never retrains or replaces the model, and it leaves the existing
prediction CSVs byte-for-byte unchanged.

Odds are normalized to decimal internally; the ingestion/de-vig boundary is the
only place where the input odds format matters.
"""

from betting_ev_engine.config import BettingConfig
from betting_ev_engine.exceptions import (
    BetLogSaveError,
    BettingEngineError,
    MissingProbabilityColumnError,
    OddsSourceError,
    StakingConfigError,
    ThresholdConfigError,
)

__all__ = [
    "BettingConfig",
    "BettingEngineError",
    "OddsSourceError",
    "MissingProbabilityColumnError",
    "ThresholdConfigError",
    "StakingConfigError",
    "BetLogSaveError",
]
