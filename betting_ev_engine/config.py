"""Configuration for the Betting EV Engine.

``BettingConfig`` mirrors the notebook ``CONFIGURATION`` cell (ALL_CAPS
variables) as a validated dataclass. All tunable values live here so the engine
is driven entirely by configuration, consistent with the existing notebook
convention.

Validation is split by concern so that each component can validate only what it
needs at the point it needs it, matching the requirements:

- ``validate_thresholds`` -> ThresholdConfigError (Requirement 4.2)
- ``validate_staking``    -> StakingConfigError   (Requirement 5.2)

Structural/type validation of the always-required fields happens in
``__post_init__``.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass, field
from typing import Any

from betting_ev_engine.exceptions import StakingConfigError, ThresholdConfigError

# Odds formats accepted by the ingestion/de-vig boundary. Decimal is the
# default and primary path; American is converted to decimal on ingest.
ODDS_FORMATS = ("decimal", "american")

# Staking strategies supported in the MVP.
STAKING_STRATEGIES = ("flat", "kelly")

# Odds-source schema adapters. "oddsharvester" parses the OddsPortal export
# (stringified per-bookmaker list) and is the source for the "real thing";
# "preview" reads the quick aggregated export (match_date/home_team/away_team/
# home_odds/away_odds/bookmakers_count); "clean" reads HomePrice/AwayPrice
# directly for synthetic data and future sources.
ODDS_SCHEMAS = ("oddsharvester", "preview", "clean")

# De-vig method keys. Only "proportional" ships in the MVP, but the value is
# kept configurable so Post-MVP methods (e.g. "shin") slot in behind the seam.
DEFAULT_DEVIG_METHOD = "proportional"


def _is_number(value: Any) -> bool:
    """True for a real, finite numeric value (bool excluded)."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, numbers.Real):
        return False
    # Reject NaN / inf.
    return value == value and value not in (float("inf"), float("-inf"))


@dataclass
class BettingConfig:
    """All tunable values for a backtest run.

    Field names intentionally use lowercase (Pythonic) while the notebook
    CONFIGURATION cell exposes the same values as ALL_CAPS variables; the driver
    maps one to the other.
    """

    # --- Inputs ---
    prediction_csv: str                 # Model_Probability source (Req 1.1 / 9.2)
    odds_csv: str                       # moneyline odds CSV (Req 1.1)
    split_date: str                     # reused from existing config (Req 6.1)

    # --- Odds interpretation ---
    odds_format: str = "decimal"        # "decimal" (default) | "american" (Req 1.2)
    odds_schema: str = "oddsharvester"  # "oddsharvester" | "clean" (source adapter)
    odds_primary_book: str = "bet365"   # primary bookmaker for the oddsharvester adapter
    team_name_map: dict[str, str] = field(default_factory=dict)  # (Req 1.7)
    devig_method: str = DEFAULT_DEVIG_METHOD                     # (Req 2.5 / 2.6)

    # --- Bet selection thresholds ---
    edge_threshold: float = 0.0         # in [-1, 1] (Req 4.1)
    ev_threshold: float = 0.0           # min EV to bet (Req 4.1)

    # --- Staking / bankroll ---
    staking_strategy: str = "kelly"     # "flat" | "kelly" (Req 5.1)
    kelly_fraction: float = 0.25        # in [0, 1] (Req 5.1)
    flat_stake: float = 1.0             # units, >= 0 (Req 5.1)
    stake_cap: float = 0.05             # fraction of bankroll, in [0, 1] (Req 5.1)
    starting_bankroll: float = 100.0    # > 0 (Req 5.1)

    # --- Output ---
    output_dir: str = "predictions"     # reused output location (Req 8.4)

    def __post_init__(self) -> None:
        if self.odds_format not in ODDS_FORMATS:
            raise ValueError(
                f"odds_format must be one of {ODDS_FORMATS}, got {self.odds_format!r}"
            )
        if self.odds_schema not in ODDS_SCHEMAS:
            raise ValueError(
                f"odds_schema must be one of {ODDS_SCHEMAS}, got {self.odds_schema!r}"
            )
        if not isinstance(self.team_name_map, dict):
            raise ValueError("team_name_map must be a dict of source-name -> abbreviation")
        if not isinstance(self.prediction_csv, str) or not self.prediction_csv:
            raise ValueError("prediction_csv must be a non-empty path string")
        if not isinstance(self.odds_csv, str) or not self.odds_csv:
            raise ValueError("odds_csv must be a non-empty path string")
        if not isinstance(self.split_date, str) or not self.split_date:
            raise ValueError("split_date must be a non-empty date string")

    def validate_thresholds(self) -> None:
        """Validate the bet-selection thresholds.

        Raises ThresholdConfigError if Edge_Threshold or EV_Threshold is missing,
        non-numeric, or out of range. Edge_Threshold must be in [-1, 1].
        (Requirement 4.1, 4.2)
        """
        if not _is_number(self.edge_threshold):
            raise ThresholdConfigError(
                f"edge_threshold must be a finite number, got {self.edge_threshold!r}"
            )
        if not -1.0 <= float(self.edge_threshold) <= 1.0:
            raise ThresholdConfigError(
                f"edge_threshold must be in [-1, 1], got {self.edge_threshold!r}"
            )
        if not _is_number(self.ev_threshold):
            raise ThresholdConfigError(
                f"ev_threshold must be a finite number, got {self.ev_threshold!r}"
            )

    def validate_staking(self) -> None:
        """Validate the staking / bankroll configuration.

        Raises StakingConfigError if any required value is missing, out of range,
        or the strategy is unknown. (Requirement 5.1, 5.2)
        """
        if self.staking_strategy not in STAKING_STRATEGIES:
            raise StakingConfigError(
                f"staking_strategy must be one of {STAKING_STRATEGIES}, "
                f"got {self.staking_strategy!r}"
            )
        if not _is_number(self.starting_bankroll) or float(self.starting_bankroll) <= 0:
            raise StakingConfigError(
                f"starting_bankroll must be a number > 0, got {self.starting_bankroll!r}"
            )
        if not _is_number(self.kelly_fraction) or not 0.0 <= float(self.kelly_fraction) <= 1.0:
            raise StakingConfigError(
                f"kelly_fraction must be in [0, 1], got {self.kelly_fraction!r}"
            )
        if not _is_number(self.flat_stake) or float(self.flat_stake) < 0:
            raise StakingConfigError(
                f"flat_stake must be a number >= 0, got {self.flat_stake!r}"
            )
        if not _is_number(self.stake_cap) or not 0.0 <= float(self.stake_cap) <= 1.0:
            raise StakingConfigError(
                f"stake_cap must be in [0, 1], got {self.stake_cap!r}"
            )
