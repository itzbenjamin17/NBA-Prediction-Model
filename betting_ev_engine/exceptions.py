"""Custom exception types for the Betting EV Engine.

These make failure causes explicit and testable. The engine fails loudly on
configuration and I/O problems (raising these exceptions) and excludes-with-a-
reason on per-game data problems (routing to the exclusion reports instead of
raising).
"""


class BettingEngineError(Exception):
    """Base class for all Betting EV Engine errors."""


class OddsSourceError(BettingEngineError):
    """Raised when the odds source is missing, unreadable, or lacks required
    columns (home price, away price, and the Game_Key fields).

    When raised, no odds are loaded and the game dataset is left unchanged.
    (Requirement 1.8)
    """


class MissingProbabilityColumnError(BettingEngineError):
    """Raised when the ``Home Win Probability`` column is absent from the
    prediction output.

    When raised, the engine halts without writing any betting output.
    (Requirement 9.3)
    """


class ThresholdConfigError(BettingEngineError):
    """Raised when the Edge_Threshold or EV_Threshold is missing, non-numeric,
    or outside its permitted range.

    When raised, bet selection does not run. (Requirement 4.2)
    """


class StakingConfigError(BettingEngineError):
    """Raised when a required staking configuration value is missing, out of
    range, or names an unknown staking strategy.

    When raised, the staking component does not initialize and the current
    bankroll is left unchanged. (Requirement 5.2)
    """


class BetLogSaveError(BettingEngineError):
    """Raised when saving the per-bet log to disk fails.

    The computed profit-based metrics are retained even when this is raised.
    (Requirement 8.5)
    """
