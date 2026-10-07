"""De_Vig_Component: odds conversion and vig removal.

Converts American->decimal (when configured) and decimal->implied probability,
computes the vig, and removes it with the configured method (proportional by
default) through a registry seam so Post-MVP methods slot in without touching
callers.

All odds are normalized to decimal internally. The functions here are pure and
input-varying, which is why they are covered by property-based tests.

Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Callable

# Tolerance used when asserting the two devigged probabilities sum to 1.
DEVIG_SUM_TOLERANCE = 1e-4


@dataclass(frozen=True)
class DevigExclusion:
    """Marks a game that cannot be devigged, carrying the reason for exclusion.

    Routed to the unmatched-games report rather than raising. (Req 2.7, 2.8)
    """

    reason: str


@dataclass(frozen=True)
class DevigResult:
    """Successful de-vig output for one game.

    All odds are decimal; the two fair probabilities sum to 1 within
    DEVIG_SUM_TOLERANCE. (Req 2.4)
    """

    home_fair_prob: float
    away_fair_prob: float
    home_decimal_odds: float
    away_decimal_odds: float


def _is_finite_number(value: object) -> bool:
    """True for a real, finite number (bool excluded)."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, numbers.Real):
        return False
    return math.isfinite(float(value))


def american_to_decimal(american: float) -> float:
    """Convert an American moneyline price to decimal odds.

    Positive prices: 1 + american / 100. Negative prices: 1 + 100 / |american|.
    Requires |american| >= 100; the result is always > 1.0. (Req 2.1)

    Raises ValueError if the price is non-numeric or |american| < 100.
    """
    if not _is_finite_number(american):
        raise ValueError(f"American odds must be a finite number, got {american!r}")
    american = float(american)
    if abs(american) < 100:
        raise ValueError(f"American odds must have |value| >= 100, got {american!r}")
    if american > 0:
        return 1.0 + american / 100.0
    return 1.0 + 100.0 / abs(american)


def decimal_to_implied(decimal_odds: float) -> float:
    """Convert decimal odds to an implied probability (1 / decimal_odds).

    Requires decimal_odds > 1.0; the result is strictly in (0, 1). (Req 2.2)

    Raises ValueError if the odds are non-numeric or <= 1.0.
    """
    if not _is_finite_number(decimal_odds):
        raise ValueError(f"Decimal odds must be a finite number, got {decimal_odds!r}")
    decimal_odds = float(decimal_odds)
    if decimal_odds <= 1.0:
        raise ValueError(f"Decimal odds must be > 1.0, got {decimal_odds!r}")
    return 1.0 / decimal_odds


def compute_vig(home_implied: float, away_implied: float) -> float:
    """Compute the bookmaker vig for a two-sided market.

    Vig = home_implied + away_implied - 1. (Req 2.3)
    """
    return home_implied + away_implied - 1.0


def proportional_devig(home_implied: float, away_implied: float) -> tuple[float, float]:
    """Remove vig by proportional (multiplicative) normalization.

    Each side's implied probability is divided by the sum of the two, so the
    returned pair sums to 1 and preserves the relative ratio of the inputs.
    (Req 2.5)
    """
    total = home_implied + away_implied
    return home_implied / total, away_implied / total


# De-vig method registry seam. Only "proportional" ships in the MVP; Post-MVP
# methods (e.g. "shin") register here and are selected via config.devig_method,
# with no change to callers. (Req 2.6)
DeVigMethod = Callable[[float, float], tuple[float, float]]

DEVIG_METHODS: dict[str, DeVigMethod] = {
    "proportional": proportional_devig,
}


def _price_to_decimal(price: object, odds_format: str) -> float | None:
    """Normalize a single price to decimal odds, or None if invalid.

    A price is invalid if it is missing, non-numeric, implies decimal <= 1.0
    (decimal format), or has |value| < 100 (American format). (Req 2.7)
    """
    if not _is_finite_number(price):
        return None
    try:
        if odds_format == "american":
            return american_to_decimal(float(price))
        # decimal (default): the value must itself be valid decimal odds
        decimal_odds = float(price)
        if decimal_odds <= 1.0:
            return None
        return decimal_odds
    except ValueError:
        return None


def devig_game(
    home_price: object,
    away_price: object,
    odds_format: str = "decimal",
    method: str = "proportional",
) -> DevigResult | DevigExclusion:
    """Run the full de-vig pipeline for one game.

    Returns a DevigResult with the fair home/away probabilities and the decimal
    odds, or a DevigExclusion when the game must be excluded:

    - invalid price (missing/non-numeric/decimal<=1.0/American |value|<100) (Req 2.7)
    - computed vig < 0 (Req 2.8)

    The de-vig method is dispatched through DEVIG_METHODS (Req 2.6); an unknown
    method is treated as an exclusion reason rather than raising, keeping the
    per-game pipeline total.
    """
    home_decimal = _price_to_decimal(home_price, odds_format)
    away_decimal = _price_to_decimal(away_price, odds_format)
    if home_decimal is None or away_decimal is None:
        return DevigExclusion(reason="invalid_price")

    home_implied = decimal_to_implied(home_decimal)
    away_implied = decimal_to_implied(away_decimal)

    vig = compute_vig(home_implied, away_implied)
    if vig < 0:
        return DevigExclusion(reason="negative_vig")

    devig_fn = DEVIG_METHODS.get(method)
    if devig_fn is None:
        return DevigExclusion(reason=f"unknown_devig_method:{method}")

    home_fair, away_fair = devig_fn(home_implied, away_implied)
    return DevigResult(
        home_fair_prob=home_fair,
        away_fair_prob=away_fair,
        home_decimal_odds=home_decimal,
        away_decimal_odds=away_decimal,
    )
