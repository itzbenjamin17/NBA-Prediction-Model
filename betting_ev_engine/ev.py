"""EV_Engine_Component: edge, expected value, and bet selection.

Derives both-side model probabilities from the home win probability, computes
edge and expected value per side, and selects the qualifying bet with threshold
rules and tie-breaks.

Thresholds are validated once (via BettingConfig.validate_thresholds) before any
selection runs; invalid/missing thresholds raise ThresholdConfigError rather
than running selection.

Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

from betting_ev_engine.config import BettingConfig

# Expected-value tie tolerance for two-side selection (Req 4.5).
EV_TIE_TOLERANCE = 1e-4


@dataclass(frozen=True)
class SideEval:
    """The full evaluation of one side (home or away) of a game.

    Records all five decision fields required by Req 3.5.
    """

    side: str            # "home" | "away"
    model_prob: float
    devig_prob: float
    edge: float
    decimal_odds: float
    ev: float


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if not isinstance(value, numbers.Real):
        return False
    return math.isfinite(float(value))


def model_probabilities(home_win_prob: object) -> tuple[float, float]:
    """Derive (home, away) model probabilities from the home win probability.

    away = 1 - home. The home probability must be a finite number in [0, 1].
    (Req 3.1)

    Raises ValueError if the input is missing/non-numeric/out of range; callers
    translate this into an unmatched-games exclusion. (Req 3.2)
    """
    if not _is_finite_number(home_win_prob):
        raise ValueError(f"home win probability must be a finite number, got {home_win_prob!r}")
    home = float(home_win_prob)
    if not 0.0 <= home <= 1.0:
        raise ValueError(f"home win probability must be in [0, 1], got {home!r}")
    return home, 1.0 - home


def edge(model_prob: float, devig_prob: float) -> float:
    """Edge for a side: model_prob - devig_prob, bounded to [-1, 1]. (Req 3.3)"""
    raw = model_prob - devig_prob
    return max(-1.0, min(1.0, raw))


def expected_value(model_prob: float, decimal_odds: float) -> float:
    """Expected value of a one-unit stake on a side.

    EV = model_prob * (decimal_odds - 1) - (1 - model_prob). (Req 3.4)
    """
    return model_prob * (decimal_odds - 1.0) - (1.0 - model_prob)


def evaluate_side(
    side: str,
    model_prob: float,
    devig_prob: float,
    decimal_odds: float,
) -> SideEval:
    """Build the full SideEval for one side, recording all decision fields.

    (Req 3.5)
    """
    return SideEval(
        side=side,
        model_prob=model_prob,
        devig_prob=devig_prob,
        edge=edge(model_prob, devig_prob),
        decimal_odds=decimal_odds,
        ev=expected_value(model_prob, decimal_odds),
    )


def _qualifies(side: SideEval, config: BettingConfig) -> bool:
    """True if a side clears both thresholds. (Req 4.3)"""
    return side.edge >= config.edge_threshold and side.ev >= config.ev_threshold


def select_bet(
    home: SideEval,
    away: SideEval,
    config: BettingConfig,
) -> SideEval | None:
    """Select the qualifying bet for a game, or None if neither side qualifies.

    A side qualifies when its edge >= EDGE_THRESHOLD and its EV >= EV_THRESHOLD
    (Req 4.3). If both qualify, the higher-EV side is chosen (Req 4.4); on an EV
    tie within EV_TIE_TOLERANCE, the higher-edge side is chosen (Req 4.5). If no
    side qualifies, no bet is placed (Req 4.6).

    Thresholds are validated up front; invalid/missing thresholds raise
    ThresholdConfigError instead of running selection. (Req 4.1, 4.2)
    """
    config.validate_thresholds()

    home_ok = _qualifies(home, config)
    away_ok = _qualifies(away, config)

    if home_ok and away_ok:
        if abs(home.ev - away.ev) <= EV_TIE_TOLERANCE:
            # EV tie -> break by higher edge (Req 4.5).
            return home if home.edge >= away.edge else away
        # Otherwise prefer higher EV (Req 4.4).
        return home if home.ev > away.ev else away
    if home_ok:
        return home
    if away_ok:
        return away
    return None
