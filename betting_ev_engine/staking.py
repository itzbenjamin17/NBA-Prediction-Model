"""Staking_Component: stake sizing and bankroll tracking.

Sizes each qualifying bet by the active strategy (flat or fractional Kelly),
applies the stake cap then the bankroll limit, and updates the bankroll on
settlement.

Stake ordering is critical and enforced here:
    1. strategy stake (flat amount, or full Kelly fraction * KELLY_FRACTION * bankroll)
    2. cap at STAKE_CAP * bankroll
    3. limit to the current bankroll
    4. zero if bankroll <= 0

Staking config is validated once (via BettingConfig.validate_staking) before any
sizing; invalid config raises StakingConfigError and leaves the bankroll
unchanged.

Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9
"""

from __future__ import annotations

from betting_ev_engine.config import BettingConfig


def flat_stake(config: BettingConfig) -> float:
    """The configured flat stake amount. (Req 5.3)"""
    return float(config.flat_stake)


# Kelly fractions at or below this magnitude are treated as zero. At fair odds
# the exact fraction is 0, but 1/decimal_odds is not exactly representable in
# floating point, so the computed fraction can be a dust-sized positive number
# (~1e-18). Without this floor the engine would place meaningless near-zero
# stakes at fair odds. (Supports Req 5.5.)
KELLY_ZERO_EPSILON = 1e-12


def full_kelly_fraction(model_prob: float, decimal_odds: float) -> float:
    """Full Kelly stake fraction for a side.

    f* = (model_prob * (decimal_odds - 1) - (1 - model_prob)) / (decimal_odds - 1)

    This is the fraction of bankroll a full-Kelly bettor would stake. It is <= 0
    exactly when the bet has no positive edge at these odds. (Req 5.4)
    """
    b = decimal_odds - 1.0
    return (model_prob * b - (1.0 - model_prob)) / b


def kelly_stake(
    model_prob: float,
    decimal_odds: float,
    bankroll: float,
    config: BettingConfig,
) -> float:
    """Fractional-Kelly stake (before caps).

    recommended fraction = full_kelly_fraction * KELLY_FRACTION
    stake = recommended fraction * bankroll

    Returns 0 when the full Kelly fraction is <= 0 (no bet). (Req 5.4, 5.5)
    """
    f_full = full_kelly_fraction(model_prob, decimal_odds)
    if f_full <= KELLY_ZERO_EPSILON:
        return 0.0
    return f_full * float(config.kelly_fraction) * bankroll


def apply_caps(raw_stake: float, bankroll: float, config: BettingConfig) -> float:
    """Apply the stake cap and bankroll limit, in the required order.

    stake = min(raw_stake, STAKE_CAP * bankroll)   (cap first, Req 5.6)
    stake = min(stake, bankroll)                    (bankroll limit, Req 5.7)
    returns 0 if bankroll <= 0                       (Req 5.8)

    Also clamps a negative raw stake to 0 so stakes are never negative.
    """
    if bankroll <= 0:
        return 0.0
    stake = max(0.0, raw_stake)
    stake = min(stake, float(config.stake_cap) * bankroll)  # Req 5.6
    stake = min(stake, bankroll)                            # Req 5.7
    return stake


def size_bet(
    model_prob: float,
    decimal_odds: float,
    bankroll: float,
    config: BettingConfig,
) -> float:
    """Size a single qualifying bet end-to-end under the active strategy.

    Chooses the strategy stake (flat or Kelly) then applies the caps in order.
    (Req 5.3, 5.4, 5.6, 5.7, 5.8)
    """
    if config.staking_strategy == "flat":
        raw = flat_stake(config)
    else:  # "kelly" (validated by config.validate_staking)
        raw = kelly_stake(model_prob, decimal_odds, bankroll, config)
    return apply_caps(raw, bankroll, config)


def settle(bankroll: float, stake: float, won: bool, decimal_odds: float) -> float:
    """Update the bankroll after a bet is settled.

    Win  -> bankroll + stake * (decimal_odds - 1)
    Loss -> bankroll - stake
    (Req 5.9)
    """
    if won:
        return bankroll + stake * (decimal_odds - 1.0)
    return bankroll - stake
