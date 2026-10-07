"""Property-based and unit tests for the Staking_Component (betting_ev_engine.staking).

Covers design Correctness Properties 10-13, plus the staking-config error path.

Feature: betting-ev-engine
"""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from betting_ev_engine.config import BettingConfig
from betting_ev_engine.exceptions import StakingConfigError
from betting_ev_engine.staking import (
    KELLY_ZERO_EPSILON,
    apply_caps,
    flat_stake,
    full_kelly_fraction,
    kelly_stake,
    settle,
    size_bet,
)

# --- Generators ---

probs = st.floats(min_value=0.001, max_value=0.999, allow_nan=False, allow_infinity=False)
decimal_odds = st.floats(min_value=1.01, max_value=50.0, allow_nan=False, allow_infinity=False)
bankrolls = st.floats(min_value=0.0, max_value=1_000_000.0, allow_nan=False, allow_infinity=False)
positive_bankrolls = st.floats(min_value=0.01, max_value=1_000_000.0, allow_nan=False, allow_infinity=False)
fractions = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
raw_stakes = st.floats(min_value=-100.0, max_value=1_000_000.0, allow_nan=False, allow_infinity=False)


def _config(strategy="kelly", kelly_fraction=0.25, flat=1.0, stake_cap=0.05, bankroll=100.0):
    return BettingConfig(
        prediction_csv="p.csv",
        odds_csv="o.csv",
        split_date="2026-01-01",
        staking_strategy=strategy,
        kelly_fraction=kelly_fraction,
        flat_stake=flat,
        stake_cap=stake_cap,
        starting_bankroll=bankroll,
    )


# --- Property 10: Flat strategy assigns the configured stake ---

@settings(max_examples=100)
@given(st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False))
def test_property_10_flat_stake(flat_amount):
    """Feature: betting-ev-engine, Property 10: Flat strategy assigns the configured stake.

    Under the flat strategy, the pre-cap stake equals the configured flat amount.
    """
    config = _config(strategy="flat", flat=flat_amount)
    assert flat_stake(config) == flat_amount


# --- Property 11: Kelly fraction matches the formula and is zero at or below fair value ---

@settings(max_examples=300)
@given(probs, decimal_odds, fractions, positive_bankrolls)
def test_property_11_kelly_formula_and_zero_at_fair(model_prob, dec, kfrac, bankroll):
    """Feature: betting-ev-engine, Property 11: Kelly fraction matches the formula and is zero at or below fair value.

    full_kelly_fraction equals the formula; the recommended stake is that times
    KELLY_FRACTION times bankroll; and when the full fraction is <= 0 (incl. at
    fair odds where model_prob == 1/dec) the stake is 0.
    """
    b = dec - 1.0
    expected_full = (model_prob * b - (1.0 - model_prob)) / b
    assert math.isclose(full_kelly_fraction(model_prob, dec), expected_full, rel_tol=1e-9, abs_tol=1e-12)

    config = _config(strategy="kelly", kelly_fraction=kfrac, bankroll=bankroll)
    stake = kelly_stake(model_prob, dec, bankroll, config)

    if expected_full <= KELLY_ZERO_EPSILON:
        assert stake == 0.0
    else:
        assert math.isclose(stake, expected_full * kfrac * bankroll, rel_tol=1e-9, abs_tol=1e-12)

    # At fair odds the full Kelly fraction is ~0 (within float dust), so no bet.
    fair_prob = 1.0 / dec
    assert full_kelly_fraction(fair_prob, dec) <= KELLY_ZERO_EPSILON
    assert kelly_stake(fair_prob, dec, bankroll, config) == 0.0


# --- Property 12: Stake is bounded by the cap, the bankroll, and non-negativity ---

@settings(max_examples=300)
@given(raw_stakes, bankrolls, fractions)
def test_property_12_stake_bounded(raw_stake, bankroll, stake_cap):
    """Feature: betting-ev-engine, Property 12: Stake is bounded by the cap, the bankroll, and non-negativity.

    0 <= stake <= min(STAKE_CAP*bankroll, bankroll), cap applied before the
    bankroll limit; stake is 0 when bankroll <= 0.
    """
    config = _config(stake_cap=stake_cap)
    stake = apply_caps(raw_stake, bankroll, config)

    assert stake >= 0.0
    if bankroll <= 0:
        assert stake == 0.0
    else:
        upper = min(stake_cap * bankroll, bankroll)
        assert stake <= upper + 1e-9


# --- Property 13: Settlement updates the bankroll by the realized profit or loss ---

@settings(max_examples=300)
@given(positive_bankrolls, st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
       st.booleans(), decimal_odds)
def test_property_13_settlement_updates_bankroll(bankroll, stake, won, dec):
    """Feature: betting-ev-engine, Property 13: Settlement updates the bankroll by the realized profit or loss.

    Win -> + stake*(dec-1); loss -> - stake; result == previous bankroll plus the
    signed profit/loss.
    """
    new_bankroll = settle(bankroll, stake, won, dec)
    if won:
        signed = stake * (dec - 1.0)
    else:
        signed = -stake
    assert math.isclose(new_bankroll, bankroll + signed, rel_tol=1e-9, abs_tol=1e-9)


# --- size_bet integration of the ordering ---

@settings(max_examples=200)
@given(probs, decimal_odds, positive_bankrolls, fractions, fractions)
def test_size_bet_respects_ordering(model_prob, dec, bankroll, kfrac, stake_cap):
    """size_bet never exceeds min(cap*bankroll, bankroll) and is non-negative."""
    config = _config(strategy="kelly", kelly_fraction=kfrac, stake_cap=stake_cap, bankroll=bankroll)
    stake = size_bet(model_prob, dec, bankroll, config)
    assert 0.0 <= stake <= min(stake_cap * bankroll, bankroll) + 1e-9


# --- Staking config error path (Req 5.2) ---

@pytest.mark.parametrize("kwargs", [
    {"strategy": "martingale"},        # unknown strategy
    {"kelly_fraction": 1.5},           # out of [0,1]
    {"kelly_fraction": -0.1},          # out of [0,1]
    {"flat": -1.0},                    # < 0
    {"stake_cap": 2.0},                # out of [0,1]
    {"bankroll": 0.0},                 # not > 0
    {"bankroll": -5.0},                # not > 0
])
def test_validate_staking_raises(kwargs):
    """Invalid staking config raises StakingConfigError (Req 5.2)."""
    config = _config(**kwargs)
    with pytest.raises(StakingConfigError):
        config.validate_staking()
