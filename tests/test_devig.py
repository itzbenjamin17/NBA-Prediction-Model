"""Property-based tests for the De_Vig_Component (betting_ev_engine.devig).

Covers design Correctness Properties 1-4. One property-based test per property,
each running >= 100 generated examples.

Feature: betting-ev-engine
"""

from __future__ import annotations

import math

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from betting_ev_engine.devig import (
    DEVIG_SUM_TOLERANCE,
    DevigExclusion,
    DevigResult,
    american_to_decimal,
    compute_vig,
    decimal_to_implied,
    devig_game,
    proportional_devig,
)

# --- Generators ---

# Valid decimal odds: strictly > 1.0 and bounded well away from pathological
# extremes so float arithmetic stays stable.
decimal_odds = st.floats(min_value=1.0001, max_value=1000.0, allow_nan=False, allow_infinity=False)

# Valid American odds: |value| >= 100.
american_odds = st.one_of(
    st.floats(min_value=100.0, max_value=100000.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=-100000.0, max_value=-100.0, allow_nan=False, allow_infinity=False),
)


def _implied_pair_with_vig_ge_0(draw):
    """Draw two decimal odds whose implied probabilities sum to >= 1 (vig >= 0).

    Real two-sided books always carry a non-negative vig. We construct such a
    pair by drawing a home prob in (0,1) and an explicit non-negative vig, then
    setting the away prob so the two sum to exactly 1 + vig. A small positive
    vig floor keeps the pair clear of the vig<0 boundary under float rounding,
    and both sides are clamped to stay valid probabilities in (0,1).
    """
    home_p = draw(st.floats(min_value=0.05, max_value=0.90, allow_nan=False, allow_infinity=False))
    vig = draw(st.floats(min_value=1e-3, max_value=0.08, allow_nan=False, allow_infinity=False))
    away_p = (1.0 + vig) - home_p
    # Keep away_p a valid, non-degenerate probability.
    away_p = min(max(away_p, 0.02), 0.98)
    return 1.0 / home_p, 1.0 / away_p


implied_pair_vig_ge_0 = st.composite(_implied_pair_with_vig_ge_0)()


# --- Property 1: Odds conversion round-trip and range ---

@settings(max_examples=200)
@given(american_odds)
def test_property_1_american_to_decimal_range(american):
    """Feature: betting-ev-engine, Property 1: Odds conversion round-trip and range.

    American |a| >= 100 -> decimal > 1.0; decimal > 1.0 -> implied in (0,1);
    american -> decimal -> implied -> decimal round-trips within tolerance.
    """
    dec = american_to_decimal(american)
    assert dec > 1.0

    implied = decimal_to_implied(dec)
    assert 0.0 < implied < 1.0

    # round-trip decimal -> implied -> decimal
    assert math.isclose(1.0 / implied, dec, rel_tol=1e-9, abs_tol=1e-9)


@settings(max_examples=200)
@given(decimal_odds)
def test_property_1_decimal_to_implied_range(dec):
    """Feature: betting-ev-engine, Property 1: Odds conversion round-trip and range.

    Any decimal > 1.0 converts to an implied probability strictly in (0, 1),
    and the inverse returns the original decimal.
    """
    implied = decimal_to_implied(dec)
    assert 0.0 < implied < 1.0
    assert math.isclose(1.0 / implied, dec, rel_tol=1e-12, abs_tol=1e-12)


# --- Property 2: De-vig produces a normalized probability pair ---

@settings(max_examples=200)
@given(implied_pair_vig_ge_0)
def test_property_2_devig_normalized_pair(pair):
    """Feature: betting-ev-engine, Property 2: De-vig produces a normalized probability pair.

    For a valid price pair with vig >= 0, the two devigged probabilities are
    each in (0,1) and sum to 1 within 1e-4.
    """
    home_dec, away_dec = pair
    # Restrict to the intended domain: a genuine non-negative vig.
    assume(compute_vig(decimal_to_implied(home_dec), decimal_to_implied(away_dec)) >= 0)
    result = devig_game(home_dec, away_dec, odds_format="decimal", method="proportional")
    assert isinstance(result, DevigResult)
    assert 0.0 < result.home_fair_prob < 1.0
    assert 0.0 < result.away_fair_prob < 1.0
    assert abs((result.home_fair_prob + result.away_fair_prob) - 1.0) <= DEVIG_SUM_TOLERANCE


# --- Property 3: Proportional de-vig preserves the implied-probability ratio ---

@settings(max_examples=200)
@given(implied_pair_vig_ge_0)
def test_property_3_proportional_preserves_ratio(pair):
    """Feature: betting-ev-engine, Property 3: Proportional de-vig preserves the implied-probability ratio.

    home_fair / away_fair == home_implied / away_implied within tolerance.
    """
    home_dec, away_dec = pair
    home_implied = decimal_to_implied(home_dec)
    away_implied = decimal_to_implied(away_dec)

    home_fair, away_fair = proportional_devig(home_implied, away_implied)

    assert math.isclose(
        home_fair / away_fair,
        home_implied / away_implied,
        rel_tol=1e-9,
        abs_tol=1e-9,
    )
    # vig sanity: inputs we generated have vig >= 0
    assert compute_vig(home_implied, away_implied) >= -1e-12


# --- Property 4: Negative-vig and invalid-price games are excluded with a reason ---

@settings(max_examples=200)
@given(
    st.floats(min_value=2.0001, max_value=100.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=2.0001, max_value=100.0, allow_nan=False, allow_infinity=False),
)
def test_property_4_negative_vig_excluded(home_dec, away_dec):
    """Feature: betting-ev-engine, Property 4: Negative-vig and invalid-price games are excluded with a reason.

    Two decimal odds both > 2.0 imply probabilities each < 0.5, so their sum < 1
    (vig < 0): the game must be excluded with reason 'negative_vig'.
    """
    result = devig_game(home_dec, away_dec, odds_format="decimal", method="proportional")
    assert isinstance(result, DevigExclusion)
    assert result.reason == "negative_vig"


@settings(max_examples=200)
@given(
    st.one_of(
        st.none(),
        st.floats(max_value=1.0, allow_nan=False, allow_infinity=False),  # decimal <= 1.0
        st.just(float("nan")),
    ),
    decimal_odds,
)
def test_property_4_invalid_price_excluded(bad_price, good_dec):
    """Feature: betting-ev-engine, Property 4: Negative-vig and invalid-price games are excluded with a reason.

    A missing / non-numeric / decimal<=1.0 price excludes the game with reason
    'invalid_price', regardless of the other (valid) side.
    """
    result = devig_game(bad_price, good_dec, odds_format="decimal", method="proportional")
    assert isinstance(result, DevigExclusion)
    assert result.reason == "invalid_price"


@settings(max_examples=100)
@given(st.floats(min_value=-99.9999, max_value=99.9999, allow_nan=False, allow_infinity=False))
def test_property_4_invalid_american_excluded(small_american):
    """Feature: betting-ev-engine, Property 4: Negative-vig and invalid-price games are excluded with a reason.

    An American price with |value| < 100 is invalid and excludes the game.
    """
    result = devig_game(small_american, 150.0, odds_format="american", method="proportional")
    assert isinstance(result, DevigExclusion)
    assert result.reason == "invalid_price"
