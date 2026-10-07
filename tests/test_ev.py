"""Property-based and unit tests for the EV_Engine_Component (betting_ev_engine.ev).

Covers design Correctness Properties 5-9, plus the threshold-config error path.

Feature: betting-ev-engine
"""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from betting_ev_engine.config import BettingConfig
from betting_ev_engine.exceptions import ThresholdConfigError
from betting_ev_engine.ev import (
    EV_TIE_TOLERANCE,
    SideEval,
    edge,
    evaluate_side,
    expected_value,
    model_probabilities,
    select_bet,
)

# --- Generators ---

probs = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
open_probs = st.floats(min_value=0.001, max_value=0.999, allow_nan=False, allow_infinity=False)
decimal_odds = st.floats(min_value=1.0001, max_value=1000.0, allow_nan=False, allow_infinity=False)


def _config(edge_threshold=0.0, ev_threshold=0.0):
    return BettingConfig(
        prediction_csv="p.csv",
        odds_csv="o.csv",
        split_date="2026-01-01",
        edge_threshold=edge_threshold,
        ev_threshold=ev_threshold,
    )


# --- Property 5: Edge is the bounded model-minus-market difference ---

@settings(max_examples=200)
@given(probs, probs)
def test_property_5_edge_bounded_and_away_complement(model_prob, devig_prob):
    """Feature: betting-ev-engine, Property 5: Edge is the bounded model-minus-market difference.

    Edge == clamp(model - devig, [-1, 1]) and always lies in [-1, 1]; the away
    model probability equals 1 - home.
    """
    e = edge(model_prob, devig_prob)
    assert -1.0 <= e <= 1.0
    # within range, edge equals the raw difference
    raw = model_prob - devig_prob
    if -1.0 <= raw <= 1.0:
        assert math.isclose(e, raw, rel_tol=1e-12, abs_tol=1e-12)

    home, away = model_probabilities(model_prob)
    assert math.isclose(home + away, 1.0, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(home, model_prob, rel_tol=1e-12, abs_tol=1e-12)


# --- Property 6: EV matches the one-unit formula and is sign-consistent with edge at fair odds ---

@settings(max_examples=200)
@given(open_probs, decimal_odds)
def test_property_6_ev_formula_and_sign_consistency(model_prob, dec):
    """Feature: betting-ev-engine, Property 6: Expected value matches the one-unit formula and is sign-consistent with edge at fair odds.

    EV == p*(dec-1) - (1-p); when the market is fair (devig = 1/dec), the sign of
    EV matches the sign of the edge.
    """
    ev = expected_value(model_prob, dec)
    assert math.isclose(ev, model_prob * (dec - 1.0) - (1.0 - model_prob), rel_tol=1e-9, abs_tol=1e-12)

    fair_devig = 1.0 / dec
    e = edge(model_prob, fair_devig)
    # Sign agreement (both positive, both negative, or both ~0).
    if abs(e) > 1e-9 and abs(ev) > 1e-9:
        assert (ev > 0) == (e > 0)


# --- Property 7: Every evaluated side records all five decision fields ---

@settings(max_examples=200)
@given(open_probs, open_probs, decimal_odds)
def test_property_7_side_eval_records_all_fields(model_prob, devig_prob, dec):
    """Feature: betting-ev-engine, Property 7: Every evaluated side records all five decision fields.

    SideEval carries model_prob, devig_prob, edge, decimal_odds, and ev, all populated.
    """
    s = evaluate_side("home", model_prob, devig_prob, dec)
    assert isinstance(s, SideEval)
    for value in (s.model_prob, s.devig_prob, s.edge, s.decimal_odds, s.ev):
        assert value is not None
        assert math.isfinite(value)
    assert math.isclose(s.edge, edge(model_prob, devig_prob), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(s.ev, expected_value(model_prob, dec), rel_tol=1e-9, abs_tol=1e-12)


# --- Property 8: Bet qualification respects both thresholds ---

@settings(max_examples=300)
@given(open_probs, open_probs, decimal_odds, open_probs, open_probs, decimal_odds,
       st.floats(min_value=-0.5, max_value=0.5), st.floats(min_value=-0.5, max_value=0.5))
def test_property_8_qualification_respects_thresholds(
    hp, hdp, hdec, ap, adp, adec, edge_thr, ev_thr
):
    """Feature: betting-ev-engine, Property 8: Bet qualification respects both thresholds.

    A side is selectable only if edge >= EDGE_THRESHOLD and EV >= EV_THRESHOLD;
    when no side clears both, no bet is placed.
    """
    config = _config(edge_threshold=edge_thr, ev_threshold=ev_thr)
    home = evaluate_side("home", hp, hdp, hdec)
    away = evaluate_side("away", ap, adp, adec)

    def qualifies(s):
        return s.edge >= edge_thr and s.ev >= ev_thr

    selected = select_bet(home, away, config)

    if not qualifies(home) and not qualifies(away):
        assert selected is None
    else:
        assert selected is not None
        # a selected side must itself qualify
        assert qualifies(selected)


# --- Property 9: Two-side selection prefers higher EV, breaking ties by edge ---

@settings(max_examples=300)
@given(open_probs, open_probs, decimal_odds, open_probs, open_probs, decimal_odds)
def test_property_9_selection_prefers_ev_then_edge(hp, hdp, hdec, ap, adp, adec):
    """Feature: betting-ev-engine, Property 9: Two-side selection prefers higher EV, breaking ties by edge.

    When both sides qualify, the higher-EV side wins; on an EV tie within
    tolerance, the higher-edge side wins.
    """
    # Use permissive thresholds so both sides qualify whenever possible.
    config = _config(edge_threshold=-1.0, ev_threshold=-10.0)
    home = evaluate_side("home", hp, hdp, hdec)
    away = evaluate_side("away", ap, adp, adec)

    selected = select_bet(home, away, config)
    assert selected is not None  # thresholds guarantee qualification

    if abs(home.ev - away.ev) <= EV_TIE_TOLERANCE:
        expected = home if home.edge >= away.edge else away
    else:
        expected = home if home.ev > away.ev else away
    assert selected.side == expected.side


# --- Threshold config error path (Req 4.2) ---

@pytest.mark.parametrize("edge_thr, ev_thr", [
    (2.0, 0.0),        # edge_threshold out of [-1, 1]
    (-1.5, 0.0),       # edge_threshold out of [-1, 1]
    (float("nan"), 0.0),
    (0.0, float("nan")),
])
def test_select_bet_raises_on_invalid_thresholds(edge_thr, ev_thr):
    """Invalid/missing thresholds raise ThresholdConfigError instead of running selection (Req 4.2)."""
    config = _config(edge_threshold=edge_thr, ev_threshold=ev_thr)
    home = evaluate_side("home", 0.6, 0.5, 2.0)
    away = evaluate_side("away", 0.4, 0.5, 2.5)
    with pytest.raises(ThresholdConfigError):
        select_bet(home, away, config)
