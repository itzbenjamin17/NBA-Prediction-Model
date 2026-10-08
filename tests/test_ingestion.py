"""Property-based and unit tests for the Odds_Ingestion_Component.

Covers design Correctness Properties 16, 17, 18, 19, plus the source-error and
missing-column paths.

Feature: betting-ev-engine
"""

from __future__ import annotations

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from betting_ev_engine.config import BettingConfig
from betting_ev_engine.exceptions import (
    MissingProbabilityColumnError,
    OddsSourceError,
)
from betting_ev_engine.ingestion import (
    align_odds_to_games,
    load_odds,
    load_predictions,
    normalize_team,
)

TEAM_MAP = {
    "Oklahoma City Thunder": "OKC",
    "Indiana Pacers": "IND",
    "Boston Celtics": "BOS",
    "New York Knicks": "NYK",
}


def _config(tmp_path, odds_name="odds.csv", pred_name="pred.csv", schema="clean", team_map=None):
    return BettingConfig(
        prediction_csv=str(tmp_path / pred_name),
        odds_csv=str(tmp_path / odds_name),
        split_date="2025-01-01",
        odds_schema=schema,
        team_name_map=team_map if team_map is not None else dict(TEAM_MAP),
    )


# --- normalize_team / Property 19: case & whitespace insensitive, unmapped excluded ---

team_names = st.sampled_from(list(TEAM_MAP.keys()))
case_whitespace = st.sampled_from(["{}", " {}", "{} ", "  {}  ", "{}"])


@settings(max_examples=200)
@given(team_names, st.integers(min_value=0, max_value=4))
def test_property_19_team_mapping_case_whitespace(name, pad):
    """Feature: betting-ev-engine, Property 19: Team-name mapping is case- and whitespace-insensitive, excluding unmapped names.

    A name differing only by case/whitespace maps to the same abbreviation; an
    unmapped name returns None.
    """
    variant = (" " * pad) + name.upper() + (" " * pad)
    assert normalize_team(variant, TEAM_MAP) == TEAM_MAP[name]
    assert normalize_team(variant.lower(), TEAM_MAP) == TEAM_MAP[name]
    # Unmapped name -> None (routed to unmatched-odds by the aligner).
    assert normalize_team("Nonexistent Team", TEAM_MAP) is None


def test_normalize_team_identity_when_empty_map():
    """An empty mapping passes the cleaned name through (identity fallback)."""
    assert normalize_team("  OKC ", {}) == "OKC"
    assert normalize_team(None, {}) is None


# --- Property 17: alignment attaches each odds record to its game (GAME_ID precedence) ---

@settings(max_examples=100)
@given(st.integers(min_value=1, max_value=6))
def test_property_17_alignment_per_game(n):
    """Feature: betting-ev-engine, Property 17: Alignment attaches each odds record to its matching game with GAME_ID precedence.

    Each odds record aligns to its own game by Game_Key; distinct games get
    distinct odds.
    """
    teams = [("OKC", "IND"), ("BOS", "NYK"), ("IND", "BOS"), ("NYK", "OKC"), ("OKC", "BOS"), ("IND", "NYK")]
    preds = pd.DataFrame({
        "Date": [f"2025-02-0{i+1}" for i in range(n)],
        "HomeTeam": [teams[i][0] for i in range(n)],
        "AwayTeam": [teams[i][1] for i in range(n)],
        "ModelProbHome": [0.5 for _ in range(n)],
        "ActualWinner": [teams[i][0] for i in range(n)],
    })
    odds = pd.DataFrame({
        "Date": [f"2025-02-0{i+1}" for i in range(n)],
        "HomeTeam": [teams[i][0] for i in range(n)],
        "AwayTeam": [teams[i][1] for i in range(n)],
        "HomePrice": [1.8 for _ in range(n)],
        "AwayPrice": [2.1 for _ in range(n)],
    })
    config = BettingConfig(
        prediction_csv="p.csv", odds_csv="o.csv", split_date="2025-01-01",
        odds_schema="clean", team_name_map={},
    )
    result = align_odds_to_games(preds, odds, config)
    assert len(result.aligned) == n
    assert result.unmatched_odds.empty
    assert result.unmatched_games.empty


def test_alignment_game_id_precedence():
    """GAME_ID aligns even when Date/team fields differ. (Req 1.4)"""
    preds = pd.DataFrame({
        "Date": ["2025-02-01"], "HomeTeam": ["OKC"], "AwayTeam": ["IND"],
        "GAME_ID": ["0022400001"], "ModelProbHome": [0.6], "ActualWinner": ["OKC"],
    })
    odds = pd.DataFrame({
        "Date": ["1999-01-01"], "HomeTeam": ["OKC"], "AwayTeam": ["IND"],
        "GAME_ID": ["0022400001"], "HomePrice": [1.5], "AwayPrice": [2.8],
    })
    config = BettingConfig(
        prediction_csv="p.csv", odds_csv="o.csv", split_date="2025-01-01",
        odds_schema="clean", team_name_map={},
    )
    result = align_odds_to_games(preds, odds, config)
    assert len(result.aligned) == 1
    assert result.aligned.iloc[0]["HomePrice"] == 1.5


# --- Property 18: unmatched odds / odds-less games routed with correct reasons ---

def test_property_18_unmatched_routing():
    """Feature: betting-ev-engine, Property 18: Unmatched odds and odds-less games are routed to the correct report with a reason.

    No-match and multiple-match odds go to unmatched_odds with the right reason;
    a game with no odds goes to unmatched_games.
    """
    preds = pd.DataFrame({
        "Date": ["2025-02-01", "2025-02-02", "2025-02-03"],
        "HomeTeam": ["OKC", "BOS", "IND"],
        "AwayTeam": ["IND", "NYK", "NYK"],
        "ModelProbHome": [0.5, 0.5, 0.5],
        "ActualWinner": ["OKC", "BOS", "IND"],
    })
    odds = pd.DataFrame({
        # matches OKC/IND game
        # no_match: wrong date
        # odds for BOS/NYK present, game present too -> aligned
        "Date": ["2025-02-01", "2099-01-01", "2025-02-02"],
        "HomeTeam": ["OKC", "OKC", "BOS"],
        "AwayTeam": ["IND", "IND", "NYK"],
        "HomePrice": [1.8, 1.8, 1.9],
        "AwayPrice": [2.1, 2.1, 2.0],
    })
    config = BettingConfig(
        prediction_csv="p.csv", odds_csv="o.csv", split_date="2025-01-01",
        odds_schema="clean", team_name_map={},
    )
    result = align_odds_to_games(preds, odds, config)
    reasons = set(result.unmatched_odds["reason"])
    assert "no_match" in reasons
    # IND/NYK game has no odds record -> unmatched_games with reason no_odds.
    assert (result.unmatched_games["reason"] == "no_odds").any()


def test_alignment_multiple_matches():
    """Two odds records for the same game -> multiple_matches. (Req 1.5)"""
    preds = pd.DataFrame({
        "Date": ["2025-02-01"], "HomeTeam": ["OKC"], "AwayTeam": ["IND"],
        "ModelProbHome": [0.5], "ActualWinner": ["OKC"],
    })
    odds = pd.DataFrame({
        "Date": ["2025-02-01", "2025-02-01"],
        "HomeTeam": ["OKC", "OKC"], "AwayTeam": ["IND", "IND"],
        "HomePrice": [1.8, 1.7], "AwayPrice": [2.1, 2.2],
    })
    config = BettingConfig(
        prediction_csv="p.csv", odds_csv="o.csv", split_date="2025-01-01",
        odds_schema="clean", team_name_map={},
    )
    result = align_odds_to_games(preds, odds, config)
    assert len(result.aligned) == 1
    assert (result.unmatched_odds["reason"] == "multiple_matches").any()


# --- Property 16: games missing a model prob or odds are excluded and counted ---

def test_property_16_invalid_prob_excluded():
    """Feature: betting-ev-engine, Property 16: Games missing a model probability or odds are excluded and counted.

    A game with an out-of-range model probability is excluded with reason
    invalid_model_prob and never aligned.
    """
    preds = pd.DataFrame({
        "Date": ["2025-02-01", "2025-02-02"],
        "HomeTeam": ["OKC", "BOS"],
        "AwayTeam": ["IND", "NYK"],
        "ModelProbHome": [None, 0.5],
        "ActualWinner": ["OKC", "BOS"],
    })
    odds = pd.DataFrame({
        "Date": ["2025-02-01", "2025-02-02"],
        "HomeTeam": ["OKC", "BOS"], "AwayTeam": ["IND", "NYK"],
        "HomePrice": [1.8, 1.9], "AwayPrice": [2.1, 2.0],
    })
    config = BettingConfig(
        prediction_csv="p.csv", odds_csv="o.csv", split_date="2025-01-01",
        odds_schema="clean", team_name_map={},
    )
    result = align_odds_to_games(preds, odds, config)
    assert len(result.aligned) == 1
    assert (result.unmatched_games["reason"] == "invalid_model_prob").any()


# --- Source-error / missing-column paths ---

def test_load_odds_missing_file_raises(tmp_path):
    """A missing odds source raises OddsSourceError. (Req 1.8)"""
    config = _config(tmp_path, schema="clean")
    with pytest.raises(OddsSourceError):
        load_odds(config)


def test_load_odds_missing_columns_raises(tmp_path):
    """A clean odds source missing required columns raises OddsSourceError. (Req 1.8)"""
    path = tmp_path / "odds.csv"
    pd.DataFrame({"Date": ["2025-02-01"], "HomeTeam": ["OKC"]}).to_csv(path, index=False)
    config = _config(tmp_path, schema="clean")
    with pytest.raises(OddsSourceError):
        load_odds(config)


def test_load_predictions_missing_column_raises(tmp_path):
    """A prediction source without 'Home Win Probability' raises. (Req 9.3)"""
    path = tmp_path / "pred.csv"
    pd.DataFrame({"Date": ["2025-02-01"], "Team": ["OKC"], "Opp": ["IND"]}).to_csv(path, index=False)
    config = _config(tmp_path)
    with pytest.raises(MissingProbabilityColumnError):
        load_predictions(config)


def test_load_predictions_reads_home_win_probability(tmp_path):
    """Predictions load Model_Probability from the 'Home Win Probability' column. (Req 9.2)"""
    path = tmp_path / "pred.csv"
    pd.DataFrame({
        "Date": ["2025-02-01"], "Team": ["OKC"], "Opp": ["IND"],
        "Home Win Probability": [0.62], "Predicted Winner": ["OKC"],
        "Actual Winner": ["OKC"], "Correct": [True],
    }).to_csv(path, index=False)
    config = _config(tmp_path)
    frame = load_predictions(config)
    assert frame.iloc[0]["ModelProbHome"] == pytest.approx(0.62)
    assert frame.iloc[0]["HomeTeam"] == "OKC"
    assert frame.iloc[0]["AwayTeam"] == "IND"


def test_load_odds_preview_schema(tmp_path):
    """The preview adapter parses the quick aggregated export into clean schema."""
    path = tmp_path / "preview.csv"
    pd.DataFrame({
        "match_date": ["2026-01-15", "2026-01-16"],
        "home_team": ["Brooklyn Nets", "Boston Celtics"],
        "away_team": ["Cleveland Cavaliers", "New York Knicks"],
        "home_odds": [2.18, 1.55],
        "away_odds": [1.72, 2.45],
        "bookmakers_count": [16, 14],
    }).to_csv(path, index=False)
    config = _config(tmp_path, odds_name="preview.csv", schema="preview")
    loaded = load_odds(config)
    assert len(loaded.odds) == 2
    assert set(["Date", "HomeTeam", "AwayTeam", "HomePrice", "AwayPrice"]).issubset(loaded.odds.columns)
    first = loaded.odds.iloc[0]
    assert first["Date"] == "2026-01-15"
    assert first["HomeTeam"] == "Brooklyn Nets"
    assert first["HomePrice"] == pytest.approx(2.18)
    assert first["AwayPrice"] == pytest.approx(1.72)


def test_load_odds_preview_missing_columns_raises(tmp_path):
    """A preview source missing required columns raises OddsSourceError. (Req 1.8)"""
    path = tmp_path / "preview.csv"
    pd.DataFrame({"match_date": ["2026-01-15"], "home_team": ["Brooklyn Nets"]}).to_csv(path, index=False)
    config = _config(tmp_path, odds_name="preview.csv", schema="preview")
    with pytest.raises(OddsSourceError):
        load_odds(config)


def test_load_odds_preview_invalid_row_excluded(tmp_path):
    """A preview row with a non-numeric price is excluded with a reason."""
    path = tmp_path / "preview.csv"
    pd.DataFrame({
        "match_date": ["2026-01-15", "2026-01-16"],
        "home_team": ["Brooklyn Nets", "Boston Celtics"],
        "away_team": ["Cleveland Cavaliers", "New York Knicks"],
        "home_odds": [2.18, "n/a"],
        "away_odds": [1.72, 2.45],
        "bookmakers_count": [16, 14],
    }).to_csv(path, index=False)
    config = _config(tmp_path, odds_name="preview.csv", schema="preview")
    loaded = load_odds(config)
    assert len(loaded.odds) == 1
    assert (loaded.unmatched_games["reason"] == "invalid_preview_row").any()


def test_load_odds_oddsharvester_sample():
    """The OddsHarvester adapter parses the real sample CSV via bet365."""
    config = BettingConfig(
        prediction_csv="p.csv",
        odds_csv="nba_bet365_sample.csv",
        split_date="2025-01-01",
        odds_schema="oddsharvester",
        odds_primary_book="bet365",
    )
    loaded = load_odds(config)
    assert not loaded.odds.empty
    assert set(["Date", "HomeTeam", "AwayTeam", "HomePrice", "AwayPrice"]).issubset(loaded.odds.columns)
    # Prices are decimals > 1.
    assert (loaded.odds["HomePrice"] > 1.0).all()
