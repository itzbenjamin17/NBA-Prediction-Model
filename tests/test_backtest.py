"""Property-based, unit, and integration tests for the Backtest_Component.

Covers design Correctness Properties 14, 15, 20, 21, 22, 23, 24, 25, plus the
empty-backtest and save-failure paths and an end-to-end integration test.

Feature: betting-ev-engine
"""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from betting_ev_engine import backtest
from betting_ev_engine.backtest import (
    BET_LOG_COLUMNS,
    CLV_NOT_AVAILABLE,
    _max_drawdown,
    run_backtest,
    save_bet_log,
)
from betting_ev_engine.config import BettingConfig
from betting_ev_engine.exceptions import BetLogSaveError


def _config(tmp_path=None, split="2025-01-01", strategy="flat", **kw):
    return BettingConfig(
        prediction_csv="p.csv",
        odds_csv="o.csv",
        split_date=split,
        odds_schema="clean",
        team_name_map={},
        staking_strategy=strategy,
        flat_stake=kw.pop("flat_stake", 1.0),
        stake_cap=kw.pop("stake_cap", 1.0),
        starting_bankroll=kw.pop("starting_bankroll", 100.0),
        edge_threshold=kw.pop("edge_threshold", -1.0),
        ev_threshold=kw.pop("ev_threshold", -10.0),
        output_dir=str(tmp_path) if tmp_path else "predictions",
        **kw,
    )


def _aligned(rows):
    cols = ["Date", "HomeTeam", "AwayTeam", "GAME_ID", "ModelProbHome", "HomePrice", "AwayPrice", "ActualWinner"]
    return pd.DataFrame(rows, columns=cols)


# --- Property 14: only out-of-sample games, deterministic order ---

def test_property_14_out_of_sample_deterministic_order():
    """Feature: betting-ev-engine, Property 14: The backtest evaluates only out-of-sample games in deterministic order.

    Pre-split games are dropped; the per-bet log is in non-decreasing Date order.
    """
    aligned = _aligned([
        {"Date": "2024-12-31", "HomeTeam": "OKC", "AwayTeam": "IND", "GAME_ID": None, "ModelProbHome": 0.9, "HomePrice": 1.5, "AwayPrice": 3.0, "ActualWinner": "OKC"},
        {"Date": "2025-03-02", "HomeTeam": "BOS", "AwayTeam": "NYK", "GAME_ID": None, "ModelProbHome": 0.9, "HomePrice": 1.5, "AwayPrice": 3.0, "ActualWinner": "BOS"},
        {"Date": "2025-01-05", "HomeTeam": "IND", "AwayTeam": "NYK", "GAME_ID": None, "ModelProbHome": 0.9, "HomePrice": 1.5, "AwayPrice": 3.0, "ActualWinner": "IND"},
    ])
    metrics, log = run_backtest(pd.DataFrame(), aligned, _config())
    assert (log["Date"] >= "2025-01-01").all()
    assert list(log["Date"]) == sorted(log["Date"])
    assert "2024-12-31" not in set(log["Date"])


# --- Property 15: leakage-safe sizing ---

def test_property_15_leakage_safe_sizing():
    """Feature: betting-ev-engine, Property 15: Bet sizing is leakage-safe.

    Perturbing a later game's outcome does not change an earlier bet's stake.
    """
    base = _aligned([
        {"Date": "2025-01-05", "HomeTeam": "OKC", "AwayTeam": "IND", "GAME_ID": None, "ModelProbHome": 0.9, "HomePrice": 1.5, "AwayPrice": 3.0, "ActualWinner": "OKC"},
        {"Date": "2025-01-06", "HomeTeam": "BOS", "AwayTeam": "NYK", "GAME_ID": None, "ModelProbHome": 0.9, "HomePrice": 1.5, "AwayPrice": 3.0, "ActualWinner": "BOS"},
    ])
    perturbed = base.copy()
    perturbed.loc[1, "ActualWinner"] = "NYK"  # flip the later game's outcome

    config = _config(strategy="kelly", kelly_fraction=0.5, stake_cap=1.0)
    _, log_a = run_backtest(pd.DataFrame(), base, config)
    _, log_b = run_backtest(pd.DataFrame(), perturbed, config)

    # First bet's stake is identical regardless of the later outcome.
    assert log_a.iloc[0]["Stake"] == pytest.approx(log_b.iloc[0]["Stake"])


# --- Property 20 & 21: ROI/unit reconciliation and bet-count/win-rate ---

def test_property_20_21_roi_units_count_winrate():
    """Feature: betting-ev-engine, Property 20: ROI and unit totals reconcile with the per-bet log; Property 21: count and win rate derive from the log.

    ROI == net profit / total staked; units_won - units_lost == net profit; bet
    count == rows; win rate == winners / count.
    """
    aligned = _aligned([
        {"Date": "2025-01-05", "HomeTeam": "OKC", "AwayTeam": "IND", "GAME_ID": None, "ModelProbHome": 0.9, "HomePrice": 1.5, "AwayPrice": 3.0, "ActualWinner": "OKC"},
        {"Date": "2025-01-06", "HomeTeam": "BOS", "AwayTeam": "NYK", "GAME_ID": None, "ModelProbHome": 0.9, "HomePrice": 1.5, "AwayPrice": 3.0, "ActualWinner": "NYK"},
    ])
    metrics, log = run_backtest(pd.DataFrame(), aligned, _config())
    net = metrics.units_won - metrics.units_lost
    total_staked = log["Stake"].sum()
    assert metrics.roi == pytest.approx(net / total_staked)
    assert metrics.bet_count == len(log)
    winners = (log["Result"] == "win").sum()
    assert metrics.win_rate == pytest.approx(winners / metrics.bet_count)
    assert log["ProfitLossUnits"].sum() == pytest.approx(net)


# --- Property 22: bankroll curve tracks per-bet P/L ---

def test_property_22_bankroll_curve():
    """Feature: betting-ev-engine, Property 22: The bankroll curve tracks per-bet profit and loss.

    One curve entry per bet; each equals the previous bankroll plus signed P/L.
    """
    aligned = _aligned([
        {"Date": "2025-01-05", "HomeTeam": "OKC", "AwayTeam": "IND", "GAME_ID": None, "ModelProbHome": 0.9, "HomePrice": 1.5, "AwayPrice": 3.0, "ActualWinner": "OKC"},
        {"Date": "2025-01-06", "HomeTeam": "BOS", "AwayTeam": "NYK", "GAME_ID": None, "ModelProbHome": 0.9, "HomePrice": 1.5, "AwayPrice": 3.0, "ActualWinner": "NYK"},
    ])
    metrics, log = run_backtest(pd.DataFrame(), aligned, _config())
    assert len(metrics.bankroll_curve) == metrics.bet_count
    prev = metrics.starting_bankroll
    for i, bankroll in enumerate(metrics.bankroll_curve):
        assert bankroll == pytest.approx(prev + log.iloc[i]["ProfitLossUnits"])
        prev = bankroll


# --- Property 23: max drawdown in [0,1] matching reference ---

@settings(max_examples=200)
@given(st.lists(st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False), min_size=1, max_size=20),
       st.floats(min_value=0.01, max_value=1000.0, allow_nan=False, allow_infinity=False))
def test_property_23_max_drawdown(curve, start):
    """Feature: betting-ev-engine, Property 23: Max drawdown is a fraction in [0, 1] matching the reference computation.

    _max_drawdown lies in [0, 1] and equals a straightforward reference.
    """
    dd = _max_drawdown(curve, start)
    assert 0.0 <= dd <= 1.0

    peak = start
    worst = 0.0
    for v in curve:
        peak = max(peak, v)
        if peak > 0:
            worst = max(worst, (peak - v) / peak)
    assert dd == pytest.approx(worst)


# --- Property 24: per-bet log contains every required field ---

def test_property_24_per_bet_log_fields():
    """Feature: betting-ev-engine, Property 24: The per-bet log contains every required field for each placed bet.

    Every required column is present and populated; CLV is 'not available'.
    """
    aligned = _aligned([
        {"Date": "2025-01-05", "HomeTeam": "OKC", "AwayTeam": "IND", "GAME_ID": None, "ModelProbHome": 0.9, "HomePrice": 1.5, "AwayPrice": 3.0, "ActualWinner": "OKC"},
    ])
    _, log = run_backtest(pd.DataFrame(), aligned, _config())
    assert list(log.columns) == BET_LOG_COLUMNS
    row = log.iloc[0]
    for col in BET_LOG_COLUMNS:
        assert pd.notna(row[col])
    assert row["ClosingLineValue"] == CLV_NOT_AVAILABLE


# --- Empty backtest (Req 7.9) ---

def test_empty_backtest_undefined_metrics():
    """No qualifying bets -> count 0 and ROI/win-rate/drawdown undefined. (Req 7.9)"""
    # Thresholds impossible to clear -> no bets.
    config = _config(edge_threshold=1.0, ev_threshold=100.0)
    aligned = _aligned([
        {"Date": "2025-01-05", "HomeTeam": "OKC", "AwayTeam": "IND", "GAME_ID": None, "ModelProbHome": 0.5, "HomePrice": 1.9, "AwayPrice": 1.9, "ActualWinner": "OKC"},
    ])
    metrics, log = run_backtest(pd.DataFrame(), aligned, config)
    assert metrics.bet_count == 0
    assert metrics.roi is None
    assert metrics.win_rate is None
    assert metrics.max_drawdown is None
    assert log.empty


# --- Save-failure path (Req 8.5) ---

def test_save_bet_log_failure_raises(tmp_path, monkeypatch):
    """A save failure raises BetLogSaveError while metrics stay intact. (Req 8.5)"""
    config = _config(tmp_path=tmp_path)

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_csv", boom)
    log = pd.DataFrame([{c: 0 for c in BET_LOG_COLUMNS}])
    with pytest.raises(BetLogSaveError):
        save_bet_log(log, config)


def test_save_bet_log_writes_timestamped_file(tmp_path):
    """The per-bet log is written as BetLog_<timestamp>.csv. (Req 8.4)"""
    config = _config(tmp_path=tmp_path)
    log = pd.DataFrame([{c: ("x" if isinstance(c, str) else 0) for c in BET_LOG_COLUMNS}])
    path = save_bet_log(log, config)
    assert path.replace("\\", "/").split("/")[-1].startswith("BetLog_")
    assert path.endswith(".csv")


# --- Property 25 + integration: existing prediction CSV unchanged ---

def test_property_25_integration_end_to_end(tmp_path):
    """Feature: betting-ev-engine, Property 25: Running the engine leaves the existing prediction CSVs unchanged.

    End-to-end over a tiny fixture: post-split games only, per-bet log written,
    and the prediction CSV is byte-for-byte identical after the run.
    """
    from betting_ev_engine import ingestion

    pred_path = tmp_path / "pred.csv"
    pd.DataFrame({
        "Date": ["2024-12-31", "2025-01-05", "2025-01-06"],
        "Team": ["OKC", "OKC", "BOS"],
        "Opp": ["IND", "IND", "NYK"],
        "Home Win Probability": [0.9, 0.9, 0.8],
        "Predicted Winner": ["OKC", "OKC", "BOS"],
        "Actual Winner": ["OKC", "OKC", "NYK"],
        "Correct": [True, True, False],
    }).to_csv(pred_path, index=False)

    odds_path = tmp_path / "odds.csv"
    pd.DataFrame({
        "Date": ["2024-12-31", "2025-01-05", "2025-01-06"],
        "HomeTeam": ["OKC", "OKC", "BOS"],
        "AwayTeam": ["IND", "IND", "NYK"],
        "HomePrice": [1.5, 1.5, 1.6],
        "AwayPrice": [3.0, 3.0, 2.6],
    }).to_csv(odds_path, index=False)

    before = hashlib.sha256(pred_path.read_bytes()).hexdigest()

    config = BettingConfig(
        prediction_csv=str(pred_path), odds_csv=str(odds_path), split_date="2025-01-01",
        odds_schema="clean", team_name_map={}, staking_strategy="flat",
        flat_stake=1.0, stake_cap=1.0, starting_bankroll=100.0,
        edge_threshold=-1.0, ev_threshold=-10.0, output_dir=str(tmp_path),
    )

    predictions = ingestion.load_predictions(config)
    loaded = ingestion.load_odds(config)
    alignment = ingestion.align_odds_to_games(predictions, loaded.odds, config, carried_unmatched_games=loaded.unmatched_games)
    metrics, log = run_backtest(predictions, alignment.aligned, config, extra_excluded=len(alignment.unmatched_games))
    path = save_bet_log(log, config)

    # Only the two post-split games are evaluated.
    assert metrics.bet_count == 2
    assert (log["Date"] >= "2025-01-01").all()
    assert metrics.clv_summary == CLV_NOT_AVAILABLE
    # Prediction CSV is byte-for-byte unchanged (Req 9.7).
    after = hashlib.sha256(pred_path.read_bytes()).hexdigest()
    assert before == after
