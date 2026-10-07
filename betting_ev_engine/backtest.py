"""Backtest_Component: chronological, leakage-safe profit backtest.

Iterates the out-of-sample games (Date >= SPLIT_DATE) in deterministic
chronological order, drives staking statefully, settles each bet from the actual
winner, accumulates profit-based metrics, and writes the per-bet log.

The loop is leakage-safe: each bet is sized from the bankroll produced by bets
settled on *earlier* games only, and the current/future game's outcome never
feeds into its own stake. CLV is marked ``not available`` in the MVP (closing
odds are a Post-MVP input), while every other metric is reported.

Requirements: 6.1-6.5, 7.1-7.6, 7.9, 8.1-8.5, 10.1-10.4, 10.6
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from betting_ev_engine import devig, ev, reports, staking
from betting_ev_engine.config import BettingConfig
from betting_ev_engine.exceptions import BetLogSaveError

# CLV is unavailable in the MVP (no closing odds yet). (Req 7.8, 8.3, 10.4)
CLV_NOT_AVAILABLE = "not available"

# Per-bet log column order (design: Per-Bet Log schema). (Req 8.2, 8.3)
BET_LOG_COLUMNS = [
    "Date", "HomeTeam", "AwayTeam", "BetSide",
    "ModelProbability", "DevigMarketProbability", "Edge",
    "DecimalOdds", "Stake", "Result", "ProfitLossUnits",
    "RunningBankroll", "ClosingLineValue",
]

# Timestamp pattern reused from the existing predictions workflow.
TIMESTAMP_PATTERN = "%d%m%Y_%H%M%S"


@dataclass
class BacktestMetrics:
    """Profit-based summary of a backtest run.

    ``roi``, ``win_rate`` and ``max_drawdown`` are None when no bets were placed
    (Req 7.9). ``clv_summary`` is ``not available`` in the MVP (Req 10.4).
    """

    bet_count: int
    units_won: float
    units_lost: float
    roi: float | None
    win_rate: float | None
    max_drawdown: float | None
    bankroll_curve: list[float] = field(default_factory=list)
    starting_bankroll: float = 0.0
    ending_bankroll: float = 0.0
    clv_summary: str | float = CLV_NOT_AVAILABLE
    excluded_count: int = 0


def _max_drawdown(curve: list[float], starting_bankroll: float) -> float:
    """Largest peak-to-trough fractional decline over the bankroll curve.

    The peak starts at the starting bankroll so a drop on the first bet counts.
    Returned value is in [0, 1]. (Req 7.6)
    """
    peak = starting_bankroll
    worst = 0.0
    for value in curve:
        if value > peak:
            peak = value
        if peak > 0:
            drawdown = (peak - value) / peak
            if drawdown > worst:
                worst = drawdown
    return worst


def _bet_side_won(bet_side: str, home_team: str, away_team: str, actual_winner: object) -> bool | None:
    """Did the bet side win? None if the outcome is unknown/unparseable.

    ``actual_winner`` is the winning team's abbreviation (prediction CSV).
    """
    if not isinstance(actual_winner, str) or not actual_winner.strip():
        return None
    winner = actual_winner.strip()
    bet_team = home_team if bet_side == "home" else away_team
    return winner == bet_team


def run_backtest(
    predictions: pd.DataFrame,
    aligned: pd.DataFrame,
    config: BettingConfig,
    extra_excluded: int = 0,
) -> tuple[BacktestMetrics, pd.DataFrame]:
    """Run the chronological, leakage-safe backtest over the aligned games.

    ``aligned`` is the per-game frame from ``align_odds_to_games`` (Date,
    HomeTeam, AwayTeam, GAME_ID, ModelProbHome, HomePrice, AwayPrice,
    ActualWinner). Only games with Date >= SPLIT_DATE are evaluated (Req 6.1),
    processed in ascending (Date, GAME_ID) order (Req 6.2). For each game:
    de-vig -> edge/EV -> select -> size with the pre-game bankroll (Req 6.3) ->
    settle -> append a per-bet-log row.

    Returns the metrics and the per-bet-log DataFrame. ``extra_excluded`` folds
    in exclusions counted upstream (unmatched games/odds) so the reported count
    is complete (Req 6.5).
    """
    config.validate_thresholds()
    config.validate_staking()

    excluded = extra_excluded

    if aligned.empty:
        metrics = BacktestMetrics(
            bet_count=0, units_won=0.0, units_lost=0.0,
            roi=None, win_rate=None, max_drawdown=None,
            bankroll_curve=[], starting_bankroll=float(config.starting_bankroll),
            ending_bankroll=float(config.starting_bankroll),
            clv_summary=CLV_NOT_AVAILABLE, excluded_count=excluded,
        )
        return metrics, pd.DataFrame(columns=BET_LOG_COLUMNS)

    games = aligned.copy()
    # Filter to the out-of-sample set (Req 6.1).
    games = games[games["Date"].astype(str) >= str(config.split_date)]
    # Deterministic ordering by (Date, GAME_ID) (Req 6.2). GAME_ID may be None.
    games["_gid"] = games["GAME_ID"].astype("string").fillna("")
    games = games.sort_values(by=["Date", "_gid"], kind="mergesort").reset_index(drop=True)

    bankroll = float(config.starting_bankroll)
    bankroll_curve: list[float] = []
    bet_rows: list[dict] = []
    units_won = 0.0
    units_lost = 0.0
    winning_bets = 0

    for _, game in games.iterrows():
        result = devig.devig_game(
            game["HomePrice"], game["AwayPrice"],
            odds_format=config.odds_format, method=config.devig_method,
        )
        if isinstance(result, devig.DevigExclusion):
            excluded += 1
            continue

        home_eval = ev.evaluate_side(
            "home", game["ModelProbHome"], result.home_fair_prob, result.home_decimal_odds,
        )
        away_eval = ev.evaluate_side(
            "away", 1.0 - game["ModelProbHome"], result.away_fair_prob, result.away_decimal_odds,
        )
        selected = ev.select_bet(home_eval, away_eval, config)
        if selected is None:
            continue

        # Size with the pre-game bankroll only (leakage-safe, Req 6.3).
        stake = staking.size_bet(
            selected.model_prob, selected.decimal_odds, bankroll, config,
        )
        if stake <= 0:
            continue

        won = _bet_side_won(selected.side, game["HomeTeam"], game["AwayTeam"], game["ActualWinner"])
        if won is None:
            # Cannot settle without an outcome; exclude from the backtest.
            excluded += 1
            continue

        bankroll = staking.settle(bankroll, stake, won, selected.decimal_odds)
        if won:
            profit = stake * (selected.decimal_odds - 1.0)
            units_won += profit
            winning_bets += 1
        else:
            profit = -stake
            units_lost += stake

        bankroll_curve.append(bankroll)
        bet_rows.append({
            "Date": game["Date"],
            "HomeTeam": game["HomeTeam"],
            "AwayTeam": game["AwayTeam"],
            "BetSide": selected.side,
            "ModelProbability": selected.model_prob,
            "DevigMarketProbability": selected.devig_prob,
            "Edge": selected.edge,
            "DecimalOdds": selected.decimal_odds,
            "Stake": stake,
            "Result": "win" if won else "loss",
            "ProfitLossUnits": profit,
            "RunningBankroll": bankroll,
            "ClosingLineValue": CLV_NOT_AVAILABLE,
        })

    bet_log = pd.DataFrame(bet_rows, columns=BET_LOG_COLUMNS)
    bet_count = len(bet_rows)

    if bet_count == 0:
        metrics = BacktestMetrics(
            bet_count=0, units_won=0.0, units_lost=0.0,
            roi=None, win_rate=None, max_drawdown=None,
            bankroll_curve=[], starting_bankroll=float(config.starting_bankroll),
            ending_bankroll=bankroll, clv_summary=CLV_NOT_AVAILABLE,
            excluded_count=excluded,
        )
        return metrics, bet_log

    total_staked = float(bet_log["Stake"].sum())
    net_profit = units_won - units_lost
    roi = net_profit / total_staked if total_staked > 0 else None
    win_rate = winning_bets / bet_count
    max_dd = _max_drawdown(bankroll_curve, float(config.starting_bankroll))

    metrics = BacktestMetrics(
        bet_count=bet_count,
        units_won=units_won,
        units_lost=units_lost,
        roi=roi,
        win_rate=win_rate,
        max_drawdown=max_dd,
        bankroll_curve=bankroll_curve,
        starting_bankroll=float(config.starting_bankroll),
        ending_bankroll=bankroll,
        clv_summary=CLV_NOT_AVAILABLE,
        excluded_count=excluded,
    )
    return metrics, bet_log


def save_bet_log(bet_log: pd.DataFrame, config: BettingConfig) -> str:
    """Save the per-bet log as ``predictions/BetLog_<timestamp>.csv``.

    Returns the written path. Raises BetLogSaveError on failure; the caller
    retains the computed metrics regardless. (Req 8.4, 8.5)
    """
    timestamp = datetime.now().strftime(TIMESTAMP_PATTERN)
    filename = f"BetLog_{timestamp}.csv"
    path = os.path.join(config.output_dir, filename)
    try:
        os.makedirs(config.output_dir, exist_ok=True)
        bet_log.to_csv(path, index=False)
    except OSError as exc:
        raise BetLogSaveError(f"Failed to save per-bet log to {path!r}: {exc}") from exc
    return path
