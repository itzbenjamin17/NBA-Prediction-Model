"""Exclusion report helpers.

Builds the unmatched-odds report (odds records that could not be aligned to
exactly one game, or had an unmapped team name) and the unmatched-games report
(games excluded for missing odds, invalid odds/vig, or missing/invalid model
probability), each recording a reason per exclusion so nothing is dropped
silently.

The reports are plain pandas DataFrames with a fixed set of columns so they are
easy to inspect, concatenate, and persist alongside the per-bet log. Every row
carries a ``reason`` describing why the record was excluded.

Requirements: 1.5, 1.6, 1.7, 2.7, 2.8, 3.2, 6.5, 9.4
"""

from __future__ import annotations

import pandas as pd

# Columns for the unmatched-odds report: the odds record identity plus a reason.
UNMATCHED_ODDS_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "reason"]

# Columns for the unmatched-games report: the game identity plus a reason.
UNMATCHED_GAMES_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "reason"]


def empty_unmatched_odds() -> pd.DataFrame:
    """An empty unmatched-odds report with the canonical columns."""
    return pd.DataFrame(columns=UNMATCHED_ODDS_COLUMNS)


def empty_unmatched_games() -> pd.DataFrame:
    """An empty unmatched-games report with the canonical columns."""
    return pd.DataFrame(columns=UNMATCHED_GAMES_COLUMNS)


def unmatched_odds_report(records: list[dict]) -> pd.DataFrame:
    """Build an unmatched-odds report from a list of exclusion records.

    Each record should carry the odds identity (Date, HomeTeam, AwayTeam) and a
    ``reason`` (e.g. ``no_match``, ``multiple_matches``, ``unmapped_team``).
    (Req 1.5, 1.7)
    """
    return pd.DataFrame(records, columns=UNMATCHED_ODDS_COLUMNS)


def unmatched_games_report(records: list[dict]) -> pd.DataFrame:
    """Build an unmatched-games report from a list of exclusion records.

    Each record should carry the game identity (Date, HomeTeam, AwayTeam) and a
    ``reason`` (e.g. ``no_odds``, ``invalid_price``, ``negative_vig``,
    ``invalid_model_prob``). (Req 1.6, 2.7, 2.8, 3.2, 6.5, 9.4)
    """
    return pd.DataFrame(records, columns=UNMATCHED_GAMES_COLUMNS)


def concat_games_reports(*frames: pd.DataFrame) -> pd.DataFrame:
    """Concatenate several unmatched-games reports into one.

    Empty frames are ignored so the canonical columns are always preserved.
    """
    non_empty = [f for f in frames if f is not None and not f.empty]
    if not non_empty:
        return empty_unmatched_games()
    return pd.concat(non_empty, ignore_index=True)[UNMATCHED_GAMES_COLUMNS]
