"""Odds_Ingestion_Component: load odds and align them to games.

Loads the odds CSV, normalizes team names via the configurable mapping, aligns
each odds record to exactly one game (by GAME_ID when present, else by
Game_Key), reads Model_Probability from the prediction CSV, and routes
unmatched records and odds-less games to the exclusion reports.

This module owns the source-specific messiness (the OddsHarvester/OddsPortal
export format) behind an adapter so every downstream component sees the clean
internal schema only.

Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 9.1, 9.2, 9.3, 9.4
(tasks 5-7)
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

import pandas as pd

from betting_ev_engine.config import BettingConfig
from betting_ev_engine.exceptions import (
    MissingProbabilityColumnError,
    OddsSourceError,
)
from betting_ev_engine import reports

# Clean internal odds schema produced by the ingestion boundary. Every
# downstream component depends on exactly these columns.
CLEAN_ODDS_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "HomePrice", "AwayPrice"]

# OddsHarvester period we accept (full game including overtime).
ODDSHARVESTER_PERIOD = "FullIncludingOT"


@dataclass
class LoadedOdds:
    """Odds loaded and normalized to the clean internal schema, plus any
    adapter-stage exclusions (e.g. primary book missing)."""

    odds: pd.DataFrame                       # clean schema, one row per game
    unmatched_games: pd.DataFrame = field(   # adapter-stage game exclusions
        default_factory=lambda: pd.DataFrame(columns=["Date", "HomeTeam", "AwayTeam", "reason"])
    )


def normalize_team(name: object, mapping: dict[str, str]) -> str | None:
    """Map an odds-source team name to the game-dataset abbreviation.

    Matching ignores letter case and leading/trailing whitespace. Returns the
    mapped abbreviation, or None if the name has no mapping entry. (Req 1.7)

    An empty mapping is treated as identity (useful when the odds source already
    uses the dataset's abbreviations), still applying case/whitespace tolerance.
    """
    if not isinstance(name, str):
        return None
    cleaned = name.strip()
    if not cleaned:
        return None
    # Build a case/whitespace-insensitive lookup once per call is cheap for the
    # small (30-team) mapping; callers that care can pre-normalize.
    norm_map = {k.strip().casefold(): v for k, v in mapping.items()}
    key = cleaned.casefold()
    if key in norm_map:
        return norm_map[key]
    if not mapping:
        # Identity fallback: no mapping configured -> pass the cleaned name through.
        return cleaned
    return None


def _extract_date(raw: object) -> str | None:
    """Extract the ISO date (YYYY-MM-DD) from an OddsHarvester timestamp.

    Input looks like '2025-06-23 00:00:00 UTC'. Returns None if unparseable.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    token = raw.strip().split()[0]  # date portion before the time
    try:
        return pd.to_datetime(token).strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        return None


def _select_primary_book(market_cell: object, primary_book: str) -> tuple[float, float] | None:
    """Parse the stringified per-bookmaker list and return (home, away) decimal
    prices for the configured primary book, or None if absent/unparseable.

    The cell is a Python-literal (single-quoted) list of dicts, so it is parsed
    with ast.literal_eval, not json.loads. '1' = home price, '2' = away price.
    Only FullIncludingOT entries are considered.
    """
    if not isinstance(market_cell, str) or not market_cell.strip():
        return None
    try:
        books = ast.literal_eval(market_cell)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(books, list):
        return None

    target = primary_book.strip().casefold()
    for book in books:
        if not isinstance(book, dict):
            continue
        if book.get("period") not in (None, ODDSHARVESTER_PERIOD):
            continue
        name = str(book.get("bookmaker_name", "")).strip().casefold()
        if name != target:
            continue
        try:
            home = float(book["1"])
            away = float(book["2"])
        except (KeyError, ValueError, TypeError):
            return None
        return home, away
    return None


def _load_oddsharvester(df: pd.DataFrame, config: BettingConfig) -> LoadedOdds:
    """Adapter: transform a raw OddsHarvester export into the clean schema.

    Games whose primary book is missing or whose market cell is unparseable are
    excluded with reason 'primary_book_missing'. (Design: source adapter)
    """
    required = {"match_date", "home_team", "away_team", "home_away_market"}
    missing = required - set(df.columns)
    if missing:
        raise OddsSourceError(
            f"OddsHarvester odds source missing required columns: {sorted(missing)}"
        )

    rows: list[dict] = []
    excluded: list[dict] = []
    for _, r in df.iterrows():
        date = _extract_date(r["match_date"])
        home_name = r["home_team"]
        away_name = r["away_team"]
        prices = _select_primary_book(r["home_away_market"], config.odds_primary_book)
        if date is None or prices is None:
            excluded.append({
                "Date": date,
                "HomeTeam": home_name,
                "AwayTeam": away_name,
                "reason": "primary_book_missing",
            })
            continue
        rows.append({
            "Date": date,
            "HomeTeam": home_name,
            "AwayTeam": away_name,
            "HomePrice": prices[0],
            "AwayPrice": prices[1],
        })

    odds = pd.DataFrame(rows, columns=CLEAN_ODDS_COLUMNS)
    unmatched = pd.DataFrame(excluded, columns=["Date", "HomeTeam", "AwayTeam", "reason"])
    return LoadedOdds(odds=odds, unmatched_games=unmatched)


# Raw column names of the "preview" quick export.
PREVIEW_REQUIRED_COLUMNS = ("match_date", "home_team", "away_team", "home_odds", "away_odds")


def _load_preview(df: pd.DataFrame) -> LoadedOdds:
    """Adapter: transform the quick "preview" export into the clean schema.

    The preview export is one aggregated row per game with decimal
    ``home_odds`` / ``away_odds`` and full team names (e.g. "Brooklyn Nets"),
    plus a ``bookmakers_count``. This is the fast path for iteration; the
    ``oddsharvester`` (bet365) adapter remains the source for the real backtest.

    A row whose date or price is unparseable is excluded with reason
    ``invalid_preview_row`` so the game surfaces in the unmatched reports rather
    than being dropped silently.
    """
    missing = set(PREVIEW_REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise OddsSourceError(
            f"Preview odds source missing required columns: {sorted(missing)}"
        )

    rows: list[dict] = []
    excluded: list[dict] = []
    for _, r in df.iterrows():
        date = _extract_date(r["match_date"])
        try:
            home_price = float(r["home_odds"])
            away_price = float(r["away_odds"])
        except (TypeError, ValueError):
            home_price = away_price = None  # type: ignore[assignment]
        # Reject NaN prices (e.g. a non-numeric cell coerced to NaN on read).
        if home_price is not None and home_price != home_price:
            home_price = None  # type: ignore[assignment]
        if away_price is not None and away_price != away_price:
            away_price = None  # type: ignore[assignment]
        if date is None or home_price is None or away_price is None:
            excluded.append({
                "Date": date,
                "HomeTeam": r["home_team"],
                "AwayTeam": r["away_team"],
                "reason": "invalid_preview_row",
            })
            continue
        rows.append({
            "Date": date,
            "HomeTeam": r["home_team"],
            "AwayTeam": r["away_team"],
            "HomePrice": home_price,
            "AwayPrice": away_price,
        })

    odds = pd.DataFrame(rows, columns=CLEAN_ODDS_COLUMNS)
    unmatched = pd.DataFrame(excluded, columns=["Date", "HomeTeam", "AwayTeam", "reason"])
    return LoadedOdds(odds=odds, unmatched_games=unmatched)


def _load_clean(df: pd.DataFrame) -> LoadedOdds:
    """Load a CSV already in (or close to) the clean internal schema."""
    missing = set(CLEAN_ODDS_COLUMNS) - set(df.columns)
    if missing:
        raise OddsSourceError(
            f"Clean odds source missing required columns: {sorted(missing)}"
        )
    odds = df[CLEAN_ODDS_COLUMNS].copy()
    odds["Date"] = odds["Date"].map(_extract_date)
    return LoadedOdds(odds=odds)


def load_odds(config: BettingConfig) -> LoadedOdds:
    """Load the odds CSV and normalize it to the clean internal schema.

    Dispatches to the configured source adapter (`odds_schema`). Raises
    OddsSourceError when the source is missing/unreadable or lacks required
    columns; in that case no odds are loaded and the game dataset is untouched.
    (Req 1.1, 1.8)
    """
    try:
        df = pd.read_csv(config.odds_csv)
    except FileNotFoundError as exc:
        raise OddsSourceError(f"Odds source not found: {config.odds_csv!r}") from exc
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise OddsSourceError(f"Odds source could not be read: {config.odds_csv!r}") from exc

    if config.odds_schema == "oddsharvester":
        return _load_oddsharvester(df, config)
    if config.odds_schema == "preview":
        return _load_preview(df)
    return _load_clean(df)


# --- Prediction CSV integration (task 7) ---------------------------------

# Prediction CSV contract (verified in the design): Team is the home team and
# Opp is the away team, both 3-letter abbreviations; Home Win Probability is the
# Model_Probability source; Actual Winner settles the bet.
PREDICTION_PROB_COLUMN = "Home Win Probability"
PREDICTION_REQUIRED_COLUMNS = ["Date", "Team", "Opp", "Actual Winner"]


def _coerce_model_prob(value: object) -> float | None:
    """Coerce a Home Win Probability cell to a float in [0, 1], or None.

    Missing, non-numeric, or out-of-range values yield None so the caller can
    route the row to the unmatched-games report. (Req 9.4)
    """
    try:
        prob = float(value)
    except (TypeError, ValueError):
        return None
    if prob != prob:  # NaN
        return None
    if not 0.0 <= prob <= 1.0:
        return None
    return prob


def load_predictions(config: BettingConfig) -> pd.DataFrame:
    """Load the prediction CSV into the engine's internal frame.

    Reads Model_Probability from the ``Home Win Probability`` column and maps
    ``Team``->home, ``Opp``->away, carrying ``Date`` and ``Actual Winner`` for
    settlement. Rows with a missing/non-numeric/out-of-range probability keep a
    ``ModelProbHome`` of NaN so alignment can route them to the unmatched-games
    report. (Req 9.1, 9.2, 9.4)

    Raises MissingProbabilityColumnError (and writes no output) when the
    ``Home Win Probability`` column is absent. (Req 9.3)
    """
    try:
        df = pd.read_csv(config.prediction_csv)
    except FileNotFoundError as exc:
        raise OddsSourceError(
            f"Prediction source not found: {config.prediction_csv!r}"
        ) from exc

    if PREDICTION_PROB_COLUMN not in df.columns:
        raise MissingProbabilityColumnError(
            f"Prediction source {config.prediction_csv!r} is missing the required "
            f"{PREDICTION_PROB_COLUMN!r} column"
        )

    out = pd.DataFrame({
        "Date": df["Date"].map(_extract_date),
        "HomeTeam": df["Team"],
        "AwayTeam": df["Opp"],
        "ModelProbHome": df[PREDICTION_PROB_COLUMN].map(_coerce_model_prob),
        "ActualWinner": df["Actual Winner"] if "Actual Winner" in df.columns else None,
    })
    return out


# --- Game <-> odds alignment (task 6) ------------------------------------


@dataclass
class AlignmentResult:
    """The outcome of aligning odds records to games.

    - ``aligned``: one row per evaluable game, carrying the model probability
      and the mapped odds prices.
    - ``unmatched_odds``: odds records excluded for no/multiple matches or an
      unmapped team name, each with a reason.
    - ``unmatched_games``: games excluded for missing odds or an invalid model
      probability, each with a reason.
    """

    aligned: pd.DataFrame
    unmatched_odds: pd.DataFrame
    unmatched_games: pd.DataFrame


# Columns of the aligned game-odds frame consumed by the backtest.
ALIGNED_COLUMNS = [
    "Date", "HomeTeam", "AwayTeam", "GAME_ID",
    "ModelProbHome", "HomePrice", "AwayPrice", "ActualWinner",
]


def _game_key(date: object, home: object, away: object) -> tuple:
    """The Game_Key tuple used for Date + mapped-team alignment. (Req 1.3)"""
    return (date, home, away)


def align_odds_to_games(
    predictions: pd.DataFrame,
    odds: pd.DataFrame,
    config: BettingConfig,
    carried_unmatched_games: pd.DataFrame | None = None,
) -> AlignmentResult:
    """Align each odds record to exactly one game.

    Uses GAME_ID when present on both sides, otherwise the Game_Key (Date +
    mapped home/away). Odds records that match zero or multiple games are routed
    to the unmatched-odds report with reason ``no_match`` / ``multiple_matches``;
    an odds record whose team name has no mapping entry is routed with reason
    ``unmapped_team`` (Req 1.5, 1.7). Games with no aligned odds are routed to
    the unmatched-games report with reason ``no_odds`` (Req 1.6); games with an
    invalid model probability are routed with reason ``invalid_model_prob``
    (Req 9.4). (Req 1.3, 1.4, 1.5, 1.6, 1.7)

    ``carried_unmatched_games`` lets an upstream adapter (e.g. the
    OddsHarvester ``primary_book_missing`` exclusions) fold its own exclusions
    into the final report.
    """
    mapping = config.team_name_map
    use_game_id = (
        "GAME_ID" in predictions.columns
        and "GAME_ID" in odds.columns
    )

    # Index games by their alignment key. Separate out games with an invalid
    # model probability so they are reported rather than silently matched.
    games_by_key: dict[tuple, list[int]] = {}
    invalid_prob_rows: list[dict] = []
    valid_game_rows: dict[int, dict] = {}

    for idx, g in predictions.iterrows():
        if g["ModelProbHome"] is None or (isinstance(g["ModelProbHome"], float) and g["ModelProbHome"] != g["ModelProbHome"]):
            invalid_prob_rows.append({
                "Date": g["Date"],
                "HomeTeam": g["HomeTeam"],
                "AwayTeam": g["AwayTeam"],
                "reason": "invalid_model_prob",
            })
            continue
        if use_game_id and pd.notna(g.get("GAME_ID")):
            key = ("GAME_ID", g["GAME_ID"])
        else:
            key = _game_key(g["Date"], g["HomeTeam"], g["AwayTeam"])
        games_by_key.setdefault(key, []).append(idx)
        valid_game_rows[idx] = {
            "Date": g["Date"],
            "HomeTeam": g["HomeTeam"],
            "AwayTeam": g["AwayTeam"],
            "GAME_ID": g.get("GAME_ID") if use_game_id else None,
            "ModelProbHome": float(g["ModelProbHome"]),
            "ActualWinner": g.get("ActualWinner"),
        }

    unmatched_odds_records: list[dict] = []
    aligned_rows: list[dict] = []
    matched_game_idx: set[int] = set()

    for _, o in odds.iterrows():
        home_abbr = normalize_team(o["HomeTeam"], mapping)
        away_abbr = normalize_team(o["AwayTeam"], mapping)
        if home_abbr is None or away_abbr is None:
            unmatched_odds_records.append({
                "Date": o["Date"],
                "HomeTeam": o["HomeTeam"],
                "AwayTeam": o["AwayTeam"],
                "reason": "unmapped_team",
            })
            continue

        if use_game_id and "GAME_ID" in odds.columns and pd.notna(o.get("GAME_ID")):
            key = ("GAME_ID", o["GAME_ID"])
        else:
            key = _game_key(o["Date"], home_abbr, away_abbr)

        matches = games_by_key.get(key, [])
        if len(matches) == 0:
            unmatched_odds_records.append({
                "Date": o["Date"],
                "HomeTeam": o["HomeTeam"],
                "AwayTeam": o["AwayTeam"],
                "reason": "no_match",
            })
            continue
        if len(matches) > 1:
            unmatched_odds_records.append({
                "Date": o["Date"],
                "HomeTeam": o["HomeTeam"],
                "AwayTeam": o["AwayTeam"],
                "reason": "multiple_matches",
            })
            continue

        game_idx = matches[0]
        if game_idx in matched_game_idx:
            # A game already has an aligned odds record; a second odds record
            # for the same game is an ambiguous (multiple) match on the odds
            # side, so exclude it rather than overwrite.
            unmatched_odds_records.append({
                "Date": o["Date"],
                "HomeTeam": o["HomeTeam"],
                "AwayTeam": o["AwayTeam"],
                "reason": "multiple_matches",
            })
            continue

        game = valid_game_rows[game_idx]
        aligned_rows.append({
            **game,
            "HomePrice": o["HomePrice"],
            "AwayPrice": o["AwayPrice"],
        })
        matched_game_idx.add(game_idx)

    # Games with a valid probability but no aligned odds -> unmatched_games.
    no_odds_records: list[dict] = []
    for idx, game in valid_game_rows.items():
        if idx not in matched_game_idx:
            no_odds_records.append({
                "Date": game["Date"],
                "HomeTeam": game["HomeTeam"],
                "AwayTeam": game["AwayTeam"],
                "reason": "no_odds",
            })

    aligned = pd.DataFrame(aligned_rows, columns=ALIGNED_COLUMNS)
    unmatched_odds = reports.unmatched_odds_report(unmatched_odds_records)
    unmatched_games = reports.concat_games_reports(
        reports.unmatched_games_report(invalid_prob_rows),
        reports.unmatched_games_report(no_odds_records),
        carried_unmatched_games,
    )
    return AlignmentResult(
        aligned=aligned,
        unmatched_odds=unmatched_odds,
        unmatched_games=unmatched_games,
    )
