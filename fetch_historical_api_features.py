import pandas as pd
import time
import os
import sys

from tqdm.auto import tqdm
from nba_api.stats.endpoints import boxscoretraditionalv3, boxscoreadvancedv3, boxscorefourfactorsv3
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# CONFIGURATION
# ==============================================================================
CHECKPOINT_GAMES   = 'checkpoint_games.csv'    # Team-level stats per game
CHECKPOINT_PLAYERS = 'checkpoint_players.csv'  # Player-level PIE per game (for rolling)
OUTPUT_CSV         = 'advanced_stats_merged.csv'
API_DELAY          = 0.65   # seconds between calls
ROLL_WINDOW        = 10     # games to roll all advanced stats and player PIE over
PIE_ROLL_WINDOW    = ROLL_WINDOW  # kept for backward compatibility

# ELO configuration
ELO_START    = 1500   # Starting rating for every team at the beginning of each season
ELO_K        = 20     # K-factor: how much a single game shifts ratings
ELO_HOME_ADV = 100    # Equivalent rating points added to the home team's expected score


def expected_win_prob(rating_a, rating_b, home_adv=ELO_HOME_ADV):
    """Expected win probability for the home team."""
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a - home_adv) / 400))


def pie_numerator(s):
    """Official NBA PIE formula numerator for one player.
    PTS + FGM + FTM - FGA - FTA + DREB + 0.5*OREB + AST + STL + 0.5*BLK - PF - TO
    """
    return (
        (s.get('points',              0) or 0)
      + (s.get('fieldGoalsMade',      0) or 0)
      + (s.get('freeThrowsMade',      0) or 0)
      - (s.get('fieldGoalsAttempted', 0) or 0)
      - (s.get('freeThrowsAttempted', 0) or 0)
      + (s.get('reboundsDefensive',   0) or 0)
      + (s.get('reboundsOffensive',   0) or 0) * 0.5
      + (s.get('assists',             0) or 0)
      + (s.get('steals',              0) or 0)
      + (s.get('blocks',              0) or 0) * 0.5
      - (s.get('foulsPersonal',       0) or 0)
      - (s.get('turnovers',           0) or 0)
    )


def compute_rolling_lineup_pie(
    player_df: pd.DataFrame,
    game_dates: pd.DataFrame,
    season_map: pd.DataFrame,
    roll_window: int = PIE_ROLL_WINDOW,
) -> pd.DataFrame:
    """Compute leakage-free rolling starter lineup PIE per game.

    Uses strictly-prior in-season player PIE, falling back first to strictly-prior
    cross-season player PIE, then to strictly-prior league-average starter PIE
    by date. Never falls back to same-game or same-date PIE.
    """
    player_df = player_df.copy()
    game_dates = game_dates.copy()
    season_map = season_map.copy()

    player_df['GAME_ID'] = player_df['GAME_ID'].astype(str).str.zfill(10)
    game_dates['GAME_ID'] = game_dates['GAME_ID'].astype(str).str.zfill(10)
    season_map['GAME_ID'] = season_map['GAME_ID'].astype(str).str.zfill(10)

    if 'Date' not in player_df.columns:
        player_df = player_df.merge(game_dates[['GAME_ID', 'Date']], on='GAME_ID', how='left')
    if 'SEASON' not in player_df.columns:
        player_df = player_df.merge(season_map[['GAME_ID', 'SEASON']], on='GAME_ID', how='left')

    player_df['Date'] = pd.to_datetime(player_df['Date'])
    player_df = player_df.sort_values(['PLAYER_ID', 'Date', 'GAME_ID']).reset_index(drop=True)

    # Strictly-past rolling mean within the current season
    in_season_roll = (
        player_df.groupby(['PLAYER_ID', 'SEASON'])['PIE']
        .transform(lambda x: x.rolling(roll_window, min_periods=1).mean().shift(1))
    )
    # Fallback 1: returning players on game 1 of a new season use strictly-prior career rolling PIE
    career_roll = (
        player_df.groupby('PLAYER_ID')['PIE']
        .transform(lambda x: x.rolling(roll_window, min_periods=1).mean().shift(1))
    )
    player_df['ROLLING_PIE'] = in_season_roll.fillna(career_roll)

    starters_df = player_df[player_df['IS_STARTER'].astype(bool)].copy()

    # Fallback 2: rookies / unseen players use strictly-prior league starter mean (Date < game_date)
    daily_starter = (
        starters_df.groupby('Date')['PIE']
        .agg(['sum', 'count'])
        .sort_index()
    )
    prior_sum = daily_starter['sum'].cumsum().shift(1)
    prior_cnt = daily_starter['count'].cumsum().shift(1)
    prior_league_pie = prior_sum / prior_cnt  # NaN on very first date (no prior history)
    starters_df['ROLLING_PIE'] = starters_df['ROLLING_PIE'].fillna(
        starters_df['Date'].map(prior_league_pie)
    )

    lineup_pie = (
        starters_df.groupby(['GAME_ID', 'SIDE'])['ROLLING_PIE']
        .agg(lambda s: s.sum(skipna=False))
        .unstack()
        .rename(columns={'HOME': 'HOME_LINEUP_PIE', 'AWAY': 'AWAY_LINEUP_PIE'})
        .reset_index()
    )
    lineup_pie.columns.name = None
    for col in ('HOME_LINEUP_PIE', 'AWAY_LINEUP_PIE'):
        if col not in lineup_pie.columns:
            lineup_pie[col] = float('nan')

    return lineup_pie[['GAME_ID', 'HOME_LINEUP_PIE', 'AWAY_LINEUP_PIE']]


def main() -> None:
    # ==============================================================================
    # STEP 1: LOAD GAME IDs (sorted chronologically)
    # ==============================================================================
    print("Loading rolling stats.csv to get GAME_IDs...")
    try:
        df = pd.read_csv('rolling stats.csv')
    except FileNotFoundError:
        print("Error: rolling stats.csv not found. Run 'Data Collection.ipynb' first.")
        sys.exit(1)

    if 'GAME_ID' not in df.columns:
        print("Error: GAME_ID column missing. Re-run 'Data Collection.ipynb'.")
        sys.exit(1)

    df['GAME_ID'] = df['GAME_ID'].astype(str).str.zfill(10)
    df['Date']    = pd.to_datetime(df['Date'])

    # One row per game (not per team) sorted chronologically
    game_dates = (
        df[['GAME_ID', 'Date']]
        .drop_duplicates('GAME_ID')
        .sort_values('Date')
        .reset_index(drop=True)
    )
    print(f"Found {len(game_dates)} unique games in dataset.")

    # ==============================================================================
    # STEP 1b: COMPUTE ELO RATINGS AND IS_ALTITUDE
    # ==============================================================================
    # ELO is calculated from rolling stats.csv (Team, Opp, Win, Date, SEASON).
    # Ratings reset to ELO_START at the start of each season.
    # Each row gets HOME_ELO_ENTERING / AWAY_ELO_ENTERING (ratings before the game).

    print("Computing ELO ratings from rolling stats.csv...")

    # Work on the full dataframe (one row per game, home-team perspective)
    # Sort chronologically so ELO updates propagate correctly across seasons
    df_elo = df.sort_values('Date').reset_index(drop=True)

    # Initialise ratings per season: carry over end-of-previous-season ratings
    team_elo = {}   # {team: current_elo}
    home_elo_entering = []
    away_elo_entering = []

    prev_season = None
    for _, row in df_elo.iterrows():
        season = row['SEASON']
        home   = row['Team']
        away   = row['Opp']
        win    = int(row['Win'])   # 1 = home win, 0 = away win

        # Reset ratings at the start of each new season with 75% carryover
        if season != prev_season:
            if not team_elo:  # Very first season in dataset
                team_elo = {t: ELO_START for t in df_elo['Team'].unique()}
            else:
                # 75% regression to the mean for subsequent seasons
                team_elo = {
                    t: 0.75 * team_elo.get(t, ELO_START) + 0.25 * ELO_START
                    for t in df_elo['Team'].unique()
                }
            prev_season = season

        h_elo = team_elo.get(home, ELO_START)
        a_elo = team_elo.get(away, ELO_START)

        home_elo_entering.append(h_elo)
        away_elo_entering.append(a_elo)

        # Update ratings after the game
        exp = expected_win_prob(h_elo, a_elo)
        team_elo[home] = h_elo + ELO_K * (win - exp)
        team_elo[away] = a_elo + ELO_K * ((1 - win) - (1 - exp))

    df_elo['HOME_ELO_ENTERING'] = home_elo_entering
    df_elo['AWAY_ELO_ENTERING'] = away_elo_entering
    df_elo['ELO_DIFF']          = df_elo['HOME_ELO_ENTERING'] - df_elo['AWAY_ELO_ENTERING']

    # IS_ALTITUDE: games played in Denver (Nuggets) — thin air is a real home advantage
    df_elo['IS_ALTITUDE'] = (df_elo['Team'] == 'DEN').astype(int)

    # Replace df with the ELO-enriched version for use in Step 6
    df = df_elo
    print(f"ELO computation complete. Sample ELO range: "
          f"{df['HOME_ELO_ENTERING'].min():.0f} – {df['HOME_ELO_ENTERING'].max():.0f}")

    # ==============================================================================
    # STEP 2: LOAD CHECKPOINTS
    # ==============================================================================
    game_results   = []   # team-level row per game
    player_results = []   # player-level row per game (for rolling PIE)
    processed_games = set()

    if os.path.exists(CHECKPOINT_GAMES):
        ckpt_g = pd.read_csv(CHECKPOINT_GAMES)
        ckpt_g['GAME_ID'] = ckpt_g['GAME_ID'].astype(str).str.zfill(10)
        processed_games   = set(ckpt_g['GAME_ID'])
        game_results      = ckpt_g.to_dict('records')
        print(f"Resuming game checkpoint  : {len(processed_games)} games downloaded.")

    if os.path.exists(CHECKPOINT_PLAYERS):
        ckpt_p = pd.read_csv(CHECKPOINT_PLAYERS)
        ckpt_p['GAME_ID'] = ckpt_p['GAME_ID'].astype(str).str.zfill(10)
        player_results    = ckpt_p.to_dict('records')
        print(f"Resuming player checkpoint: {len(player_results)} player rows loaded.")

    remaining = [g for g in game_dates['GAME_ID'] if g not in processed_games]
    print(f"Games remaining to fetch  : {len(remaining)}")

    # ==============================================================================
    # STEP 4: FETCH BOX SCORES
    # ==============================================================================
    if remaining:
        print(f"\nFetching box scores (~{len(remaining)*1.3/60:.0f} min)...\n")

        for game_id in tqdm(remaining):
            try:
                adv  = boxscoreadvancedv3.BoxScoreAdvancedV3(game_id=game_id).get_dict()['boxScoreAdvanced']
                time.sleep(API_DELAY)
                trad = boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=game_id).get_dict()['boxScoreTraditional']
                time.sleep(API_DELAY)
                ff = boxscorefourfactorsv3.BoxScoreFourFactorsV3(game_id=game_id).get_dict()['boxScoreFourFactors']
                time.sleep(API_DELAY)

                home_adv  = adv['homeTeam']
                away_adv  = adv['awayTeam']
                home_ff   = ff['homeTeam']
                away_ff   = ff['awayTeam']

                # Store team-level advanced stats (rolled later)
                game_results.append({
                    'GAME_ID':      game_id,
                    'HOME_TEAM_ID': home_adv['teamId'],
                    'AWAY_TEAM_ID': away_adv['teamId'],
                    'HOME_PACE':    home_adv['statistics']['pace'],
                    'AWAY_PACE':    away_adv['statistics']['pace'],
                    'HOME_OFF_RTG': home_adv['statistics']['offensiveRating'],
                    'AWAY_OFF_RTG': away_adv['statistics']['offensiveRating'],
                    'HOME_DEF_RTG': home_adv['statistics']['defensiveRating'],
                    'AWAY_DEF_RTG': away_adv['statistics']['defensiveRating'],
                    'HOME_TS_PCT':  home_adv['statistics']['trueShootingPercentage'],
                    'AWAY_TS_PCT':  away_adv['statistics']['trueShootingPercentage'],
                    'HOME_EFG_PCT': home_ff['statistics']['effectiveFieldGoalPercentage'],
                    'AWAY_EFG_PCT': away_ff['statistics']['effectiveFieldGoalPercentage'],
                    'HOME_FTA_RATE':home_ff['statistics']['freeThrowAttemptRate'],
                    'AWAY_FTA_RATE':away_ff['statistics']['freeThrowAttemptRate'],
                    'HOME_TOV_PCT': home_ff['statistics']['teamTurnoverPercentage'],
                    'AWAY_TOV_PCT': away_ff['statistics']['teamTurnoverPercentage'],
                    'HOME_OREB_PCT':home_ff['statistics']['offensiveReboundPercentage'],
                    'AWAY_OREB_PCT':away_ff['statistics']['offensiveReboundPercentage'],
                })

                # Store per-player PIE numerator for rolling calculation
                all_players = trad['homeTeam']['players'] + trad['awayTeam']['players']
                game_denom  = sum(pie_numerator(p['statistics']) for p in all_players)

                for side, players in [('HOME', trad['homeTeam']['players']),
                                       ('AWAY', trad['awayTeam']['players'])]:
                    for p in players:
                        is_starter = bool(p.get('position', ''))
                        pie_val = (pie_numerator(p['statistics']) / game_denom
                                   if game_denom != 0 else 0.0)
                        player_results.append({
                            'GAME_ID':    game_id,
                            'PLAYER_ID':  p['personId'],
                            'SIDE':       side,
                            'IS_STARTER': is_starter,
                            'PIE':        pie_val,
                        })

                # Checkpoint every 50 games
                if len(game_results) % 50 == 0:
                    pd.DataFrame(game_results).to_csv(CHECKPOINT_GAMES, index=False)
                    pd.DataFrame(player_results).to_csv(CHECKPOINT_PLAYERS, index=False)

            except Exception as e:
                tqdm.write(f"  Error on {game_id}: {e}")
                time.sleep(2)

        pd.DataFrame(game_results).to_csv(CHECKPOINT_GAMES, index=False)
        pd.DataFrame(player_results).to_csv(CHECKPOINT_PLAYERS, index=False)
        print(f"\nDownload complete.")

    # ==============================================================================
    # STEP 5: COMPUTE ROLLING PLAYER PIE
    # ==============================================================================
    print(f"\nComputing rolling player PIE ({ROLL_WINDOW}-game, shifted by 1, past-only)...")

    player_df = pd.DataFrame(player_results)
    season_map = df[['GAME_ID', 'SEASON']].drop_duplicates('GAME_ID').copy()
    lineup_pie = compute_rolling_lineup_pie(
        player_df,
        game_dates=game_dates,
        season_map=season_map,
        roll_window=PIE_ROLL_WINDOW,
    )

    # ==============================================================================
    # STEP 6: MERGE EVERYTHING INTO advanced_stats_merged.csv
    # ==============================================================================
    print(f"Merging into {OUTPUT_CSV}...")
    adv_df   = df.copy()   # rolling stats.csv already loaded, now with ELO + IS_ALTITUDE
    games_df = pd.DataFrame(game_results)

    adv_df['GAME_ID']   = adv_df['GAME_ID'].astype(str).str.zfill(10)
    games_df['GAME_ID'] = games_df['GAME_ID'].astype(str).str.zfill(10)
    lineup_pie['GAME_ID'] = lineup_pie['GAME_ID'].astype(str).str.zfill(10)

    # Merge team-level stats
    adv_df = adv_df.merge(games_df[['GAME_ID','HOME_PACE','AWAY_PACE',
                                      'HOME_OFF_RTG','AWAY_OFF_RTG',
                                      'HOME_DEF_RTG','AWAY_DEF_RTG',
                                      'HOME_TS_PCT','AWAY_TS_PCT',
                                      'HOME_EFG_PCT','AWAY_EFG_PCT',
                                      'HOME_FTA_RATE','AWAY_FTA_RATE',
                                      'HOME_TOV_PCT','AWAY_TOV_PCT',
                                      'HOME_OREB_PCT','AWAY_OREB_PCT']],
                           on='GAME_ID', how='left')

    # Merge rolling lineup PIE
    adv_df = adv_df.merge(lineup_pie, on='GAME_ID', how='left')

    # Roll team-level advanced stats (leakage-safe).
    # Grouped by Team+SEASON so end-of-season stats never bleed into the next season.
    adv_df['Date'] = pd.to_datetime(adv_df['Date'])
    adv_df = adv_df.sort_values(['Team', 'SEASON', 'Date']).reset_index(drop=True)

    for raw, rolled in [('HOME_PACE','ROLL_PACE'), ('HOME_OFF_RTG','ROLL_OFF_RTG'),
                        ('HOME_DEF_RTG','ROLL_DEF_RTG'), ('HOME_TS_PCT','ROLL_TS_PCT'),
                        ('HOME_EFG_PCT','ROLL_EFG_PCT'), ('HOME_FTA_RATE','ROLL_FTA_RATE'),
                        ('HOME_TOV_PCT','ROLL_TOV_PCT'), ('HOME_OREB_PCT','ROLL_OREB_PCT')]:
        adv_df[rolled] = (
            adv_df.groupby(['Team', 'SEASON'])[raw]
            .transform(lambda x: x.rolling(ROLL_WINDOW, min_periods=1).mean().shift(1))
        )

    adv_df = adv_df.sort_values(['Opp', 'SEASON', 'Date']).reset_index(drop=True)
    for raw, rolled in [('AWAY_PACE','OPP_ROLL_PACE'), ('AWAY_OFF_RTG','OPP_ROLL_OFF_RTG'),
                        ('AWAY_DEF_RTG','OPP_ROLL_DEF_RTG'), ('AWAY_TS_PCT','OPP_ROLL_TS_PCT'),
                        ('AWAY_EFG_PCT','OPP_ROLL_EFG_PCT'), ('AWAY_FTA_RATE','OPP_ROLL_FTA_RATE'),
                        ('AWAY_TOV_PCT','OPP_ROLL_TOV_PCT'), ('AWAY_OREB_PCT','OPP_ROLL_OREB_PCT')]:
        adv_df[rolled] = (
            adv_df.groupby(['Opp', 'SEASON'])[raw]
            .transform(lambda x: x.rolling(ROLL_WINDOW, min_periods=1).mean().shift(1))
        )

    # Drop the raw single-game columns (would cause target leakage)
    raw_cols = ['HOME_PACE','AWAY_PACE','HOME_OFF_RTG','AWAY_OFF_RTG',
                'HOME_DEF_RTG','AWAY_DEF_RTG','HOME_TS_PCT','AWAY_TS_PCT',
                'HOME_EFG_PCT','AWAY_EFG_PCT','HOME_FTA_RATE','AWAY_FTA_RATE',
                'HOME_TOV_PCT','AWAY_TOV_PCT','HOME_OREB_PCT','AWAY_OREB_PCT']
    adv_df = adv_df.drop(columns=[c for c in raw_cols if c in adv_df.columns])
    adv_df = adv_df.sort_values('Date').reset_index(drop=True)

    adv_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {OUTPUT_CSV}  ({len(adv_df)} rows, {len(adv_df.columns)} columns)")
    print(f"HOME_LINEUP_PIE sample: {adv_df['HOME_LINEUP_PIE'].dropna().head().values}")


if __name__ == "__main__":
    main()
