from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)

# SEASONS

CURRENT_SEASON = "2026-2027"
# Past seasons used as extra training data for the models.
# To add another season, add it to this list (e.g. "2024-2025").
PREVIOUS_SEASONS = ["2025-2026"]
SEASON_LENGTH = 38

# Finished seasons are cached here after the first download, since they never change
CACHE_DIR = Path(__file__).parent / "data"

# URLs

BASE_URL = "https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/refs/heads/main/data/{season}/"

def season_url(season, file):
    return BASE_URL.format(season=season) + file

def gw_url(season, gw, file):
    return season_url(season, f"By%20Tournament/Premier%20League/GW{gw}/{file}")

# get current gameweek
gw_df = pd.read_csv(season_url(CURRENT_SEASON, "gameweek_summaries.csv"))
current_gw = int(gw_df.loc[gw_df['is_current'] == True, 'id'].values[0])

#ATTRIBUTE MASKS

attributes = [
    'id',
    'season',
    'web_name',
    'event_points', 
    'target_next_points', 
    'bps_per_90', 
    'form',
    'now_cost',
    'points_per_game',
    'ict_index', 
    'gw',
    'minutes', 
    'rolling_minutes', 
    'rolling_total_points',
    'selected_by_percent'
]

attributes_outfield = attributes + [
    'goals_scored',
    'assists',
    'expected_goals',
    'expected_assists',
    'expected_goal_involvements',
    'defensive_contribution_per_90',
    'rolling_expected_goals',
    'rolling_expected_assists'
]

attributes_def_mid = attributes_outfield + [
    'clean_sheets_per_90',
    'goals_conceded_per_90',
    'expected_goals_conceded',
    'rolling_clean_sheets',
    'rolling_goals_conceded',
]

attributes_keepers = attributes + [
    'rolling_saves',
    'rolling_clean_sheets',
    'rolling_goals_conceded',
    'clean_sheets_per_90', 
    'goals_conceded_per_90', 
    'penalties_saved',
    'saves_per_90'
]

attributes_teams = [
    "home_team_name",
    "away_team_name",
    "home_team_elo",
    "away_team_elo",
    "finished",
    "home_expected_goals_xg",
    "away_expected_goals_xg",
    "gameweek"
]

# PLAYER DATA  

def get_player_dataset(season=CURRENT_SEASON):
    players_df = pd.read_csv(season_url(season, "players.csv"))
    player_stats_df = pd.read_csv(season_url(season, "playerstats.csv"))

    #add player position and team
    # player_code stays the same for a player across seasons, player_id (= id) does not
    merged_df = player_stats_df.merge(
        players_df[['player_id', 'player_code', 'position', 'team_code']],
        left_on='id',
        right_on='player_id',
        how='left'
    )

    merged_df['bps_per_90'] = np.where(
        merged_df['minutes'] > 0,
        round(merged_df['bps'] / (merged_df['minutes']/90), 2),
        0
    )

    return merged_df

def get_rolling_attributes(season=CURRENT_SEASON, last_gw=current_gw):
    if last_gw < 1 or last_gw > SEASON_LENGTH:
        raise ValueError(f'GW must be between 1 and {SEASON_LENGTH}')
    features = ['id', 'minutes', 'total_points', 'goals_conceded', 'clean_sheets', 'saves', 'expected_goals', 'expected_assists', ]
    rolling_features = []
    for i in range(1, last_gw + 1):
        stats_df = pd.read_csv(gw_url(season, i, "player_gameweek_stats.csv"))
        stats_df = stats_df[features].copy()
        stats_df['gw'] = i
        rolling_features.append(stats_df)

    gw_features = pd.concat(rolling_features, ignore_index=True)
    gw_features = gw_features.sort_values(['id', 'gw'])

    rolling_features = ['minutes', 'total_points', 'goals_conceded', 'clean_sheets', 'saves', 'expected_goals', 'expected_assists']

    for col in rolling_features:
        gw_features[f'rolling_{col}'] = (
            gw_features.groupby('id')[col]
            .shift(1)
            .rolling(window=5, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )

    rolling_feature_cols = [
        'id',
        'gw'
    ] + [f'rolling_{col}' for col in rolling_features]

    return gw_features[rolling_feature_cols]

def build_season(season, last_gw):
    # Build the full player dataset for one season. Everything that looks at a player's
    # previous/next gameweek is done here, per season, so values never leak across seasons.
    player_df = get_player_dataset(season)
    player_df = player_df[player_df['gw'] <= last_gw]

    # sort the dataset by id and gw
    player_df = player_df.sort_values(['id', 'gw'])
    # create target attribute for next gameweek points for each gw
    player_df['target_next_points'] = (
        player_df.groupby('id')['event_points'].shift(-1)
    )

    # Get rolling attributes for each player up to the last gameweek
    rolling_features = get_rolling_attributes(season, last_gw)
    player_df = player_df.merge(rolling_features, on=['id', 'gw'], how='left')

    # drop players with less than minutes played threshold (45 minutes per gameweek)
    # 'minutes' is cumulative over the season, so compare each player's season total
    season_minutes = player_df.groupby('id')['minutes'].transform('max')
    player_df = player_df[season_minutes >= (last_gw - 1) * 45]

    #fill na values for per 90 stats with 0 (older seasons may not have every column)
    null_columns = ['clean_sheets_per_90', 'goals_conceded_per_90', 'saves_per_90', 'defensive_contribution_per_90']
    null_columns = [col for col in null_columns if col in player_df.columns]
    player_df[null_columns] = player_df[null_columns].fillna(0)

    player_df['season'] = season
    return player_df

def get_season_dataset(season):
    # The current season is always downloaded fresh.
    if season == CURRENT_SEASON:
        return build_season(season, current_gw)

    # Finished seasons are downloaded once and then loaded from the local cache.
    cache_file = CACHE_DIR / f"{season}.pkl"
    if cache_file.exists():
        return pd.read_pickle(cache_file)

    print(f"Downloading {season} season data (only needed once)...")
    player_df = build_season(season, SEASON_LENGTH)
    CACHE_DIR.mkdir(exist_ok=True)
    player_df.to_pickle(cache_file)
    return player_df

def get_all_seasons():
    # Previous seasons + current season stacked into one dataset, with a 'season' column
    seasons = PREVIOUS_SEASONS + [CURRENT_SEASON]
    return pd.concat([get_season_dataset(season) for season in seasons], ignore_index=True)

# GET MATCH DATA

def get_match_dataset(season=CURRENT_SEASON, last_gw=current_gw):
    match_df = []

    for gw in range(1, last_gw + 1):
        gw_match_df = pd.read_csv(gw_url(season, gw, "matches.csv"))
        gw_team_df = pd.read_csv(gw_url(season, gw, "teams.csv"))[['code', 'name']]

        # add team names   
        gw_match_df['home_team_name'] = gw_match_df['home_team'].map(gw_team_df.set_index('code')['name'].copy())
        gw_match_df['away_team_name'] = gw_match_df['away_team'].map(gw_team_df.set_index('code')['name'].copy())
        match_df.append(gw_match_df)

    return pd.concat(match_df, ignore_index=True)

# TEAM DATA

def get_team_dataset(match_df: pd.DataFrame) -> pd.DataFrame:
    # create masks  
    home_team = ["home_team_name", "home_team_elo", "gameweek", "finished", "home_expected_goals_xg"]
    away_team = ["away_team_name", "away_team_elo", "gameweek", "finished", "away_expected_goals_xg"]

    #split the match dataset into home and away team dataframes, then rename columns to match
    # and concatenate them into a single team dataframe
    home_df = match_df[home_team].copy()
    home_df.rename(columns={
        "home_team_name": "team_name",
        "home_team_elo": "team_elo",
        "home_expected_goals_xg": "expected_goals"
    }, inplace=True)

    away_df = match_df[away_team].copy()
    away_df.rename(columns={
        "away_team_name": "team_name",
        "away_team_elo": "team_elo",
        "away_expected_goals_xg": "expected_goals"
    }, inplace=True)

    team_df = pd.concat([home_df, away_df], ignore_index=True)

    #fill in missing elo values  
    team_df['team_elo'] = team_df['team_elo'].fillna(
        team_df[team_df['team_elo'] > 0].groupby('team_name')['team_elo'].transform('mean') #fill na with mean elo for that team
    )
    team_df['team_elo'] = team_df['team_elo'].fillna(0) #fill any remaining na values with 0
    
    #Account for double gameweeks   
    team_df = team_df.groupby(['team_name', 'team_elo', 'gameweek'], as_index=False).mean()

    return team_df




