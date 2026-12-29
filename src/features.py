"""
Feature engineering module for CourtVision.
Implements leakage-proof feature calculations for model training.
"""

import pandas as pd
import numpy as np
import json
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from src.setup import GamesLog


def load_player_positions(config_path='config/player_positions.json'):
    """Load player positions from JSON config."""
    if not os.path.exists(config_path):
        return {}
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def calculate_rolling_stats_no_leakage(df, player_col='PlayerID', date_col='GameDate', 
                                       value_cols=['PTS', 'REB', 'AST'], window=None):
    """
    Calculate rolling statistics with shift(1) to prevent lookahead bias.
    
    Args:
        df: DataFrame with game logs
        player_col: Column name for player identifier
        date_col: Column name for game date
        value_cols: Columns to calculate rolling averages for
        window: Rolling window size (None = expanding)
        
    Returns:
        pd.DataFrame: DataFrame with rolling stats columns
    """
    df = df.sort_values([player_col, date_col]).copy()
    
    for col in value_cols:
        if window:
            # Rolling window with per-player shift (prevents cross-player leakage)
            rolled = (df.groupby(player_col)[col]
                      .rolling(window=window, min_periods=1)
                      .mean()
                      .reset_index(level=0, drop=True))
            df[f'{col}_Avg'] = rolled.groupby(df[player_col]).shift(1)
        else:
            # Expanding window with per-player shift (lifetime average before this game)
            expanded = (df.groupby(player_col)[col]
                        .expanding()
                        .mean()
                        .reset_index(level=0, drop=True))
            df[f'{col}_Avg'] = expanded.groupby(df[player_col]).shift(1)
    
    return df


def calculate_usage_rate(df, player_col='PlayerID'):
    """
    Calculate usage rate (approximation based on FGA + FTA).
    Usage% ≈ (FGA + 0.44 * FTA) / Team possessions
    Simplified: (FGA + 0.44 * FTA) / Minutes * 48
    
    Args:
        df: DataFrame with game logs
        player_col: Column identifying each player (falls back to 'PlayerName' if missing)
        
    Returns:
        pd.DataFrame: DataFrame with USG and USG_Avg columns
    """
    df = df.copy()
    if player_col not in df.columns:
        if 'PlayerName' in df.columns:
            player_col = 'PlayerName'
        else:
            raise KeyError(f"Neither '{player_col}' nor 'PlayerName' found in DataFrame")

    df['USG'] = ((df['FGA'] + 0.44 * df['FTA']) / df['Minutes'].replace(0, np.nan)) * 48
    df['USG'] = df['USG'].fillna(0).clip(upper=50)  # Cap at 50% usage
    
    # Calculate rolling usage with no cross-player leakage
    df = df.sort_values([player_col, 'GameDate'])
    expanded_usg = (df.groupby(player_col)['USG']
                    .expanding()
                    .mean()
                    .reset_index(level=0, drop=True))
    df['USG_Avg'] = expanded_usg.groupby(df[player_col]).shift(1)
    
    return df


def calculate_missing_usage(df, positions_map, date, team, inactive_players):
    """
    Calculate Missing Usage buckets for a specific game.
    
    Args:
        df: Full game logs DataFrame
        positions_map: Dict of player_name -> position
        date: Game date
        team: Team abbreviation
        inactive_players: List of inactive player names for this game
        
    Returns:
        dict: {Missing_Usage_Guards, Missing_Usage_Wings, Missing_Usage_Bigs}
    """
    # Get team's core players (>15 MPG season average) before this date
    team_df = df[(df['Team'] == team) & (df['GameDate'] < date)].copy()
    
    # Calculate average minutes per player
    avg_minutes = team_df.groupby('PlayerName')['Minutes'].mean()
    core_players = avg_minutes[avg_minutes > 15].index.tolist()
    
    # Calculate average usage for core players
    core_usage = team_df[team_df['PlayerName'].isin(core_players)].copy()
    core_usage = calculate_usage_rate(core_usage)
    avg_usage = core_usage.groupby('PlayerName')['USG_Avg'].last()
    
    # Calculate missing usage by position (map singular position labels to plural buckets)
    position_buckets = {'Guard': 'Guards', 'Wing': 'Wings', 'Big': 'Bigs'}
    missing_usage = {'Guards': 0.0, 'Wings': 0.0, 'Bigs': 0.0}
    
    for player_name in inactive_players:
        if player_name in core_players and player_name in avg_usage.index:
            position = positions_map.get(player_name, 'Wing')  # Default to Wing
            bucket = position_buckets.get(position, 'Wings')
            usage = avg_usage[player_name]
            
            if not np.isnan(usage):
                missing_usage[bucket] += usage / 100  # Convert from % to decimal
    
    return {
        'Missing_Usage_Guards': missing_usage['Guards'],
        'Missing_Usage_Wings': missing_usage['Wings'],
        'Missing_Usage_Bigs': missing_usage['Bigs']
    }


def assign_player_role(avg_minutes):
    """
    Assign player role based on average minutes.
    
    Args:
        avg_minutes: Average minutes per game
        
    Returns:
        str: Star, Starter, Rotation, or Bench
    """
    if avg_minutes >= 32:
        return 'Star'
    elif avg_minutes >= 24:
        return 'Starter'
    elif avg_minutes >= 15:
        return 'Rotation'
    else:
        return 'Bench'


def build_training_features(db_path='data/courtvision.db', positions_config='config/player_positions.json'):
    """
    Build complete feature set for model training.
    
    Args:
        db_path: Path to SQLite database
        positions_config: Path to player positions JSON
        
    Returns:
        pd.DataFrame: Feature matrix for training
    """
    # Load data with clean engine disposal
    engine = create_engine(f'sqlite:///{db_path}', connect_args={'timeout': 30})
    try:
        df = pd.read_sql_table('games_log', engine)
    finally:
        engine.dispose()
    positions_map = load_player_positions(positions_config)
    
    print(f"Loaded {len(df)} game logs from database")
    
    # Sort by player and date
    df = df.sort_values(['PlayerID', 'GameDate'])
    df['GameDate'] = pd.to_datetime(df['GameDate'])
    
    # Calculate rolling stats (no leakage)
    print("Calculating rolling statistics...")
    df = calculate_rolling_stats_no_leakage(
        df, 
        value_cols=['PTS', 'REB', 'AST', 'Minutes']
    )
    
    # Calculate usage rate
    print("Calculating usage rates...")
    df = calculate_usage_rate(df)
    
    # Calculate games played
    df['Games_Played'] = df.groupby('PlayerID').cumcount()
    
    # Assign roles based on average minutes
    df['Role'] = df['Minutes_Avg'].apply(assign_player_role)
    
    # Add position from config
    df['Position'] = df['PlayerName'].map(positions_map).fillna('Wing')
    
    # Sample size indicator
    df['Sample_Size'] = df['Games_Played'].apply(
        lambda x: 'High_Variance' if x < 10 else 'Stable'
    )
    
    # TODO: Add opponent pace (requires team stats)
    # df['Opponent_Pace'] = ...
    
    # For now, use a placeholder
    df['Opponent_Pace'] = 100.0
    
    # Fill missing values for rolling stats
    for col in ['PTS_Avg', 'REB_Avg', 'AST_Avg', 'Minutes_Avg', 'USG_Avg']:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    print(f"✓ Built features for {len(df)} games")
    print(f"Feature columns: {[c for c in df.columns if '_Avg' in c or c in ['Role', 'Position', 'Rest_Days', 'Is_Home']]}")
    
    return df


def validate_no_leakage(df, test_player_id=None, test_game_idx=5):
    """
    Validate that rolling stats don't use future data.
    
    Args:
        df: DataFrame with features
        test_player_id: PlayerID to test (uses first player if None)
        test_game_idx: Game index to check (0-indexed)
        
    Returns:
        bool: True if no leakage detected
    """
    if test_player_id is None:
        test_player_id = df['PlayerID'].iloc[0]
    
    player_df = df[df['PlayerID'] == test_player_id].sort_values('GameDate')
    
    if len(player_df) <= test_game_idx:
        print(f"Not enough games for player {test_player_id}")
        return True
    
    # Get the test game
    test_game = player_df.iloc[test_game_idx]
    
    # Calculate expected average manually (games 0 to test_game_idx-1)
    past_games = player_df.iloc[:test_game_idx]
    
    if len(past_games) == 0:
        return True
    
    expected_avg = past_games['PTS'].mean()
    actual_avg = test_game['PTS_Avg']
    
    print(f"\n=== Leakage Validation for Game {test_game_idx} ===")
    print(f"Player: {test_game['PlayerName']}")
    print(f"Test game PTS: {test_game['PTS']}")
    print(f"Expected PTS_Avg (from games 0-{test_game_idx-1}): {expected_avg:.2f}")
    print(f"Actual PTS_Avg in feature: {actual_avg:.2f}")
    
    if abs(expected_avg - actual_avg) < 0.01:
        print("✓ No leakage detected!")
        return True
    else:
        print("✗ WARNING: Possible leakage detected!")
        return False


if __name__ == '__main__':
    # Build features
    features_df = build_training_features()
    
    # Show sample
    print("\nSample features:")
    cols_to_show = ['PlayerName', 'GameDate', 'Minutes', 'PTS', 'PTS_Avg', 
                    'Role', 'Position', 'Rest_Days', 'Is_Home', 'USG_Avg']
    print(features_df[cols_to_show].head(20))
    
    # Validate no leakage
    validate_no_leakage(features_df)
