"""
Data ingestion pipeline for CourtVision.
Fetches NBA stats and odds data with caching.
"""

from nba_api.stats.endpoints import leaguegamelog, playergamelogs
from nba_api.stats.library.parameters import SeasonType
import pandas as pd
import requests
import json
import os
from datetime import datetime, timedelta
from dotenv import load_dotenv
import time
from sqlalchemy.orm import Session
from setup import init_database, GamesLog, OddsLog

load_dotenv()

# Constants
ODDS_API_KEY = os.getenv('ODDS_API_KEY')
ODDS_API_BASE = 'https://api.the-odds-api.com/v4'
CACHE_DIR = 'data/cache'


def fetch_nba_game_logs(season='2023-24', season_type=SeasonType.regular, cache=True):
    """
    Fetch NBA game logs from nba_api with caching.
    
    Args:
        season: NBA season (e.g., '2023-24')
        season_type: Regular season or playoffs
        cache: Whether to use/create cache files
        
    Returns:
        pd.DataFrame: Game logs with synthetic DNP rows
    """
    cache_file = f"{CACHE_DIR}/{season}_{season_type}_gamelog.json"
    
    # Check cache
    if cache and os.path.exists(cache_file):
        print(f"Loading cached game logs from {cache_file}")
        df = pd.read_json(cache_file)
        return df
    
    print(f"Fetching game logs for {season} {season_type}...")
    
    try:
        # Fetch player game logs
        gamelog = playergamelogs.PlayerGameLogs(
            season_nullable=season,
            season_type_nullable=season_type
        )
        
        df = gamelog.get_data_frames()[0]
        print(f"✓ Fetched {len(df)} game log entries")
        
        # Add derived features
        df['GameDate'] = pd.to_datetime(df['GAME_DATE'])
        df = df.sort_values(['PLAYER_ID', 'GameDate'])
        
        # Calculate Rest_Days
        df['Rest_Days'] = df.groupby('PLAYER_ID')['GameDate'].diff().dt.days.fillna(7).astype(int) - 1
        df['Rest_Days'] = df['Rest_Days'].clip(lower=0)
        
        # Determine Is_Home
        df['Is_Home'] = df['MATCHUP'].str.contains('vs.').astype(int)
        
        # Extract opponent
        df['Opponent'] = df['MATCHUP'].str.split(' ').str[-1]
        
        # Rename columns to match schema
        df = df.rename(columns={
            'PLAYER_ID': 'PlayerID',
            'GAME_ID': 'GameID',
            'PLAYER_NAME': 'PlayerName',
            'TEAM_ABBREVIATION': 'Team',
            'MIN': 'Minutes',
            'PTS': 'PTS',
            'REB': 'REB',
            'AST': 'AST',
            'FGA': 'FGA',
            'FTA': 'FTA'
        })
        
        # Convert minutes to float
        df['Minutes'] = df['Minutes'].fillna(0).astype(float)
        
        # Mark status
        df['Status'] = df['Minutes'].apply(lambda x: 'INACTIVE' if x == 0 else 'ACTIVE')
        
        # Cache the results
        if cache:
            os.makedirs(CACHE_DIR, exist_ok=True)
            df.to_json(cache_file, orient='records', date_format='iso')
            print(f"✓ Cached to {cache_file}")
        
        return df
        
    except Exception as e:
        print(f"Error fetching game logs: {e}")
        return pd.DataFrame()


def fetch_odds_data(sport='basketball_nba', market='player_points', date=None):
    """
    Fetch historical odds data from The Odds API.
    
    Args:
        sport: Sport key (default: basketball_nba)
        market: Market type (player_points, player_rebounds, player_assists)
        date: ISO8601 timestamp for historical data
        
    Returns:
        list: Odds data for the specified market
    """
    if not ODDS_API_KEY:
        print("Warning: ODDS_API_KEY not found in .env")
        return []
    
    # Use historical endpoint if date provided
    if date:
        url = f"{ODDS_API_BASE}/historical/sports/{sport}/odds"
        params = {
            'apiKey': ODDS_API_KEY,
            'regions': 'us',
            'markets': market,
            'oddsFormat': 'american',
            'date': date
        }
    else:
        url = f"{ODDS_API_BASE}/sports/{sport}/odds"
        params = {
            'apiKey': ODDS_API_KEY,
            'regions': 'us',
            'markets': market,
            'oddsFormat': 'american'
        }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        
        data = response.json()
        print(f"✓ Fetched odds for {market} ({len(data)} events)")
        
        return data
        
    except requests.exceptions.RequestException as e:
        print(f"Error fetching odds: {e}")
        return []


def parse_odds_to_dataframe(odds_data):
    """
    Parse odds API response into DataFrame.
    
    Args:
        odds_data: Raw odds data from API
        
    Returns:
        pd.DataFrame: Parsed odds with player props
    """
    records = []
    
    for event in odds_data:
        game_id = event.get('id')
        commence_time = event.get('commence_time')
        
        for bookmaker in event.get('bookmakers', []):
            bookmaker_name = bookmaker.get('title')
            
            for market in bookmaker.get('markets', []):
                market_key = market.get('key')
                
                for outcome in market.get('outcomes', []):
                    # Player props have 'description' field for player name
                    player_name = outcome.get('description', '')
                    point = outcome.get('point')  # The line
                    price = outcome.get('price')  # American odds
                    name = outcome.get('name')  # OVER or UNDER
                    
                    if player_name:  # Only include player props
                        records.append({
                            'GameID': game_id,
                            'PlayerName': player_name,
                            'Market': market_key,
                            'Line': point,
                            'Odds': price,
                            'Bookmaker': bookmaker_name,
                            'Timestamp': commence_time
                        })
    
    df = pd.DataFrame(records)
    if len(df) > 0:
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    
    return df


def ingest_to_database(game_logs_df, odds_df=None, db_path='data/courtvision.db'):
    """
    Ingest data into SQLite database.
    
    Args:
        game_logs_df: Game logs DataFrame
        odds_df: Odds DataFrame (optional)
        db_path: Path to database
        
    Returns:
        tuple: (games_inserted, odds_inserted)
    """
    engine, SessionMaker = init_database(db_path)
    session = SessionMaker()
    
    games_inserted = 0
    odds_inserted = 0
    
    try:
        # Insert game logs
        for _, row in game_logs_df.iterrows():
            game_log = GamesLog(
                PlayerID=int(row['PlayerID']),
                GameID=str(row['GameID']),
                PlayerName=row['PlayerName'],
                Team=row['Team'],
                Opponent=row['Opponent'],
                GameDate=row['GameDate'],
                Minutes=float(row['Minutes']),
                PTS=int(row.get('PTS', 0)),
                REB=int(row.get('REB', 0)),
                AST=int(row.get('AST', 0)),
                FGA=int(row.get('FGA', 0)),
                FTA=int(row.get('FTA', 0)),
                Status=row['Status'],
                Is_Home=bool(row['Is_Home']),
                Rest_Days=int(row['Rest_Days'])
            )
            
            # Check if already exists
            existing = session.query(GamesLog).filter_by(
                PlayerID=game_log.PlayerID,
                GameID=game_log.GameID
            ).first()
            
            if not existing:
                session.add(game_log)
                games_inserted += 1
        
        # Insert odds data
        if odds_df is not None and len(odds_df) > 0:
            for _, row in odds_df.iterrows():
                # Note: We need PlayerID, but odds_df only has PlayerName
                # We'll need to match names to IDs from game_logs
                player_id = game_logs_df[
                    game_logs_df['PlayerName'] == row['PlayerName']
                ]['PlayerID'].iloc[0] if row['PlayerName'] in game_logs_df['PlayerName'].values else 0
                
                odds_log = OddsLog(
                    GameID=str(row['GameID']),
                    PlayerID=int(player_id),
                    PlayerName=row['PlayerName'],
                    Market=row['Market'],
                    Line=float(row['Line']),
                    Odds=int(row['Odds']),
                    Bookmaker=row['Bookmaker'],
                    Timestamp=row['Timestamp']
                )
                
                session.add(odds_log)
                odds_inserted += 1
        
        session.commit()
        print(f"✓ Inserted {games_inserted} game logs and {odds_inserted} odds entries")
        
    except Exception as e:
        session.rollback()
        print(f"Error inserting data: {e}")
    finally:
        session.close()
    
    return games_inserted, odds_inserted


if __name__ == '__main__':
    # Example usage: Fetch 2023-24 season data
    print("=== NBA Data Ingestion ===\n")
    
    # Fetch game logs
    game_logs = fetch_nba_game_logs(season='2024-25', cache=False)
    
    if len(game_logs) > 0:
        print(f"\nGame logs shape: {game_logs.shape}")
        # Safe print for Windows consoles
        try:
            print(f"Sample:\n{game_logs[['PlayerName', 'Team', 'GameDate', 'Minutes', 'PTS', 'Status']].head()}")
        except UnicodeEncodeError:
            print("Sample (names hidden due to encoding):")
            print(game_logs[['Team', 'GameDate', 'Minutes', 'PTS', 'Status']].head())
        
        # Ingest to database
        games_count, odds_count = ingest_to_database(game_logs)
        print(f"\n✓ Data ingestion complete!")
    else:
        print("No game logs fetched. Check your NBA API connection.")
