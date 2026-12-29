"""
Generate synthetic DNP (Did Not Play) records for the database.
For each game, identifies players on the team's roster who did not play
and inserts a 0-minute record for them.
"""

import pandas as pd
from sqlalchemy import create_engine, text
try:
    from src.setup import GamesLog, init_database
    from src.security_utils import sanitize_error
except ImportError:
    from setup import GamesLog, init_database
    from security_utils import sanitize_error
from datetime import datetime

def generate_dnps(db_path='data/courtvision.db'):
    print("=== Generating Synthetic DNP Records ===")
    
    engine, Session = init_database(db_path)
    session = Session()
    
    try:
        # Clear existing synthetic records to avoid duplicates
        print("Clearing existing synthetic DNP records...")
        session.execute(text("DELETE FROM games_log WHERE Status = 'INACTIVE'"))
        session.commit()
        
        # Load all game logs
        print("Loading game logs...")
        df = pd.read_sql("SELECT * FROM games_log", engine, parse_dates=['GameDate'])
        
        if len(df) == 0:
            print("No data found.")
            return 0

        # 1. Build Roster Map: Team -> list of core players
        print("Building team rosters...")
        roster_df = df.groupby(['Team', 'PlayerID', 'PlayerName']).agg({
            'GameID': 'count',
            'Minutes': 'mean'
        }).reset_index()
        
        # Only consider players who played at least 5 games for the team
        core_roster = roster_df[roster_df['GameID'] >= 5]
        
        team_rosters = {}
        for row in core_roster.itertuples(index=False):
            team_rosters.setdefault(row.Team, []).append({
                'PlayerID': row.PlayerID,
                'PlayerName': row.PlayerName
            })
                
        print(f"Identified core rosters for {len(team_rosters)} teams")
        
        # Precompute O(1) lookup of players who played per GameID (avoids O(G*N) scan)
        played_by_game = df.groupby('GameID')['PlayerID'].apply(set).to_dict()
        
        # 2. Iterate through all unique team-games
        games = df[['GameID', 'Team', 'GameDate', 'Opponent', 'Is_Home']].drop_duplicates()
        
        new_records = []
        seen_keys = set()
        print(f"Processing {len(games)} team-games...")
        
        for game in games.itertuples(index=False):
            game_id = game.GameID
            team_name = game.Team
            
            played_in_game = played_by_game.get(game_id, set())
            roster = team_rosters.get(team_name, [])
            
            for player in roster:
                player_id = player['PlayerID']
                
                if player_id not in played_in_game and (player_id, game_id) not in seen_keys:
                    seen_keys.add((player_id, game_id))
                    new_records.append({
                        'GameID': game_id,
                        'PlayerID': player_id,
                        'PlayerName': player['PlayerName'],
                        'Team': team_name,
                        'Opponent': game.Opponent,
                        'GameDate': game.GameDate,
                        'Minutes': 0.0,
                        'PTS': 0,
                        'REB': 0,
                        'AST': 0,
                        'FGA': 0,
                        'FTA': 0,
                        'Status': 'INACTIVE',
                        'Is_Home': game.Is_Home,
                        'Rest_Days': 0
                    })
                    
        print(f"Generated {len(new_records)} DNP records")
        
        # 3. Insert into database in chunks
        if new_records:
            print("Inserting records...")
            chunk_size = 1000
            for i in range(0, len(new_records), chunk_size):
                chunk = new_records[i:i+chunk_size]
                session.bulk_insert_mappings(GamesLog, chunk)
                session.commit()
                print(f"  Inserted {min(i+chunk_size, len(new_records))}/{len(new_records)}")
                
        print("✓ DNP generation complete")
        return len(new_records)
    except Exception as e:
        session.rollback()
        print(f"✗ DNP generation failed: {sanitize_error(e)}")
        raise
    finally:
        session.close()
        engine.dispose()

if __name__ == "__main__":
    generate_dnps()
