"""
Generate synthetic DNP (Did Not Play) records for the database.
For each game, identifies players on the team's roster who did not play
and inserts a 0-minute record for them.
"""

import pandas as pd
from sqlalchemy import create_engine
from setup import GamesLog, init_database
from datetime import datetime

def generate_dnps(db_path='data/courtvision.db'):
    print("=== Generating Synthetic DNP Records ===")
    
    engine, Session = init_database(db_path)
    session = Session()
    
    # Clear existing synthetic records to avoid duplicates
    print("Clearing existing synthetic DNP records...")
    from sqlalchemy import text
    session.execute(text("DELETE FROM games_log WHERE Status = 'INACTIVE'"))
    session.commit()
    
    # Load all game logs
    print("Loading game logs...")
    df = pd.read_sql("SELECT * FROM games_log", engine, parse_dates=['GameDate'])
    
    if len(df) == 0:
        print("No data found.")
        return

    # 1. Build Roster Map: Team -> Set of PlayerIDs
    # Filter for players with significant minutes to avoid 10-day contracts cluttering
    print("Building team rosters...")
    roster_df = df.groupby(['Team', 'PlayerID', 'PlayerName']).agg({
        'GameID': 'count',
        'Minutes': 'mean'
    }).reset_index()
    
    # Only consider players who played at least 5 games for the team
    core_roster = roster_df[roster_df['GameID'] >= 5]
    
    team_rosters = {}
    for _, row in core_roster.iterrows():
        team_name = row['Team']
        if team_name not in team_rosters:
            team_rosters[team_name] = []
        team_rosters[team_name].append({
            'PlayerID': row['PlayerID'],
            'PlayerName': row['PlayerName']
        })
            
    print(f"Identified core rosters for {len(team_rosters)} teams")
    
    # 2. Iterate through all games
    # We need to identify unique games. A game is defined by (GameID, Team)
    # We can get context from any player's record for that game
    games = df[['GameID', 'Team', 'GameDate', 'Opponent', 'Is_Home']].drop_duplicates()
    
    new_records = []
    seen_keys = set()
    print(f"Processing {len(games)} team-games...")
    
    for _, game in games.iterrows():
        game_id = game['GameID']
        team_name = game['Team']
        
        # Get players who actually played in this game
        played_in_game = set(df[df['GameID'] == game_id]['PlayerID'].unique())
        
        # Get full roster for this team
        roster = team_rosters.get(team_name, [])
        
        for player in roster:
            player_id = player['PlayerID']
            
            # Check if player played OR if we already generated a DNP for this game
            if player_id not in played_in_game and (player_id, game_id) not in seen_keys:
                # This player was DNP
                # Create synthetic record
                
                seen_keys.add((player_id, game_id))
                
                record = {
                    'GameID': game_id,
                    'PlayerID': player_id,
                    'PlayerName': player['PlayerName'],
                    'Team': team_name,
                    'Opponent': game['Opponent'],
                    'GameDate': game['GameDate'],
                    # 'Matchup': None, # Not in DB
                    'Minutes': 0.0,
                    'PTS': 0,
                    'REB': 0,
                    'AST': 0,
                    'FGA': 0,
                    'FTA': 0,
                    'Status': 'INACTIVE',
                    'Is_Home': game['Is_Home'],
                    'Rest_Days': 0
                }
                new_records.append(record)
                
    print(f"Generated {len(new_records)} DNP records")
    
    # 3. Insert into database
    if new_records:
        print("Inserting records (this may take a moment)...")
        # Process in chunks
        chunk_size = 1000
        for i in range(0, len(new_records), chunk_size):
            chunk = new_records[i:i+chunk_size]
            session.bulk_insert_mappings(GamesLog, chunk)
            session.commit()
            print(f"  Inserted {min(i+chunk_size, len(new_records))}/{len(new_records)}")
            
    print("✓ DNP generation complete")

if __name__ == "__main__":
    generate_dnps()
