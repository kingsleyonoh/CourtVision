"""
Data Quality Assurance Script
Verifies database integrity, coverage, and data quality for CourtVision.
"""

import pandas as pd
from sqlalchemy import create_engine
import os

def check_data_quality():
    print("=== CourtVision Data Quality Assurance ===\n")
    
    db_path = 'data/courtvision.db'
    if not os.path.exists(db_path):
        print(f"❌ Database not found at {db_path}")
        return
        
    engine = create_engine(f'sqlite:///{db_path}')
    
    # 1. Check Game Logs
    print("--- Game Logs Analysis ---")
    try:
        games_df = pd.read_sql("SELECT * FROM games_log", engine)
        print(f"Total Game Records: {len(games_df)}")
        
        if len(games_df) > 0:
            games_df['GameDate'] = pd.to_datetime(games_df['GameDate'])
            min_date = games_df['GameDate'].min()
            max_date = games_df['GameDate'].max()
            players = games_df['PlayerName'].nunique()
            
            print(f"Date Range: {min_date.date()} to {max_date.date()}")
            print(f"Unique Players: {players}")
            print(f"Columns: {len(games_df.columns)}")
            
            # Check for missing values in key columns
            missing_pts = games_df['PTS'].isnull().sum()
            print(f"Missing PTS: {missing_pts}")
            
            if len(games_df) > 20000:
                print("✓ Game log volume looks correct for full season")
            else:
                print("⚠ Warning: Game log volume seems low for full season")
        else:
            print("❌ No game logs found!")
            
    except Exception as e:
        print(f"❌ Error checking games_log: {e}")

    # 2. Check Odds Data
    print("\n--- Odds Data Analysis ---")
    try:
        odds_df = pd.read_sql("SELECT * FROM odds_log", engine)
        print(f"Total Odds Records: {len(odds_df)}")
        
        if len(odds_df) > 0:
            odds_df['Timestamp'] = pd.to_datetime(odds_df['Timestamp'])
            min_date = odds_df['Timestamp'].min()
            max_date = odds_df['Timestamp'].max()
            markets = odds_df['Market'].unique()
            bookmakers = odds_df['Bookmaker'].unique()
            
            print(f"Date Range: {min_date.date()} to {max_date.date()}")
            print(f"Markets Covered: {list(markets)}")
            print(f"Bookmakers: {len(bookmakers)} unique bookmakers")
            
            # Check coverage density
            days_covered = (max_date - min_date).days + 1
            avg_per_day = len(odds_df) / days_covered
            print(f"Average records per day: {avg_per_day:.1f}")
            
            if len(odds_df) > 100000:
                print("✓ Odds volume looks excellent")
            elif len(odds_df) > 10000:
                print("✓ Odds volume looks good")
            else:
                print("⚠ Warning: Odds volume seems low")
                
        else:
            print("❌ No odds records found!")
            
    except Exception as e:
        print(f"❌ Error checking odds_log: {e}")

    # 3. Check Player Config
    print("\n--- Player Config Analysis ---")
    try:
        import json
        with open('config/player_positions.json', 'r', encoding='utf-8') as f:
            config = json.load(f)
            print(f"Total Players Configured: {len(config)}")
            
            # Check distribution
            roles = pd.Series(list(config.values())).value_counts()
            print("Role Distribution:")
            print(roles.to_string())
            
            if len(config) > 450:
                print("✓ Player config coverage looks complete")
            else:
                print("⚠ Warning: Player config might be missing players")
                
    except Exception as e:
        print(f"❌ Error checking player config: {e}")

if __name__ == "__main__":
    check_data_quality()
