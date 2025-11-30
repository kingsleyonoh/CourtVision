"""
Test script to fetch all player bios in one request.
Avoids making 500+ individual API calls.
"""

from nba_api.stats.endpoints import leaguedashplayerbiostats
import pandas as pd
import json

def test_bulk_fetch():
    print("Attempting to fetch all player bios for 2023-24...")
    
    try:
        # Fetch bio stats for all players in one call
        bio_stats = leaguedashplayerbiostats.LeagueDashPlayerBioStats(
            season='2023-24',
            per_mode_simple='PerGame'
        )
        
        df = bio_stats.get_data_frames()[0]
        
        print(f"✓ Success! Fetched {len(df)} players.")
        print("\nColumns available:", list(df.columns))
        
        if 'PLAYER_NAME' in df.columns and 'PLAYER_HEIGHT' in df.columns:
            print("\nSample data:")
            print(df[['PLAYER_NAME', 'PLAYER_HEIGHT']].head())
            return True
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    test_bulk_fetch()
