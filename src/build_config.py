"""
Build player position configuration.
Fetches player data from NBA API and assigns positions based on height.
Optimized to use BULK fetch (1 API call) instead of 500+ individual calls.
"""

import json
import os
import time
import pandas as pd
from nba_api.stats.endpoints import leaguedashplayerbiostats

# Configuration
CONFIG_DIR = 'config'
POSITIONS_FILE = os.path.join(CONFIG_DIR, 'player_positions.json')
OVERRIDES_FILE = os.path.join(CONFIG_DIR, 'overrides.json')

# Position thresholds (in inches)
# Guard: < 6'5" (77 inches)
# Wing: 6'5" - 6'9" (77 - 81 inches)
# Big: > 6'9" (81 inches)
HEIGHT_THRESHOLDS = {
    'Guard_Max': 77,
    'Wing_Max': 81
}

def parse_height(height_str):
    """
    Convert height string 'ft-in' to inches.
    Example: '6-6' -> 78
    """
    try:
        if not isinstance(height_str, str) or '-' not in height_str:
            return 0
        
        feet, inches = map(int, height_str.split('-'))
        return (feet * 12) + inches
    except Exception:
        return 0

def get_player_position_from_height(height_inches):
    """Assign position based on height in inches."""
    if height_inches < HEIGHT_THRESHOLDS['Guard_Max']:
        return "Guard"
    elif height_inches <= HEIGHT_THRESHOLDS['Wing_Max']:
        return "Wing"
    else:
        return "Big"

def load_overrides():
    """Load manual position overrides."""
    if os.path.exists(OVERRIDES_FILE):
        with open(OVERRIDES_FILE, 'r') as f:
            return json.load(f)
    return {}

def build_config(season='2023-24'):
    """
    Fetch all player data in ONE call and build position config.
    """
    print(f"Building player positions for {season}...")
    print("Using optimized BULK fetch (1 API call)...")
    
    # Ensure config directory exists
    os.makedirs(CONFIG_DIR, exist_ok=True)
    
    try:
        # Fetch bio stats for ALL players at once
        bio_stats = leaguedashplayerbiostats.LeagueDashPlayerBioStats(
            season=season,
            per_mode_simple='PerGame',
            timeout=30
        )
        df = bio_stats.get_data_frames()[0]
        
        print(f"✓ Successfully fetched data for {len(df)} players")
        
    except Exception as e:
        print(f"❌ Error fetching bulk data: {e}")
        return
    
    player_positions = {}
    overrides = load_overrides()
    
    # Process each player
    stats = {'Guard': 0, 'Wing': 0, 'Big': 0}
    
    for _, row in df.iterrows():
        player_name = row['PLAYER_NAME']
        height_str = row['PLAYER_HEIGHT']
        
        # Check override first
        if player_name in overrides:
            position = overrides[player_name]
            # print(f"  Override: {player_name} -> {position}")
        else:
            # Parse height and assign
            height_inches = parse_height(height_str)
            
            if height_inches > 0:
                position = get_player_position_from_height(height_inches)
            else:
                print(f"  Warning: Invalid height for {player_name} ({height_str}), defaulting to Wing")
                position = "Wing"
        
        player_positions[player_name] = position
        if position in stats:
            stats[position] += 1
            
    # Save to file
    with open(POSITIONS_FILE, 'w', encoding='utf-8') as f:
        json.dump(player_positions, f, indent=2)
        
    print(f"\n✓ Saved {len(player_positions)} players to {POSITIONS_FILE}")
    print("\nPosition Distribution:")
    for pos, count in stats.items():
        print(f"  {pos}: {count}")

if __name__ == '__main__':
    build_config()
