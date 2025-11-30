"""
Build player position configuration from NBA API data.
Generates player_positions.json as source of truth.
"""

from nba_api.stats.static import players
from nba_api.stats.endpoints import commonplayerinfo, playercareerstats
import pandas as pd
import json
import os
import time
from dotenv import load_dotenv

load_dotenv()


def get_player_position_from_height(height_str, stats_df=None):
    """
    Assign position based on height and play style.
    
    Args:
        height_str: Height in format "6-7" or "6'7\""
        stats_df: Optional stats dataframe for additional context
        
    Returns:
        Position: "Guard", "Wing", or "Big"
    """
    # Parse height
    if not height_str or height_str == '':
        return "Wing"  # Default
    
    # Convert to inches
    parts = height_str.replace("'", "-").replace("\"", "").split("-")
    if len(parts) == 2:
        feet, inches = int(parts[0]), int(parts[1])
        total_inches = feet * 12 + inches
    else:
        return "Wing"  # Default if can't parse
    
    # Position logic
    if total_inches < 77:  # < 6'5"
        return "Guard"
    elif total_inches <= 81:  # 6'5" - 6'9"
        return "Wing"
    else:  # > 6'9"
        return "Big"


def build_player_positions(season='2023-24', min_games=10, output_path='config/player_positions.json'):
    """
    Build player position mapping from NBA API.
    
    Args:
        season: NBA season (e.g., '2023-24')
        min_games: Minimum games played to be included
        output_path: Where to save the JSON config
        
    Returns:
        dict: Player positions mapping
    """
    print(f"Building player positions for {season}...")
    
    # Get all active players
    all_players = players.get_active_players()
    print(f"Found {len(all_players)} active players")
    
    position_map = {}
    processed = 0
    
    for player in all_players:
        player_id = player['id']
        player_name = player['full_name']
        
        try:
            # Get player info for height
            info = commonplayerinfo.CommonPlayerInfo(player_id=player_id)
            player_info_df = info.get_data_frames()[0]
            
            if len(player_info_df) > 0:
                height = player_info_df['HEIGHT'].iloc[0]
                position = get_player_position_from_height(height)
                
                # Get career stats to filter by games played
                career = playercareerstats.PlayerCareerStats(player_id=player_id)
                career_df = career.get_data_frames()[0]
                
                # Filter for the specified season
                season_df = career_df[career_df['SEASON_ID'] == season]
                
                if len(season_df) > 0 and season_df['GP'].iloc[0] >= min_games:
                    position_map[player_name] = position
                    processed += 1
                    
                    if processed % 50 == 0:
                        print(f"  Processed {processed} players...")
            
            # Rate limiting
            time.sleep(0.6)  # NBA API rate limit
            
        except Exception as e:
            print(f"  Warning: Could not process {player_name}: {e}")
            continue
    
    print(f"✓ Processed {processed} players with {min_games}+ games")
    
    # Apply manual overrides
    overrides_path = 'config/overrides.json'
    if os.path.exists(overrides_path):
        with open(overrides_path, 'r') as f:
            overrides = json.load(f)
        
        for player_name, position in overrides.items():
            if player_name in position_map or True:  # Apply override regardless
                position_map[player_name] = position
                print(f"  Override applied: {player_name} → {position}")
    
    # Save to JSON
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(position_map, f, indent=2)
    
    print(f"✓ Saved player positions to {output_path}")
    
    # Print distribution
    positions_count = pd.Series(list(position_map.values())).value_counts()
    print(f"\nPosition Distribution:")
    for pos, count in positions_count.items():
        print(f"  {pos}: {count}")
    
    return position_map


if __name__ == '__main__':
    positions = build_player_positions(season='2023-24', min_games=10)
    print(f"\nTotal players in config: {len(positions)}")
