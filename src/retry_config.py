"""
Retry script to process players missing from player_positions.json.
Only processes players not already in the config.
"""

from nba_api.stats.static import players
from nba_api.stats.endpoints import commonplayerinfo, playercareerstats
import json
import os
import time
from build_config import get_player_position_from_height


def load_existing_config(config_path='config/player_positions.json'):
    """Load existing player positions config"""
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return json.load(f)
    return {}


def find_missing_players(config_path='config/player_positions.json'):
    """Find players not in config"""
    existing_config = load_existing_config(config_path)
    all_players = players.get_active_players()
    
    existing_names = set(existing_config.keys())
    all_names = {p['full_name'] for p in all_players}
    
    missing_names = all_names - existing_names
    
    print(f"Existing config has: {len(existing_names)} players")
    print(f"Total active players: {len(all_names)}")
    print(f"Missing players: {len(missing_names)}")
    
    # Get full player info for missing players
    missing_players = [p for p in all_players if p['full_name'] in missing_names]
    
    return missing_players, existing_config


def retry_missing_players(season='2023-24', min_games=10, 
                          config_path='config/player_positions.json',
                          max_retries=3):
    """
    Process only missing players and merge with existing config.
    
    Args:
        season: NBA season
        min_games: Minimum games to include
        config_path: Path to player_positions.json
        max_retries: Number of retries for failed requests
    """
    print(f"=== Retry Missing Players for {season} ===\n")
    
    missing_players, existing_config = find_missing_players(config_path)
    
    if len(missing_players) == 0:
        print("✓ No missing players! Config is complete.")
        return existing_config
    
    print(f"\nProcessing {len(missing_players)} missing players...\n")
    
    new_positions = {}
    processed = 0
    failed = []
    
    for player in missing_players:
        player_id = player['id']
        player_name = player['full_name']
        
        success = False
        
        # Retry logic
        for attempt in range(max_retries):
            try:
                # Get player info for height
                info = commonplayerinfo.CommonPlayerInfo(
                    player_id=player_id,
                    timeout=45  # Longer timeout for retries
                )
                player_info_df = info.get_data_frames()[0]
                
                if len(player_info_df) > 0:
                    height = player_info_df['HEIGHT'].iloc[0]
                    position = get_player_position_from_height(height)
                    
                    # Get career stats
                    career = playercareerstats.PlayerCareerStats(
                        player_id=player_id,
                        timeout=45
                    )
                    career_df = career.get_data_frames()[0]
                    
                    # Filter for season
                    season_df = career_df[career_df['SEASON_ID'] == season]
                    
                    if len(season_df) > 0 and season_df['GP'].iloc[0] >= min_games:
                        new_positions[player_name] = position
                        processed += 1
                        success = True
                        
                        if processed % 10 == 0:
                            print(f"  Processed {processed} missing players...")
                        
                        break  # Success, exit retry loop
                
                # Rate limiting
                time.sleep(0.6)
                
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"  Retry {attempt + 1}/{max_retries} for {player_name}...")
                    time.sleep(2)  # Wait longer before retry
                else:
                    print(f"  Warning: Failed to process {player_name} after {max_retries} attempts: {e}")
                    failed.append(player_name)
        
        if not success and processed > 0:
            # Save progress periodically
            if processed % 50 == 0:
                save_merged_config(existing_config, new_positions, config_path)
                print(f"  → Progress saved ({processed} processed)")
    
    # Merge and save final results
    merged_config = save_merged_config(existing_config, new_positions, config_path)
    
    print(f"\n✓ Retry complete!")
    print(f"  Successfully processed: {processed}")
    print(f"  Failed: {len(failed)}")
    print(f"  Total in config: {len(merged_config)}")
    
    if failed:
        print(f"\nFailed players (consider manual override):")
        for name in failed[:10]:  # Show first 10
            print(f"  - {name}")
        if len(failed) > 10:
            print(f"  ... and {len(failed) - 10} more")
    
    return merged_config


def save_merged_config(existing_config, new_positions, config_path):
    """Merge new positions with existing and save"""
    merged = {**existing_config, **new_positions}
    
    with open(config_path, 'w') as f:
        json.dump(merged, f, indent=2)
    
    return merged


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Retry missing players in position config')
    parser.add_argument('--season', type=str, default='2023-24',
                       help='NBA season (default: 2023-24)')
    parser.add_argument('--min-games', type=int, default=10,
                       help='Minimum games played (default: 10)')
    parser.add_argument('--max-retries', type=int, default=3,
                       help='Max retries per player (default: 3)')
    
    args = parser.parse_args()
    
    retry_missing_players(
        season=args.season,
        min_games=args.min_games,
        max_retries=args.max_retries
    )
