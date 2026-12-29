"""
Fetch today's active players from TheOddsAPI player props.
Uses the fact that sportsbooks only list props for players expected to play.
This solves the "ghost player" problem by filtering to bookmaker-confirmed actives.
"""

import os
import requests
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
try:
    from src.security_utils import safe_http_get_json, sanitize_error, validate_path_segment
except ImportError:
    from security_utils import safe_http_get_json, sanitize_error, validate_path_segment

load_dotenv()

ODDS_API_KEY = os.getenv('ODDS_API_KEY')
ODDS_API_BASE = 'https://api.the-odds-api.com/v4'


def fetch_todays_games():
    """
    Fetch today's NBA games.
    Cost: 1 API credit
    
    Returns:
        list: Game data with event IDs
    """
    if not ODDS_API_KEY:
        print("ERROR: ODDS_API_KEY not found in .env")
        return []
    
    url = f"{ODDS_API_BASE}/sports/basketball_nba/events"
    params = {
        'apiKey': ODDS_API_KEY
    }
    
    try:
        games, _ = safe_http_get_json(url, params=params)
        if not isinstance(games, list):
            print("✗ Unexpected response format when fetching games")
            return []
        
        print(f"✓ Found {len(games)} upcoming NBA games")
        return games
        
    except (requests.exceptions.RequestException, ValueError) as e:
        print(f"✗ Error fetching games: {sanitize_error(e)}")
        return []


def fetch_active_players_for_game(event_id, game_info):
    """
    Fetch active players for a specific game by checking player props.
    Cost: 1 API credit per market (we use 1 market: player_points)
    
    Args:
        event_id: Event ID from TheOddsAPI
        game_info: Game metadata (home/away teams)
        
    Returns:
        set: Player names with active props
    """
    if not ODDS_API_KEY:
        print("ERROR: ODDS_API_KEY not found in .env")
        return set()
    
    safe_event_id = validate_path_segment(str(event_id), label='event_id')
    url = f"{ODDS_API_BASE}/sports/basketball_nba/events/{safe_event_id}/odds"
    params = {
        'apiKey': ODDS_API_KEY,
        'regions': 'us',
        'markets': 'player_points',  # Just use one market to save credits
        'oddsFormat': 'american'
    }
    
    try:
        data, _ = safe_http_get_json(url, params=params)
        
        active_players = set()
        
        # Extract player names from bookmaker data
        if isinstance(data, dict) and 'bookmakers' in data and len(data['bookmakers']) > 0:
            bookmaker = data['bookmakers'][0]  # Use first bookmaker
            
            for market in bookmaker.get('markets', []):
                if market['key'] == 'player_points':
                    for outcome in market.get('outcomes', []):
                        player_name = outcome.get('description') or outcome.get('name')
                        if player_name:
                            active_players.add(player_name)
        
        return active_players
        
    except (requests.exceptions.RequestException, ValueError) as e:
        print(f"  ✗ Error fetching props for {game_info['home_team']} vs {game_info['away_team']}: {sanitize_error(e)}")
        return set()


def get_all_active_players():
    """
    Main function: Fetch all active players from today's games.
    
    Returns:
        dict: {player_name: [list of games they're playing in]}
    """
    print("\n=== Fetching Active Players from TheOddsAPI ===\n")
    
    # Step 1: Get today's games
    games = fetch_todays_games()
    
    if not games:
        print("No games found for today.")
        return {}
    
    # Step 2: For each game, fetch player props
    all_active_players = {}
    
    for game in games:
        event_id = game['id']
        home_team = game['home_team']
        away_team = game['away_team']
        game_time = game.get('commence_time', '')
        
        print(f"\nProcessing {away_team} @ {home_team}...")
        
        active_players = fetch_active_players_for_game(event_id, game)
        
        print(f"  Found {len(active_players)} active players with props")
        
        # Track which games each player is in
        for player in active_players:
            if player not in all_active_players:
                all_active_players[player] = []
            all_active_players[player].append({
                'home_team': home_team,
                'away_team': away_team,
                'game_time': game_time
            })
    
    print(f"\n✓ Total unique active players: {len(all_active_players)}")
    
    return all_active_players


def save_active_players(active_players, output_path='data/active_players.json'):
    """Save active players list to JSON for use by generate_scenarios.py"""
    import json
    
    output_data = {
        'fetch_time': datetime.now().isoformat(),
        'player_count': len(active_players),
        'players': active_players  # Save the full dict with team info
    }
    
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n✓ Saved active players to {output_path}")


if __name__ == '__main__':
    active_players = get_all_active_players()
    
    if active_players:
        # Save to file
        save_active_players(active_players)
        
        # Show sample
        print("\nSample active players:")
        for i, player in enumerate(list(active_players.keys())[:10]):
            print(f"  - {player}")
        
        if len(active_players) > 10:
            print(f"  ... and {len(active_players) - 10} more")
