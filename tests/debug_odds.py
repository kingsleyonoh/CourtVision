"""
Debug script to test historical player props using the correct two-step process.
Step 1: Get historical event IDs
Step 2: Fetch odds for specific events
"""

import os
import requests
from dotenv import load_dotenv
import json
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.security_utils import (
    safe_http_get_json,
    sanitize_error,
    close_http_session,
    validate_path_segment,
)

load_dotenv()

ODDS_API_KEY = os.getenv('ODDS_API_KEY')
ODDS_API_BASE = 'https://api.the-odds-api.com/v4'

print("=== Testing Historical Player Props (Correct Method) ===\n")

# Step 1: Get historical events for a specific date
test_date = '2023-10-24T12:00:00Z'  # Start of 2023-24 season
sport = 'basketball_nba'

print("STEP 1: Fetching historical events...")
print(f"Date: {test_date}\n")

events_url = f"{ODDS_API_BASE}/historical/sports/{sport}/events"
events_params = {
    'apiKey': ODDS_API_KEY,
    'date': test_date
}

try:
    events_data, events_headers = safe_http_get_json(events_url, params=events_params)
    
    # The response is wrapped in a structure with 'data' field
    if isinstance(events_data, dict) and 'data' in events_data:
        events = events_data['data']
    else:
        events = events_data
    
    print(f"✓ Found {len(events)} events")
    
    if len(events) == 0:
        print("No events found for this date. Try a different date during NBA season.")
        exit(0)
    
    # Show first event
    first_event = events[0]
    event_id = first_event['id']
    home_team = first_event.get('home_team', 'Unknown')
    away_team = first_event.get('away_team', 'Unknown')
    
    print(f"\nFirst event:")
    print(f"  ID: {event_id}")
    print(f"  Game: {away_team} @ {home_team}")
    print(f"  Commence: {first_event.get('commence_time')}")
    
    # Check quota
    remaining = events_headers.get('x-requests-remaining', 'unknown')
    used = events_headers.get('x-requests-last', 'unknown')
    print(f"\n  Quota used for events: {used}")
    print(f"  Remaining: {remaining}")
    
except Exception as e:
    print(f"❌ Error fetching events: {sanitize_error(e)}")
    close_http_session()
    exit(1)

# Step 2: Fetch odds for the first event
print(f"\n{'='*60}")
print("STEP 2: Fetching odds for first event...")
print(f"Event ID: {event_id}\n")

event_id = validate_path_segment(str(event_id), "event_id")
odds_url = f"{ODDS_API_BASE}/historical/sports/{sport}/events/{event_id}/odds"
odds_params = {
    'apiKey': ODDS_API_KEY,
    'regions': 'us',
    'markets': 'player_points',  # Just test one market
    'oddsFormat': 'american',
    'date': test_date
}

try:
    odds_data, odds_headers = safe_http_get_json(odds_url, params=odds_params)
    
    print("✓ Success!")
    
    # Extract the actual data
    if 'data' in odds_data:
        game_data = odds_data['data']
        timestamp = odds_data.get('timestamp')
        print(f"  Snapshot timestamp: {timestamp}")
        
        if 'bookmakers' in game_data:
            total_props = 0
            for bookmaker in game_data['bookmakers']:
                for market in bookmaker.get('markets', []):
                    if market['key'] == 'player_points':
                        total_props = len(market['outcomes'])
                        print(f"\n  Bookmaker: {bookmaker['title']}")
                        print(f"  Player props found: {total_props}")
                        
                        # Show sample
                        if total_props > 0:
                            sample = market['outcomes'][0]
                            print(f"\n  Sample prop:")
                            print(f"    Player: {sample.get('description')}")
                            print(f"    Line: {sample.get('point')}")
                            print(f"    {sample.get('name')}: {sample.get('price')}")
                        break
    
    # Check quota
    remaining = odds_headers.get('x-requests-remaining', 'unknown')
    used = odds_headers.get('x-requests-last', 'unknown')
    print(f"\n  Quota used for odds: {used}")
    print(f"  Remaining: {remaining}")
    
    print(f"\n{'='*60}")
    print("✓ Historical player props working correctly!")
    print(f"{'='*60}")
    
except Exception as e:
    print(f"❌ Error fetching odds: {sanitize_error(e)}")
    exit(1)
finally:
    close_http_session()
