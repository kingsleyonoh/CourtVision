"""
Fetch historical odds data from The Odds API and store in database.
Uses the correct two-step process: fetch events, then fetch odds per event.
One-time fetch to build historical odds cache.
"""

import os
import requests
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
try:
    from src.setup import init_database, OddsLog
    from src.security_utils import (
        safe_http_get_json, sanitize_error,
        validate_path_segment, clamp_limit
    )
except ImportError:
    from setup import init_database, OddsLog
    from security_utils import (
        safe_http_get_json, sanitize_error,
        validate_path_segment, clamp_limit
    )
import time

load_dotenv()

ODDS_API_KEY = os.getenv('ODDS_API_KEY')
ODDS_API_BASE = 'https://api.the-odds-api.com/v4'


def fetch_historical_events(sport='basketball_nba', date_str=None):
    """
    Fetch historical event IDs for a specific date.
    Cost: 1 API credit
    
    Args:
        sport: Sport key
        date_str: Date in ISO format (YYYY-MM-DDTHH:MM:SSZ)
        
    Returns:
        list: Event data with IDs
    """
    if not ODDS_API_KEY:
        print("ERROR: ODDS_API_KEY not found in .env")
        return []
    
    safe_sport = validate_path_segment(sport, label='sport')
    url = f"{ODDS_API_BASE}/historical/sports/{safe_sport}/events"
    params = {
        'apiKey': ODDS_API_KEY,
        'date': date_str
    }
    
    try:
        data, _ = safe_http_get_json(url, params=params)
        
        # Response is wrapped in 'data' field
        if isinstance(data, dict) and 'data' in data:
            events = data['data']
        else:
            events = data if isinstance(data, list) else []
        
        return events if isinstance(events, list) else []
        
    except (requests.exceptions.RequestException, ValueError) as e:
        print(f"    ✗ Error fetching events: {sanitize_error(e)}")
        return []


def fetch_event_odds(sport, event_id, date_str, markets=['player_points']):
    """
    Fetch historical odds for a specific event.
    Cost: 10 × number_of_markets × number_of_regions API credits
    
    Args:
        sport: Sport key
        event_id: Event ID 
        date_str: Date in ISO format
        markets: List of markets to fetch
        
    Returns:
        dict: Odds data for the event
    """
    if not ODDS_API_KEY:
        print("ERROR: ODDS_API_KEY not found in .env")
        return None
    
    safe_sport = validate_path_segment(sport, label='sport')
    safe_event_id = validate_path_segment(str(event_id), label='event_id')
    url = f"{ODDS_API_BASE}/historical/sports/{safe_sport}/events/{safe_event_id}/odds"
    
    # Join markets into comma-separated string
    markets_str = ','.join(markets)
    
    params = {
        'apiKey': ODDS_API_KEY,
        'regions': 'us',
        'markets': markets_str,
        'oddsFormat': 'american',
        'date': date_str
    }
    
    try:
        data, _ = safe_http_get_json(url, params=params)
        
        # Return the wrapped data
        return data
        
    except (requests.exceptions.RequestException, ValueError) as e:
        print(f"      ✗ Error: {sanitize_error(e)}")
        return None


def parse_event_odds_to_records(odds_response):
    """
    Parse event odds response into database records.
    
    Args:
        odds_response: Response from fetch_event_odds
        
    Returns:
        list: Parsed records
    """
    records = []
    
    if not odds_response or 'data' not in odds_response:
        return records
    
    game_data = odds_response['data']
    game_id = game_data.get('id')
    timestamp = odds_response.get('timestamp')
    
    for bookmaker in game_data.get('bookmakers', []):
        bookmaker_name = bookmaker.get('title')
        
        for market in bookmaker.get('markets', []):
            market_key = market.get('key')
            
            for outcome in market.get('outcomes', []):
                # Player props have 'description' field with player name
                player_name = outcome.get('description')
                point = outcome.get('point')  # The line
                price = outcome.get('price')  # Odds
                side = outcome.get('name')  # OVER or UNDER
                
                if player_name and point is not None:
                    records.append({
                        'GameID': game_id,
                        'PlayerName': player_name,
                        'Market': market_key,
                        'Line': float(point),
                        'Odds': int(price) if isinstance(price, int) else price,
                        'Side': side,
                        'Bookmaker': bookmaker_name,
                        'Timestamp': timestamp
                    })
    
    return records


def store_odds_in_db(records, db_path='data/courtvision.db'):
    """
    Store odds records in database.
    
    Args:
        records: List of odds records
        db_path: Path to database
        
    Returns:
        int: Number of records inserted
    """
    if not records:
        return 0
    
    engine, SessionMaker = init_database(db_path)
    session = SessionMaker()
    
    inserted = 0
    
    try:
        entries = [
            OddsLog(
                GameID=record['GameID'],
                PlayerID=0,  # Map later if needed
                PlayerName=record['PlayerName'],
                Market=record['Market'],
                Line=record['Line'],
                Odds=record['Odds'],
                Bookmaker=record['Bookmaker'],
                Timestamp=pd.to_datetime(record['Timestamp'])
            )
            for record in records
        ]
        session.add_all(entries)
        session.commit()
        inserted = len(entries)
        
    except Exception as e:
        session.rollback()
        print(f"      Error inserting: {sanitize_error(e)}")
    finally:
        session.close()
        engine.dispose()
    
    return inserted


def fetch_odds_for_date_range(start_date, end_date, sport='basketball_nba',
                              markets=['player_points', 'player_rebounds', 'player_assists'],
                              max_events_per_day=None):
    """
    Fetch historical odds for a date range.
    
    Args:
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        sport: Sport key
        markets: List of markets to fetch
        max_events_per_day: Limit events per day (for cost control)
    """
    print(f"\n=== Fetching Historical Odds ===")
    print(f"Date range: {start_date} to {end_date}")
    print(f"Sport: {sport}")
    print(f"Markets: {', '.join(markets)}")
    print(f"Cost per event: {10 * len(markets)} credits\n")
    
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')
    
    total_inserted = 0
    total_events = 0
    total_cost = 0
    current = start
    
    while current <= end:
        date_str = current.strftime('%Y-%m-%dT12:00:00Z')
        
        print(f"\n--- {current.strftime('%Y-%m-%d')} ---")
        
        # Step 1: Get events for this date
        events = fetch_historical_events(sport, date_str)
        
        if not events:
            print(f"  No events found")
            current += timedelta(days=1)
            continue
        
        print(f"  Found {len(events)} events")
        total_cost += 1  # Cost for fetching events
        
        # Limit events if specified (bounded)
        if max_events_per_day is not None:
            bounded_max = clamp_limit(max_events_per_day, minimum=1, maximum=50, default=15)
            events = events[:bounded_max]
            print(f"  Processing first {len(events)} events")
        
        # Step 2: Fetch odds for each event
        day_records = []
        
        for i, event in enumerate(events, 1):
            event_id = event['id']
            home = event.get('home_team', 'Unknown')
            away = event.get('away_team', 'Unknown')
            
            print(f"  [{i}/{len(events)}] {away} @ {home}")
            
            # Fetch odds for this event
            odds_data = fetch_event_odds(sport, event_id, date_str, markets)
            
            if odds_data:
                # Parse records
                records = parse_event_odds_to_records(odds_data)
                day_records.extend(records)
                print(f"      ✓ Got {len(records)} prop lines")
                
                total_cost += (10 * len(markets))  # Cost per event
            
            # Rate limiting
            time.sleep(0.5)
        
        # Store all records for this day
        if day_records:
            inserted = store_odds_in_db(day_records)
            total_inserted += inserted
            total_events += len(events)
            print(f"  → Stored {inserted} total records")
        
        current += timedelta(days=1)
        time.sleep(1)  # Rate limiting between days
    
    print(f"\n{'='*60}")
    print(f"✓ Historical odds fetch complete!")
    print(f"Total events processed: {total_events}")
    print(f"Total records inserted: {total_inserted}")
    print(f"Estimated API cost: ~{total_cost} credits")
    print(f"{'='*60}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Fetch historical odds from The Odds API')
    parser.add_argument('--start-date', type=str, required=True,
                       help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, required=True,
                       help='End date (YYYY-MM-DD)')
    parser.add_argument('--sport', type=str, default='basketball_nba',
                       help='Sport key (default: basketball_nba)')
    parser.add_argument('--markets', type=str, 
                       default='player_points,player_rebounds,player_assists',
                       help='Comma-separated list of markets')
    parser.add_argument('--max-events-per-day', type=int, default=None,
                       help='Limit events per day (for cost control)')
    
    args = parser.parse_args()
    
    # Parse markets
    markets = [m.strip() for m in args.markets.split(',')]
    
    # Validate dates
    try:
        start_dt = datetime.strptime(args.start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(args.end_date, '%Y-%m-%d')
    except ValueError:
        print("Error: Dates must be in YYYY-MM-DD format")
        exit(1)
    
    # Note: Player props only available from May 3, 2023
    min_date = datetime(2023, 5, 3)
    if start_dt < min_date:
        print(f"Warning: Player props only available from {min_date.strftime('%Y-%m-%d')} onwards")
        print(f"Adjusting start date...")
        args.start_date = min_date.strftime('%Y-%m-%d')
    
    # Estimate cost
    days = (end_dt -max(start_dt, min_date)).days + 1
    estimated_events = days * 10  # Rough estimate: 10 games/day
    estimated_cost = days + (estimated_events * 10 * len(markets))
    
    print(f"\nEstimated API cost: ~{estimated_cost} credits")
    print(f"(Assumes ~10 events/day, {len(markets)} markets)")
    
    response = input("\nProceed? (y/n): ")
    if response.lower() != 'y':
        print("Cancelled")
        exit(0)
    
    fetch_odds_for_date_range(
        start_date=args.start_date,
        end_date=args.end_date,
        sport=args.sport,
        markets=markets,
        max_events_per_day=args.max_events_per_day
    )
