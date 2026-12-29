"""
Quick test to verify Odds API access and check available data.
"""

import os
import requests
from dotenv import load_dotenv
from sqlalchemy import create_engine
import pandas as pd
try:
    from src.security_utils import safe_http_get_json, sanitize_error, close_http_session
except ImportError:
    from security_utils import safe_http_get_json, sanitize_error, close_http_session

load_dotenv()

ODDS_API_KEY = os.getenv('ODDS_API_KEY')
ODDS_API_BASE = 'https://api.the-odds-api.com/v4'

print("=== Odds API Configuration Test ===\n")

# 1. Check if API key exists (never print key material or prefixes)
if not ODDS_API_KEY:
    print("❌ ERROR: ODDS_API_KEY not found in .env")
    exit(1)
else:
    print("✓ API Key found (configured)")

# 2. Test live odds endpoint (doesn't use quota for sports list)
print("\n--- Testing API Connection ---")
try:
    url = f"{ODDS_API_BASE}/sports"
    params = {'apiKey': ODDS_API_KEY}
    sports, _ = safe_http_get_json(url, params=params)
    nba_sports = [s for s in sports if 'basketball' in s['key']]
    
    print(f"✓ API connection successful!")
    print(f"  Available basketball sports: {[s['key'] for s in nba_sports]}")
    
except Exception as e:
    print(f"❌ API connection failed: {sanitize_error(e)}")
    close_http_session()
    exit(1)

# 3. Check current odds records in database
print("\n--- Database Status ---")
engine = None
try:
    engine = create_engine('sqlite:///data/courtvision.db', connect_args={'timeout': 30})
    
    count_query = "SELECT COUNT(*) as count FROM odds_log"
    df = pd.read_sql(count_query, engine)
    count = df['count'].iloc[0]
    
    print(f"Odds records currently in database: {count}")
    
    if count > 0:
        sample_query = "SELECT * FROM odds_log LIMIT 5"
        sample_df = pd.read_sql(sample_query, engine)
        print("\nSample records:")
        print(sample_df[['PlayerName', 'Market', 'Line', 'Odds', 'Bookmaker']])
    
except Exception as e:
    print(f"Database query error: {sanitize_error(e)}")
finally:
    if engine is not None:
        engine.dispose()

# 4. Test live player props (uses 1 request)
print("\n--- Testing Live Player Props ---")
print("(This will use 1 API request)")

try:
    url = f"{ODDS_API_BASE}/sports/basketball_nba/odds"
    params = {
        'apiKey': ODDS_API_KEY,
        'regions': 'us',
        'markets': 'player_points',
        'oddsFormat': 'american'
    }
    
    data, headers = safe_http_get_json(url, params=params)
    
    if isinstance(data, list) and len(data) > 0:
        print(f"✓ Got {len(data)} games with player props")
        
        # Show sample
        first_game = data[0]
        if 'bookmakers' in first_game and len(first_game['bookmakers']) > 0:
            first_bookmaker = first_game['bookmakers'][0]
            if 'markets' in first_bookmaker and len(first_bookmaker['markets']) > 0:
                first_market = first_bookmaker['markets'][0]
                print(f"  Sample market: {first_market['key']}")
                if 'outcomes' in first_market:
                    print(f"  Players in first game: {len(first_market['outcomes'])}")
    else:
        print("⚠ No live games with player props available right now")
    
    # Check quota
    remaining = headers.get('x-requests-remaining', 'unknown')
    used = headers.get('x-requests-used', 'unknown')
    print(f"\n📊 API Quota:")
    print(f"  Requests used: {used}")
    print(f"  Requests remaining: {remaining}")
    
except Exception as e:
    print(f"❌ Error testing live props: {sanitize_error(e)}")
finally:
    close_http_session()

print("\n" + "="*50)
print("✓ Configuration test complete!")
print("="*50)
