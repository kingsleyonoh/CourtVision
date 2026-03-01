from src.generate_scenarios import ScenarioEngine
import pandas as pd

# Fix encoding for console
import sys
sys.stdout.reconfigure(encoding='utf-8')

def test_roster():
    print("Testing ScenarioEngine...")
    engine = ScenarioEngine()
    
    print("\n1. Fetching Today's Games...")
    games = engine.fetch_todays_games()
    print(f"Games found: {len(games)}")
    for g in games:
        print(f"  {g['away_team']} @ {g['home_team']}")
        
    print("\n2. Fetching Roster for LAL...")
    roster = engine.get_team_roster_features('LAL')
    print(f"Roster size: {len(roster)}")
    if roster:
        print(f"First player: {roster[0]['name']}")
        
    print("\n3. Analyzing Impact for LeBron James (LAL)...")
    impact = engine.analyze_impact('LeBron James', 'LAL')
    print(f"Impact results: {len(impact)}")
    print(impact)

if __name__ == "__main__":
    test_roster()
