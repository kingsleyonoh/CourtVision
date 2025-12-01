"""
Unit test for full team name conversion
"""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.database_persistence import get_player_team
from src.team_mapping import get_full_team_name

def test_full_team_names():
    """Test that we can convert abbreviations to full names"""
    
    # Test players from the recent alerts
    test_players = [
        "Dennis Schroder",
        "Craig Porter Jr.",
        "Donovan Clingan",
        "LeBron James"
    ]
    
    print("Testing full team name conversion:\n")
    
    for player_name in test_players:
        team_abbr = get_player_team(player_name)
        team_full = get_full_team_name(team_abbr) if team_abbr else "NOT FOUND"
        status = "✅" if team_abbr else "❌"
        print(f"{status} {player_name:30} -> {team_abbr or 'N/A':5} -> {team_full}")

if __name__ == "__main__":
    test_full_team_names()
