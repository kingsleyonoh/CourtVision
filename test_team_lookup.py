"""
Unit test for team lookup functionality
"""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.database_persistence import get_player_team

def test_team_lookup():
    """Test that we can look up teams for known players"""
    
    # Test players from the recent alerts
    test_players = [
        "Dennis Schroder",
        "Dennis Schröder",  # With umlaut
        "Craig Porter Jr.",
        "Craig Porter Jr",   # Without period
        "Donovan Clingan",
        "LeBron James",  # Known player
        "Giannis Antetokounmpo"  # Another known player
    ]
    
    print("Testing team lookup for known players:\n")
    
    for player_name in test_players:
        team = get_player_team(player_name)
        status = "✅" if team else "❌"
        print(f"{status} {player_name:30} -> {team or 'NOT FOUND'}")
    
    print("\n" + "="*60)
    print("Testing database query directly:")
    
    # Let's also check what player names are actually in the database
    from src.database_persistence import get_session
    from src.setup import GamesLog
    
    session = get_session()
    
    # Get some recent player names from the database
    print("\nSample of player names in database:")
    recent_players = session.query(GamesLog.PlayerName, GamesLog.Team)\
        .distinct()\
        .limit(20)\
        .all()
    
    for player, team in recent_players:
        print(f"  {player:30} -> {team}")
    
    session.close()

if __name__ == "__main__":
    test_team_lookup()
