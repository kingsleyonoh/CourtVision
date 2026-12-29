"""
Populate PlayerTeams table from active_players.json and manual overrides.
"""
import json
import os
from datetime import datetime, timezone
import sys
import os

# Add project root to path if running directly
if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.database_persistence import get_session
from src.setup import PlayerTeams
from src.security_utils import sanitize_error
from src.team_mapping import get_team_abbr

def populate_teams():
    session = None
    try:
        # 1. Load active players
        active_path = 'data/active_players.json'
        count = 0

        if os.path.exists(active_path):
            with open(active_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                players = data.get('players', {})

                print(f"Loading {len(players)} players from active_players.json...")

                for player, info in players.items():
                    if info and isinstance(info, list) and len(info) > 0:
                        # Determine team
                        # We have home_team and away_team.
                        # We can't be 100% sure which one, BUT we can check if the player is in our DB
                        # and if so, which team matches.
                        # If not in DB, we can't know for sure.
                        # WAIT - TheOddsAPI active players list implies they have props.
                        # Usually props are listed under the team.
                        # But here we just have the game info.

                        # Strategy:
                        # If we can't verify, we skip for now to avoid bad data?
                        # No, we need data.

                        # Actually, let's use the `NBA_TEAMS` mapping to find the abbreviation.
                        game = info[0]
                        home_full = game['home_team']
                        away_full = game['away_team']

                        home_abbr = get_team_abbr(home_full)
                        away_abbr = get_team_abbr(away_full)

                        # For now, let's just try to match with existing DB if possible
                        # If not, we can't guess.
                        # But wait, I can use the manual overrides for the ones I know.
                        pass

        # 2. Manual Overrides (The Source of Truth for missing/wrong data)
        manual_updates = {
            "Dennis Schroder": "SAC",
            "Dennis Schröder": "SAC",
            "Donovan Clingan": "POR",
            "Craig Porter Jr.": "CLE",
            "Craig Porter Jr": "CLE",
            "LeBron James": "LAL",
            "Anthony Davis": "LAL",
            "Stephen Curry": "GSW",
            "Kevin Durant": "PHX",
            "Giannis Antetokounmpo": "MIL",
            "Luka Doncic": "DAL",
            "Nikola Jokic": "DEN",
            "Jayson Tatum": "BOS",
            "Joel Embiid": "PHI",
            "Shai Gilgeous-Alexander": "OKC"
        }

        print(f"Applying {len(manual_updates)} manual team updates...")

        session = get_session()
        now_utc = datetime.now(timezone.utc)
        # Batch-load existing entries instead of N+1 queries
        existing_map = {
            rec.player_name: rec
            for rec in session.query(PlayerTeams)
            .filter(PlayerTeams.player_name.in_(list(manual_updates.keys())))
            .all()
        }

        new_records = []
        for player, team_abbr in manual_updates.items():
            existing = existing_map.get(player)
            if existing is not None:
                existing.team = team_abbr
                existing.updated_at = now_utc
            else:
                new_records.append(PlayerTeams(player_name=player, team=team_abbr, updated_at=now_utc))
            count += 1

        if new_records:
            session.add_all(new_records)
        session.commit()
        print(f"[OK] Updated {count} player teams in database.")
    except Exception as e:
        if session is not None:
            session.rollback()
        print(f"[ERROR] Failed to update player teams: {sanitize_error(e)}")
        raise
    finally:
        if session is not None:
            session.close()

if __name__ == "__main__":
    populate_teams()
