
import sys
import os
sys.path.insert(0, 'src')

try:
    from src.populate_teams import populate_teams
    print("✅ Successfully imported populate_teams")
except ImportError as e:
    print(f"❌ Failed to import: {e}")
