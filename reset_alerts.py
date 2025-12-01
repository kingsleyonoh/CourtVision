import sys
import os
from sqlalchemy import text

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.database_persistence import get_session
from src.setup import SentAlerts

def reset_alerts():
    print("🗑️ Resetting sent_alerts table...")
    session = get_session()
    try:
        # Delete all records
        num_deleted = session.query(SentAlerts).delete()
        session.commit()
        print(f"✅ Deleted {num_deleted} records from sent_alerts.")
    except Exception as e:
        session.rollback()
        print(f"❌ Error resetting alerts: {e}")
    finally:
        session.close()

if __name__ == "__main__":
    reset_alerts()
