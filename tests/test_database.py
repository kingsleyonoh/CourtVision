"""
Unit tests for database schema and constraints.
Validates composite keys, indexes, and synthetic DNP rows.
"""

import pytest
import pandas as pd
import sys
import os
from sqlalchemy import inspect, create_engine

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from setup import init_database, GamesLog


class TestDatabaseSchema:
    """Test suite for database schema compliance"""
    
    @pytest.fixture
    def test_db(self, tmp_path):
        """Create a temporary test database"""
        db_path = tmp_path / "test_courtvision.db"
        engine, Session = init_database(str(db_path))
        return engine, Session
    
    def test_games_log_composite_primary_key(self, test_db):
        """Verify games_log has composite PK on (PlayerID, GameID)"""
        engine, _ = test_db
        inspector = inspect(engine)
        
        # Get primary key columns
        pk = inspector.get_pk_constraint('games_log')
        pk_columns = pk['constrained_columns']
        
        # Should have composite key on PlayerID and GameID
        assert len(pk_columns) == 2, "Should have composite primary key"
        assert 'PlayerID' in pk_columns, "PlayerID should be in PK"
        assert 'GameID' in pk_columns, "GameID should be in PK"
        
        print("✓ Composite primary key (PlayerID, GameID) validated")
    
    def test_synthetic_dnp_rows_can_be_created(self, test_db):
        """Verify 0-minute rows can be inserted for inactive players"""
        _, Session = test_db
        session = Session()
        
        try:
            # Insert a DNP row (Minutes = 0, Status = INACTIVE)
            dnp_row = GamesLog(
                PlayerID=2544,
                GameID='0022300100',
                PlayerName='Joel Embiid',
                Team='PHI',
                Opponent='BOS',
                GameDate=pd.Timestamp('2023-10-24'),
                Minutes=0,
                PTS=0,
                REB=0,
                AST=0,
                FGA=0,
                FTA=0,
                Status='INACTIVE',
                Is_Home=True,
                Rest_Days=1
            )
            
            session.add(dnp_row)
            session.commit()
            
            # Query it back
            result = session.query(GamesLog).filter_by(
                PlayerID=2544,
                GameID='0022300100'
            ).first()
            
            assert result is not None, "DNP row should be in database"
            assert result.Minutes == 0, "Minutes should be 0"
            assert result.Status == 'INACTIVE', "Status should be INACTIVE"
            
            print("✓ Synthetic DNP rows can be created and queried")
            
        finally:
            session.close()
    
    def test_odds_log_index_exists(self, test_db):
        """Verify odds lookups are indexed properly"""
        engine, _ = test_db
        inspector = inspect(engine)
        
        # Get indexes on odds_log table
        indexes = inspector.get_indexes('odds_log')
        
        # Should have index on (GameID, PlayerID, Market, Timestamp)
        index_names = [idx['name'] for idx in indexes]
        
        # Check that our index exists
        assert any('odds_lookup' in name for name in index_names), \
            "Should have index for odds lookups"
        
        print("✓ Odds log index exists")
    
    def test_no_duplicate_game_logs(self, test_db):
        """Verify no duplicate entries in games_log"""
        _, Session = test_db
        session = Session()
        
        try:
            # Insert first row
            game1 = GamesLog(
                PlayerID=2544,
                GameID='0022300100',
                PlayerName='Joel Embiid',
                Team='PHI',
                Opponent='BOS',
                GameDate=pd.Timestamp('2023-10-24'),
                Minutes=35,
                PTS=25,
                REB=10,
                AST=5,
                FGA=18,
                FTA=8,
                Status='ACTIVE',
                Is_Home=True,
                Rest_Days=1
            )
            
            session.add(game1)
            session.commit()
            
            # Try to insert duplicate (same PlayerID, GameID)
            game2 = GamesLog(
                PlayerID=2544,
                GameID='0022300100',
                PlayerName='Joel Embiid',
                Team='PHI',
                Opponent='BOS',
                GameDate=pd.Timestamp('2023-10-24'),
                Minutes=30,  # Different stats
                PTS=20,
                REB=8,
                AST=4,
                FGA=15,
                FTA=6,
                Status='ACTIVE',
                Is_Home=True,
                Rest_Days=1
            )
            
            session.add(game2)
            
            # This should raise an IntegrityError due to PK constraint
            with pytest.raises(Exception):  # SQLAlchemy IntegrityError
                session.commit()
            
            print("✓ Composite PK prevents duplicate entries")
            
        finally:
            session.rollback()
            session.close()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
