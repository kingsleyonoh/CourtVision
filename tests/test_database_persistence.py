"""
Unit tests for database_persistence module.
Tests saving and retrieving data from the database.
"""

import sys
import os
# Add parent directory AND src directory to path
# This mimics main.py environment where src is added to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
src_dir = os.path.join(parent_dir, 'src')

sys.path.insert(0, parent_dir)
sys.path.insert(0, src_dir)

import pytest
import pandas as pd
from datetime import datetime, date, timedelta
import tempfile

from src.setup import init_database
from src.database_persistence import (
    save_predictions_to_db, save_betting_sheet_to_db,
    save_paper_trade_results_to_db, save_news_to_db,
    get_predictions_for_date, calculate_total_pnl
)


@pytest.fixture
def test_db():
    """Create a temporary test database"""
    temp_dir = tempfile.mkdtemp()
    db_path = os.path.join(temp_dir, 'test_courtvision.db')
    
    # Initialize database
    init_database(db_path)
    
    yield db_path
    
    # Cleanup
    try:
        import gc
        gc.collect()  # Force garbage collection to release file handles
        
        if os.path.exists(db_path):
            os.remove(db_path)
        os.rmdir(temp_dir)
    except PermissionError:
        print(f"Warning: Could not cleanup temp db {db_path} (Windows file lock)")
    except Exception as e:
        print(f"Warning: Cleanup failed: {e}")


def test_save_and_retrieve_predictions(test_db):
    """Test saving and retrieving predictions"""
    # Create sample predictions
    predictions_df = pd.DataFrame({
        'player': ['LeBron James', 'Stephen Curry'],
        'Team_Full': ['Lakers', 'Warriors'],
        'Opponent_Full': ['Celtics', 'Nets'],
        'scenario': ['base', 'base'],
        'minutes': [35.0, 32.0],
        'pts': [25.0, 28.0],
        'reb': [7.0, 5.0],
        'ast': [8.0, 6.0],
        'play_probability': [0.95, 0.92]
    })
    
    # Save to database
    test_date = date(2025, 12, 1)
    count = save_predictions_to_db(predictions_df, test_date, test_db)
    
    assert count == 2
    
    # Retrieve from database
    retrieved_df = get_predictions_for_date(test_date, test_db)
    
    assert len(retrieved_df) == 2
    assert 'LeBron James' in retrieved_df['player'].values
    assert 'Stephen Curry' in retrieved_df['player'].values


def test_save_betting_sheet(test_db):
    """Test saving betting sheet"""
    bets_df = pd.DataFrame({
        'Player': ['LeBron James'],
        'Team': ['Lakers'],
        'Market': ['player_points'],
        'Bet_Type': ['OVER'],
        'Our_Line': [24.5],
        'Bookmaker_Line': [22.5],
        'Edge': [2.0],
        'Confidence': [0.85],
        'Scenario': ['base'],
        'Portfolio': ['Selected']
    })
    
    test_date = date(2025, 12, 1)
    count = save_betting_sheet_to_db(bets_df, test_date, test_db)
    
    assert count == 1


def test_save_paper_trade_results(test_db):
    """Test saving paper trading results"""
    results_df = pd.DataFrame({
        'Date': [datetime(2025, 12, 1)],
        'Settlement_Date': [datetime(2025, 12, 1)],
        'Player': ['LeBron James'],
        'Team': ['Lakers'],
        'Market': ['player_points'],
        'Bet_Type': ['OVER'],
        'Line': [24.5],
        'Odds': [-110],
        'Actual': [28.0],
        'Result': ['WIN'],
        'PnL': [909.09],
        'Stake': [1000.0],
        'Portfolio': ['Selected']
    })
    
    count = save_paper_trade_results_to_db(results_df, test_db)
    
    assert count == 1


def test_save_news(test_db):
    """Test saving news to database"""
    news_list = [
        {
            'player': 'Joel Embiid',
            'team': 'PHI',
            'status': 'OUT',
            'confidence': 'HIGH',
            'raw_text': 'Joel Embiid ruled out for tonight\'s game',
            'source': '@ShamsCharania'
        },
        {
            'player': 'James Harden',
            'team': 'LAC',
            'status': 'DOUBTFUL',
            'confidence': 'HIGH',
            'raw_text': 'James Harden doubtful with hamstring',
            'source': '@wojespn'
        }
    ]
    
    test_date = date(2025, 12, 1)
    count = save_news_to_db(news_list, test_date, test_db)
    
    assert count == 2


def test_calculate_total_pnl(test_db):
    """Test P&L calculation"""
    # Create sample paper trading results
    results_df = pd.DataFrame({
        'Date': [datetime(2025, 11, 1), datetime(2025, 11, 2), datetime(2025, 11, 3)],
        'Settlement_Date': [datetime(2025, 11, 1), datetime(2025, 11, 2), datetime(2025, 11, 3)],
        'Player': ['Player A', 'Player B', 'Player C'],
        'Team': ['TeamA', 'TeamB', 'TeamC'],
        'Market': ['player_points', 'player_rebounds', 'player_assists'],
        'Bet_Type': ['OVER', 'OVER', 'UNDER'],
        'Line': [20.5, 8.5, 5.5],
        'Odds': [-110, -110, -110],
        'Actual': [25.0, 6.0, 3.0],
        'Result': ['WIN', 'LOSS', 'WIN'],
        'PnL': [909.09, -1000.0, 909.09],
        'Stake': [1000.0, 1000.0, 1000.0],
        'Portfolio': ['Selected', 'Selected', 'Selected']
    })
    
    save_paper_trade_results_to_db(results_df, test_db)
    
    # Calculate P&L
    start = date(2025, 11, 1)
    end = date(2025, 11, 30)
    
    pnl_summary = calculate_total_pnl(start, end, portfolio='Selected', db_path=test_db)
    
    assert pnl_summary['num_bets'] == 3
    assert pnl_summary['wins'] == 2
    assert pnl_summary['losses'] == 1
    assert abs(pnl_summary['total_pnl'] - 818.18) < 0.01  # Account for floating point
    assert abs(pnl_summary['win_rate'] - 0.667) < 0.01


def test_empty_predictions(test_db):
    """Test handling of empty predictions"""
    empty_df = pd.DataFrame()
    
    test_date = date(2025, 12, 1)
    count = save_predictions_to_db(empty_df, test_date, test_db)
    
    assert count == 0
    
    # Retrieving should also return empty
    retrieved = get_predictions_for_date(test_date, test_db)
    assert len(retrieved) == 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
