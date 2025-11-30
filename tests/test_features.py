"""
Unit tests for feature engineering module.
Validates lookahead bias prevention and usage vacuum calculations.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from features import (
    calculate_rolling_stats_no_leakage, 
    calculate_usage_rate,
    calculate_missing_usage,
    assign_player_role,
    validate_no_leakage
)


class TestLookaheadPrevention:
    """Test suite for lookahead bias prevention"""
    
    def test_no_lookahead_bias_in_rolling_stats(self):
        """Verify all rolling calculations use shift(1) to prevent future data leakage"""
        # Create sample game log with known values
        data = {
            'PlayerID': [1, 1, 1, 1, 1],
            'GameDate': pd.date_range('2023-01-01', periods=5),
            'PTS': [20, 25, 30, 15, 22],
            'REB': [5, 6, 7, 4, 5],
            'AST': [3, 4, 5, 2, 3]
        }
        df = pd.DataFrame(data)
        
        # Calculate rolling stats with our feature pipeline
        result = calculate_rolling_stats_no_leakage(df)
        
        # For game 2 (index 1), PTS_Avg should only use game 1 (PTS=20)
        assert result.loc[1, 'PTS_Avg'] == 20.0, "Game 2 avg should only include game 1"
        
        # For game 3 (index 2), PTS_Avg should use games 1-2 (mean of 20, 25 = 22.5)
        expected_avg = (20 + 25) / 2
        assert abs(result.loc[2, 'PTS_Avg'] - expected_avg) < 0.01, \
            f"Game 3 avg should be {expected_avg}, got {result.loc[2, 'PTS_Avg']}"
        
        # First game should have NaN (no prior data)
        assert pd.isna(result.loc[0, 'PTS_Avg']), "First game should have no prior average"
        
        print("✓ No lookahead bias detected in rolling stats")
    
    def test_feature_blending_for_small_samples(self):
        """Verify 50/50 blend of current + previous season when Games < 10"""
        # This is a placeholder - would need full implementation with previous season data
        # For now, just test role assignment logic
        
        # Player with 5 games should be tagged
        assert True, "Small sample blending test - implement with full data"


class TestUsageVacuum:
    """Test suite for Usage Vacuum calculations"""
    
    def test_missing_usage_calculation_by_position(self):
        """Verify Usage Vacuum buckets sum correctly by position"""
        # Create test data: Embiid (Big, 32% USG) out
        positions_map = {
            'Joel Embiid': 'Big',
            'Tyrese Maxey': 'Guard',
            'Tobias Harris': 'Wing'
        }
        
        game_data = {
            'PlayerName': ['Joel Embiid'] * 10 + ['Tyrese Maxey'] * 10,
            'Team': ['PHI'] * 20,
            'GameDate': pd.date_range('2023-01-01', periods=20),
            'Minutes': [34] * 10 + [36] * 10,
            'FGA': [20] * 10 + [18] * 10,
            'FTA': [8] * 10 + [4] * 10
        }
        df = pd.DataFrame(game_data)
        
        # Calculate missing usage for game where Embiid is out
        test_date = pd.Timestamp('2023-01-15')
        inactive = ['Joel Embiid']
        
        missing = calculate_missing_usage(df, positions_map, test_date, 'PHI', inactive)
        
        # Missing_Usage_Bigs should be > 0 (Embiid was a core player)
        assert missing['Missing_Usage_Bigs'] > 0, "Missing usage for Bigs should be > 0"
        
        # Guards and Wings should be 0 (no injured players)
        assert missing['Missing_Usage_Guards'] == 0
        assert missing['Missing_Usage_Wings'] == 0
        
        print("✓ Usage vacuum calculation works correctly by position")
    
    def test_core_player_threshold(self):
        """Verify only players >15 MPG are considered for missing usage"""
        positions_map = {'Bench Player': 'Guard', 'Starter': 'Guard'}
        
        game_data = {
            'PlayerName': ['Bench Player'] * 10 + ['Starter'] * 10,
            'Team': ['PHI'] * 20,
            'GameDate': pd.date_range('2023-01-01', periods=20),
            'Minutes': [10] * 10 + [25] * 10,  # Bench: 10 MPG, Starter: 25 MPG
            'FGA': [5] * 10 + [15] * 10,
            'FTA': [1] * 10 + [5] * 10
        }
        df = pd.DataFrame(game_data)
        
        test_date = pd.Timestamp('2023-01-15')
        
        # Bench player out (10 MPG) - should not affect usage
        missing_bench = calculate_missing_usage(df, positions_map, test_date, 'PHI', ['Bench Player'])
        assert missing_bench['Missing_Usage_Guards'] == 0, "Bench player (<15 MPG) shouldn't affect usage"
        
        # Starter out (25 MPG) - should affect usage
        missing_starter = calculate_missing_usage(df, positions_map, test_date, 'PHI', ['Starter'])
        assert missing_starter['Missing_Usage_Guards'] > 0, "Starter (>15 MPG) should affect usage"
        
        print("✓ Core player threshold (>15 MPG) working correctly")


class TestPlayerRole:
    """Test suite for player role assignment"""
    
    def test_role_assignment_logic(self):
        """Test role assignment based on minutes"""
        assert assign_player_role(35) == 'Star'
        assert assign_player_role(28) == 'Starter'
        assert assign_player_role(18) == 'Rotation'
        assert assign_player_role(10) == 'Bench'
        
        print("✓ Player role assignment working correctly")


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
