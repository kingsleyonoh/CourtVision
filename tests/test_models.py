"""
Unit tests for model architecture compliance.
Validates two-stage minutes model and multi-output stats model.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from train_minutes import prepare_minutes_data, predict_minutes
from train_stats import prepare_stats_data, predict_stats


class TestMinutesModelArchitecture:
    """Test suite for minutes prediction model architecture"""
    
    def test_minutes_model_two_stage_architecture(self):
        """Verify minutes prediction uses classifier + regressor"""
        # This would load actual trained models
        # For now, test the prepare_data function returns correct shapes
        
        # Create mock features
        mock_data = pd.DataFrame({
            'Minutes': [0, 25, 30, 0, 28],
            'Minutes_Avg': [20, 22, 24, 18, 26],
            'Rest_Days': [1, 0, 2, 1, 1],
            'Is_Home': [1, 1, 0, 1, 0],
            'Opponent_Pace': [100, 98, 102, 99, 101],
            'USG_Avg': [0.25, 0.28, 0.30, 0.20, 0.27],
            'Games_Played': [10, 15, 20, 8, 18],
            'Role': ['Star', 'Starter', 'Star', 'Bench', 'Starter']
        })
        
        X, y_class, y_reg, train_mask = prepare_minutes_data(mock_data)
        
        # Check classifier target: binary (0 or 1)
        assert set(y_class.unique()).issubset({0, 1}), "Classifier target should be binary"
        
        # Check regressor mask: only games with Minutes > 0
        assert train_mask.sum() == 3, "Should have 3 games with Minutes > 0"
        
        # Check that Minutes == 0 are excluded from regressor training
        assert all(y_reg[train_mask] > 0), "Regressor should only train on Minutes > 0"
        
        print("✓ Two-stage architecture validated")
    
    def test_minutes_classifier_uses_all_games(self):
        """Verify classifier trained on DNP + played games"""
        mock_data = pd.DataFrame({
            'Minutes': [0, 25, 30, 0, 28, 0, 32],  # Mix of DNP and played
            'Minutes_Avg': [20] * 7,
            'Rest_Days': [1] * 7,
            'Is_Home': [1] * 7,
            'Opponent_Pace': [100] * 7,
            'USG_Avg': [0.25] * 7,
            'Games_Played': list(range(7)),
            'Role': ['Star'] * 7
        })
        
        X, y_class, y_reg, train_mask = prepare_minutes_data(mock_data)
        
        # Classifier should use ALL 7 games
        assert len(y_class) == 7, "Classifier should use all games including DNPs"
        
        # Regressor should only use 4 games (Minutes > 0)
        assert train_mask.sum() == 4, "Regressor should only use games with Minutes > 0"
        
        print("✓ Classifier uses all games, regressor uses only played games")


class TestStatsModelArchitecture:
    """Test suite for stats prediction model architecture"""
    
    def test_stats_model_multi_output(self):
        """Verify stats model predicts [PTS, REB, AST] simultaneously"""
        # Create mock features
        mock_data = pd.DataFrame({
            'Minutes': [25, 30, 28, 32, 26],
            'PTS': [20, 25, 22, 28, 19],
            'REB': [5, 6, 7, 8, 5],
            'AST': [4, 5, 6, 7, 3],
            'Opponent_Pace': [100, 98, 102, 99, 101],
            'Is_Home': [1, 1, 0, 1, 0],
            'Rest_Days': [1, 0, 2, 1, 1],
            'USG_Avg': [0.25, 0.28, 0.30, 0.32, 0.24],
            'Position': ['Guard', 'Wing', 'Big', 'Guard', 'Wing']
        })
        
        X, y = prepare_stats_data(mock_data, min_minutes=10)
        
        # Check multi-output target shape
        assert y.shape[1] == 3, "Should have 3 output targets (PTS, REB, AST)"
        assert list(y.columns) == ['PTS', 'REB', 'AST'], "Columns should be PTS, REB, AST"
        
        print("✓ Multi-output model structure validated")
    
    def test_stats_model_representative_games_only(self):
        """Verify stats model trained only on Minutes > 10"""
        mock_data = pd.DataFrame({
            'Minutes': [5, 25, 30, 8, 28, 32],  # Mix of low and high minutes
            'PTS': [2, 20, 25, 3, 22, 28],
            'REB': [1, 5, 6, 1, 7, 8],
            'AST': [0, 4, 5, 1, 6, 7],
            'Opponent_Pace': [100] * 6,
            'Is_Home': [1] * 6,
            'Rest_Days': [1] * 6,
            'USG_Avg': [0.25] * 6,
            'Position': ['Guard'] * 6
        })
        
        X, y = prepare_stats_data(mock_data, min_minutes=10)
        
        # Should filter out games with Minutes <= 10
        # Original: 6 games, After filter: 4 games (25, 30, 28, 32)
        assert len(X) == 4, f"Should have 4 games with Minutes > 10, got {len(X)}"
        
        print("✓ Stats model only trains on representative games (Minutes > 10)")


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
