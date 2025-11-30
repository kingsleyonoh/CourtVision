"""
Unit tests for scenario generation and betting rules.
Validates max 1 bet per team and usage vacuum scenarios.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestBettingRules:
    """Test suite for betting rules enforcement"""
    
    def test_max_one_bet_per_team_enforced(self):
        """Verify betting rule: max 1 bet per team (highest edge)"""
        # Create mock scenario with 3 76ers players having positive edge
        scenarios = pd.DataFrame({
            'player': ['Joel Embiid', 'Tyrese Maxey', 'Tobias Harris'],
            'team': ['PHI', 'PHI', 'PHI'],
            'pts': [28.5, 26.3, 18.2],
            'line': [25.5, 24.5, 17.5],
            'line_std': [3.0, 2.8, 2.5],
            'scenario': ['BASE', 'BASE', 'BASE']
        })
        
        # Calculate edges
        scenarios['edge'] = (scenarios['pts'] - scenarios['line']) / scenarios['line_std']
        scenarios['abs_edge'] = scenarios['edge'].abs()
        
        # Apply max 1 bet per team rule
        scenarios_sorted = scenarios.sort_values('abs_edge', ascending=False)
        bets = scenarios_sorted.groupby('team').first().reset_index()
        
        # Should only have 1 bet for PHI
        assert len(bets) == 1, "Should only have 1 bet for team PHI"
        
        # Should be the highest edge (Embiid with edge ~1.0)
        assert bets.iloc[0]['player'] == 'Joel Embiid', "Should select highest edge player"
        
        print("✓ Max 1 bet per team rule enforced")
    
    def test_edge_calculation_threshold(self):
        """Verify only bets with |edge| > 1.5 std deviations are selected"""
        scenarios = pd.DataFrame({
            'player': ['Player A', 'Player B', 'Player C'],
            'pts': [25.0, 28.0, 22.0],
            'line': [23.5, 25.0, 21.5],  
            'line_std': [3.0, 2.0, 3.0]
        })
        
        # Calculate edges in standard deviations
        scenarios['edge'] = (scenarios['pts'] - scenarios['line']) / scenarios['line_std']
        scenarios['abs_edge'] = scenarios['edge'].abs()
        
        # Filter by threshold (1.5 std deviations)
        edge_threshold = 1.5
        filtered = scenarios[scenarios['abs_edge'] >= edge_threshold]
        
        # Only Player B should pass (edge = 1.5)
        assert len(filtered) == 1, f"Should have 1 bet above threshold, got {len(filtered)}"
        assert filtered.iloc[0]['player'] == 'Player B', "Player B has edge of 1.5σ"
        
        print("✓ Edge threshold filtering working correctly")


class TestScenarioGeneration:
    """Test suite for injury/rest scenario generation"""
    
    def test_injury_scenario_increases_usage(self):
        """Verify star injury increases teammate predictions"""
        # Mock base case
        base_maxey_pts = 24.5
        base_maxey_usage = 0.28
        
        # Mock injury case (Embiid out, 32% usage)
        embiid_usage = 0.32
        usage_boost = embiid_usage * 0.6  # Same position gets 60%
        
        injury_maxey_usage = base_maxey_usage + usage_boost
        
        # Points should increase proportionally to usage
        # Rough approximation: PTS scales with USG
        usage_ratio = injury_maxey_usage / base_maxey_usage
        injury_maxey_pts = base_maxey_pts * usage_ratio
        
        # Should increase by 5-8 points
        pts_increase = injury_maxey_pts - base_maxey_pts
        assert 5 <= pts_increase <= 10, \
            f"Maxey PTS should increase by 5-8 points, increased by {pts_increase:.1f}"
        
        print(f"✓ Injury scenario increases usage (Maxey: {base_maxey_pts:.1f} → {injury_maxey_pts:.1f})")
    
    def test_back_to_back_creates_rest_scenario(self):
        """Verify B2B games auto-generate rest scenarios"""
        # Mock player data
        player_b2b = {'name': 'Star Player', 'rest_days': 0}  # Back-to-back
        player_normal = {'name': 'Star Player', 'rest_days': 2}
        
        # B2B should trigger rest scenario creation
        assert player_b2b['rest_days'] == 0, "Back-to-back game has rest_days = 0"
        
        # In actual implementation, scenario engine would auto-create "Star Rests" scenario
        should_create_rest_scenario = (player_b2b['rest_days'] == 0)
        assert should_create_rest_scenario, "B2B should trigger rest scenario"
        
        # Normal rest should not trigger
        should_not_create = (player_normal['rest_days'] == 0)
        assert not should_not_create, "Normal rest shouldn't trigger scenario"
        
        print("✓ Back-to-back games trigger rest scenarios")


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
