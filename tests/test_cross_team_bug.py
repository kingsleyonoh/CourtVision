"""
Unit test to reproduce and fix the cross-team scenario bug.
Bug: De'Aaron Fox (SAC) creating scenarios for Jeremy Sochan (SAS).
"""

import sys
sys.path.append('src')

from generate_scenarios import ScenarioEngine

def test_no_cross_team_scenarios():
    """
    Test that injury scenarios only affect players on the same team.
    
    Bug reproduction:
    - De'Aaron Fox plays for Sacramento Kings (SAC)
    - Jeremy Sochan plays for San Antonio Spurs (SAS)
    - Currently seeing "Jeremy Sochan - De'Aaron Fox_OUT" scenario
    - This should NOT exist (different teams)
    """
    print("\n=== Testing Cross-Team Scenario Bug ===\n")
    
    # Initialize engine
    engine = ScenarioEngine()
    
    # Simulate SAS roster (simplified)
    sas_roster = [
        {'name': 'Jeremy Sochan', 'avg_minutes': 30.0, 'usg_avg': 18.0, 'role': 'Starter'},
        {'name': 'Devin Vassell', 'avg_minutes': 32.0, 'usg_avg': 22.0, 'role': 'Star'},
    ]
    
    # Generate injury scenario: Devin Vassell OUT
    print("Generating scenario: IF Devin Vassell (SAS) OUT")
    injury_preds = engine.generate_injury_scenario(sas_roster, 'Devin Vassell')
    
    if not injury_preds.empty:
        print(f"\n✓ Generated {len(injury_preds)} predictions")
        print(f"Scenario column values: {injury_preds['scenario'].unique()}")
        
        # TEST 1: Scenario name should match the injured player
        scenarios = injury_preds['scenario'].unique()
        expected_scenario = 'Devin Vassell_OUT'
        
        if expected_scenario in scenarios:
            print(f"✓ TEST PASS: Scenario name correct ({expected_scenario})")
        else:
            print(f"✗ TEST FAIL: Expected '{expected_scenario}', got {scenarios}")
            return False
        
        # TEST 2: No player from a different team should appear in scenario
        predicted_players = injury_preds['player'].unique()
        print(f"\nPredicted players: {predicted_players}")
        
        # Check for cross-team contamination
        sas_player_names = [p['name'] for p in sas_roster]
        for player in predicted_players:
            if player not in sas_player_names:
                print(f"✗ TEST FAIL: {player} not in SAS roster - cross-team contamination!")
                return False
        
        print(f"✓ TEST PASS: All predicted players are from SAS roster")
        
    else:
        print("✗ TEST FAIL: No predictions generated")
        return False
    
    return True


def test_actual_bug_reproduction():
    """
    Reproduce the actual bug from the CSV:
    Jeremy Sochan (SAS) with scenario "De'Aaron Fox_OUT"
    """
    print("\n=== Reproducing Actual Bug ===\n")
    
    import pandas as pd
    
    # Load the actual predictions
    try:
        df = pd.read_csv('data/predictions_2025-11-30.csv')
        
        # Find Sochan with Fox scenario
        bug_rows = df[
            (df['player'].str.contains('Sochan', case=False, na=False)) & 
            (df['scenario'].str.contains('Fox', case=False, na=False))
        ]
        
        if len(bug_rows) > 0:
            print("✗ BUG CONFIRMED: Found cross-team scenario")
            print(bug_rows[['player', 'Team', 'scenario']].to_string(index=False))
            return False
        else:
            print("✓ BUG FIXED: No cross-team scenarios found")
            return True
            
    except FileNotFoundError:
        print("⚠️  CSV not found, skipping actual bug check")
        return None


if __name__ == '__main__':
    print("="*60)
    print("Cross-Team Scenario Bug Tests")
    print("="*60)
    
    # Test 1: Unit test
    test1_pass = test_no_cross_team_scenarios()
    
    # Test 2: Check actual data
    test2_pass = test_actual_bug_reproduction()
    
    print("\n" + "="*60)
    if test1_pass and test2_pass:
        print("✓ ALL TESTS PASSED")
    else:
        print("✗ TESTS FAILED - Bug still present")
    print("="*60)
