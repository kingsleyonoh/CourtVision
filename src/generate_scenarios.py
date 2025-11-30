"""
Generate player prop scenarios for betting.
Predicts base case + injury/rest scenarios for limit orders.
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime
from train_minutes import load_models as load_minutes_models, predict_minutes
from train_stats import load_stats_model, predict_stats, create_prediction_features
from features import load_player_positions, calculate_missing_usage


class ScenarioEngine:
    """Engine for generating prop bet scenarios"""
    
    def __init__(self, db_path='data/courtvision.db'):
        """Initialize with trained models"""
        self.db_path = db_path
        
        # Load models
        print("Loading models...")
        self.minutes_classifier, self.minutes_regressor = load_minutes_models()
        self.stats_model = load_stats_model()
        self.positions_map = load_player_positions()
        
        print("✓ Models loaded")
    
    def prepare_player_features(self, player_data):
        """
        Prepare feature vector for a player.
        
        Args:
            player_data: Dict with player info
            
        Returns:
            pd.DataFrame: Feature vector
        """
        # Extract features
        features = {
            'Minutes_Avg': player_data.get('avg_minutes', 25),
            'Rest_Days': player_data.get('rest_days', 1),
            'Is_Home': player_data.get('is_home', 1),
            'Opponent_Pace': player_data.get('opponent_pace', 100.0),
            'USG_Avg': player_data.get('usg_avg', 0.2),
            'Games_Played': player_data.get('games_played', 50)
        }
        
        # Add role dummies
        role = player_data.get('role', 'Starter')
        for r in ['Star', 'Starter', 'Rotation', 'Bench']:
            features[f'Role_{r}'] = 1 if r == role else 0
        
        return pd.DataFrame([features])
    
    def predict_player_performance(self, player_data):
        """
        Predict full performance for a player.
        
        Args:
            player_data: Dict with player info
            
        Returns:
            dict: {minutes, pts, reb, ast, play_probability}
        """
        # Predict minutes
        X_minutes = self.prepare_player_features(player_data)
        minutes_pred, play_prob = predict_minutes(
            X_minutes, 
            self.minutes_classifier, 
            self.minutes_regressor
        )
        
        # Predict stats
        position = self.positions_map.get(player_data['name'], 'Wing')
        X_stats = create_prediction_features(
            projected_minutes=minutes_pred[0],
            opponent_pace=player_data.get('opponent_pace', 100.0),
            is_home=player_data.get('is_home', 1),
            rest_days=player_data.get('rest_days', 1),
            usg_avg=player_data.get('usg_avg', 0.2),
            position=position
        )
        
        stats_pred = predict_stats(X_stats, self.stats_model)
        
        return {
            'minutes': minutes_pred[0],
            'play_probability': play_prob[0],
            'pts': stats_pred['PTS_Pred'].iloc[0],
            'reb': stats_pred['REB_Pred'].iloc[0],
            'ast': stats_pred['AST_Pred'].iloc[0]
        }
    
    def generate_base_scenario(self, roster):
        """
        Generate base case predictions (no injuries).
        
        Args:
            roster: List of player data dicts
            
        Returns:
            pd.DataFrame: Predictions for all players
        """
        predictions = []
        
        for player in roster:
            pred = self.predict_player_performance(player)
            pred['player'] = player['name']
            pred['scenario'] = 'BASE'
            predictions.append(pred)
        
        return pd.DataFrame(predictions)
    
    def generate_injury_scenario(self, roster, injured_player_name):
        """
        Generate scenario where a star player is injured.
        
        Args:
            roster: List of player data dicts
            injured_player_name: Name of injured player
            
        Returns:
            pd.DataFrame: Predictions with usage vacuum applied
        """
        # Find injured player
        injured_player = next((p for p in roster if p['name'] == injured_player_name), None)
        if not injured_player:
            return pd.DataFrame()
        
        # Calculate missing usage
        injured_position = self.positions_map.get(injured_player_name, 'Wing')
        missing_usage = injured_player.get('usg_avg', 0.25)
        
        predictions = []
        
        for player in roster:
            if player['name'] == injured_player_name:
                # Injured player doesn't play
                continue
            
            # Adjust usage for teammates in same position
            player_position = self.positions_map.get(player['name'], 'Wing')
            
            # Distribute missing usage proportionally
            usage_boost = 0
            if player_position == injured_position:
                # Same position gets 60% of missing usage
                usage_boost = missing_usage * 0.6
            else:
                # Other positions split remaining 40%
                usage_boost = missing_usage * 0.2
            
            # Create adjusted player data
            adjusted_player = player.copy()
            adjusted_player['usg_avg'] = player.get('usg_avg', 0.2) + usage_boost
            
            # Predict with boosted usage
            pred = self.predict_player_performance(adjusted_player)
            pred['player'] = player['name']
            pred['scenario'] = f'{injured_player_name}_OUT'
            pred['usage_boost'] = usage_boost
            predictions.append(pred)
        
        return pd.DataFrame(predictions)
    
    def generate_all_scenarios(self, roster, star_players=None):
        """
        Generate all scenarios: base + each star injury.
        
        Args:
            roster: List of player data dicts
            star_players: List of star player names (generates injury scenarios)
            
        Returns:
            pd.DataFrame: All scenario predictions
        """
        all_scenarios = []
        
        # Base case
        base = self.generate_base_scenario(roster)
        all_scenarios.append(base)
        
        # Injury scenarios
        if star_players:
            for star in star_players:
                injury_scenario = self.generate_injury_scenario(roster, star)
                if len(injury_scenario) > 0:
                    all_scenarios.append(injury_scenario)
        
        return pd.concat(all_scenarios, ignore_index=True)
    
    def apply_betting_rules(self, scenarios_df, odds_df, edge_threshold=1.5):
        """
        Apply betting rules and generate limit orders.
        
        Args:
            scenarios_df: All scenario predictions
            odds_df: Current odds lines
            edge_threshold: Minimum edge in standard deviations
            
        Returns:
            pd.DataFrame: Limit orders (max 1 per team)
        """
        # Merge predictions with odds
        merged = scenarios_df.merge(
            odds_df,
            on='player',
            how='inner'
        )
        
        # Calculate edge
        merged['edge'] = (merged['pts'] - merged['line']) / merged['line_std']
        
        # Filter by edge threshold
        bets = merged[abs(merged['edge']) >= edge_threshold].copy()
        
        # Determine bet type
        bets['bet_type'] = bets['edge'].apply(lambda x: 'OVER' if x > 0 else 'UNDER')
        
        # Sort by absolute edge
        bets['abs_edge'] = bets['edge'].abs()
        bets = bets.sort_values('abs_edge', ascending=False)
        
        # Apply max 1 bet per team
        bets = bets.groupby('team').first().reset_index()
        
        return bets[['player', 'team', 'pts', 'line', 'edge', 'bet_type', 'scenario']]


def export_limit_orders(bets_df, output_path='data/limit_orders.csv'):
    """Export limit orders to CSV"""
    bets_df.to_csv(output_path, index=False)
    print(f"✓ Exported {len(bets_df)} limit orders to {output_path}")


if __name__ == '__main__':
    # Example usage
    print("=== Scenario Generation Example ===\n")
    
    # Mock roster data
    roster = [
        {'name': 'Joel Embiid', 'avg_minutes': 34, 'usg_avg': 0.32, 'role': 'Star', 
         'rest_days': 1, 'is_home': 1, 'opponent_pace': 98.5, 'games_played': 50},
        {'name': 'Tyrese Maxey', 'avg_minutes': 36, 'usg_avg': 0.28, 'role': 'Star', 
         'rest_days': 1, 'is_home': 1, 'opponent_pace': 98.5, 'games_played': 65},
        {'name': 'Tobias Harris', 'avg_minutes': 32, 'usg_avg': 0.20, 'role': 'Starter', 
         'rest_days': 1, 'is_home': 1, 'opponent_pace': 98.5, 'games_played': 60}
    ]
    
    # Initialize engine
    engine = ScenarioEngine()
    
    # Generate all scenarios
    scenarios = engine.generate_all_scenarios(
        roster, 
        star_players=['Joel Embiid']
    )
    
    print("\nGenerated scenarios:")
    print(scenarios[['player', 'scenario', 'minutes', 'pts', 'reb', 'ast']])
    
    print("\n✓ Scenario generation complete!")
