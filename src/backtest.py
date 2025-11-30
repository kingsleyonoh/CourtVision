"""
Backtesting engine for CourtVision.
Validates trained models against historical odds data.
"""

import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from train_minutes import load_models as load_minutes_models, predict_minutes
from train_stats import load_stats_model, predict_stats, create_prediction_features
from features import build_training_features
import argparse
import os

class BacktestEngine:
    def __init__(self, db_path='data/courtvision.db'):
        self.db_path = db_path
        self.engine = create_engine(f'sqlite:///{db_path}')
        
        # Load models
        print("Loading models...")
        self.minutes_classifier, self.minutes_regressor = load_minutes_models()
        self.stats_model = load_stats_model()
        print("✓ Models loaded")
        
    def load_data(self):
        """Load features and odds data"""
        print("Loading features (this calculates rolling stats)...")
        self.features_df = build_training_features(self.db_path)
        
        print("Loading historical odds...")
        self.odds_df = pd.read_sql("SELECT * FROM odds_log", self.engine)
        # Ensure dates are datetime
        self.odds_df['Timestamp'] = pd.to_datetime(self.odds_df['Timestamp'])
        
        # We need to map odds to games. 
        # Odds have GameID. Features have GameID (in index or column?)
        # build_training_features returns df with GameID? 
        # Let's check features.py. It loads games_log which has GameID.
        # But build_training_features might drop it?
        # It returns df. df comes from games_log. So it should have GameID.
        
    def run_backtest(self, start_date='2023-10-24', end_date='2024-04-14', min_edge=1.5):
        """
        Run backtest for the specified period.
        """
        print(f"\n=== Running Backtest: {start_date} to {end_date} ===")
        
        # Filter features by date
        mask = (self.features_df['GameDate'] >= start_date) & (self.features_df['GameDate'] <= end_date)
        test_df = self.features_df[mask].copy()
        print(f"Testing on {len(test_df)} player-games")
        
        # 1. Predict Minutes
        print("Predicting minutes...")
        # Prepare X for minutes model
        # We need to match the columns expected by prepare_minutes_data
        # But we can just construct X directly if we know the columns
        # train_minutes.py: feature_cols = ['Minutes_Avg', 'Rest_Days', 'Is_Home', 'Opponent_Pace', 'USG_Avg', 'Games_Played']
        # + Role dummies
        
        # Let's use the same logic as training to be safe, but we need to extract it or replicate it.
        # Replicating for simplicity:
        min_cols = ['Minutes_Avg', 'Rest_Days', 'Is_Home', 'Opponent_Pace', 'USG_Avg', 'Games_Played']
        
        # One-hot encode Role
        role_dummies = pd.get_dummies(test_df['Role'], prefix='Role')
        # Ensure all role columns exist (Bench, Rotation, Star, Starter)
        for r in ['Bench', 'Rotation', 'Star', 'Starter']:
            if f'Role_{r}' not in role_dummies.columns:
                role_dummies[f'Role_{r}'] = 0
                
        X_minutes = pd.concat([test_df[min_cols], role_dummies], axis=1)
        
        # Ensure numeric
        X_minutes = X_minutes.fillna(0)
        for col in X_minutes.columns:
            if X_minutes[col].dtype == 'bool':
                X_minutes[col] = X_minutes[col].astype(int)
        
        # Predict
        pred_minutes, play_probs = predict_minutes(X_minutes.values, self.minutes_classifier, self.minutes_regressor)
        test_df['Predicted_Minutes'] = pred_minutes
        test_df['Play_Prob'] = play_probs
        
        # 2. Predict Stats
        print("Predicting stats...")
        # Prepare X for stats model
        # train_stats.py: feature_cols = ['Minutes', 'Opponent_Pace', 'Is_Home', 'Rest_Days', 'USG_Avg']
        # + Position dummies
        
        stats_cols = ['Predicted_Minutes', 'Opponent_Pace', 'Is_Home', 'Rest_Days', 'USG_Avg']
        
        # One-hot encode Position
        pos_dummies = pd.get_dummies(test_df['Position'], prefix='Pos')
        # Ensure all pos columns exist
        for p in ['Guard', 'Wing', 'Big']:
            if f'Pos_{p}' not in pos_dummies.columns:
                pos_dummies[f'Pos_{p}'] = 0
                
        X_stats = pd.concat([test_df[stats_cols].rename(columns={'Predicted_Minutes': 'Minutes'}), pos_dummies], axis=1)
        X_stats = X_stats.fillna(0)
        
        # Predict
        pred_stats = predict_stats(X_stats.values, self.stats_model)
        test_df['Pred_PTS'] = pred_stats['PTS_Pred'].values
        test_df['Pred_REB'] = pred_stats['REB_Pred'].values
        test_df['Pred_AST'] = pred_stats['AST_Pred'].values
        
        # 3. Compare with Odds
        print("Matching with historical odds...")
        
        # We need to match (GameID, PlayerName)
        # Odds table has GameID, PlayerName, Market, Line, Odds
        
        # Filter odds to relevant dates
        odds_mask = (self.odds_df['Timestamp'] >= start_date) & (self.odds_df['Timestamp'] <= end_date)
        relevant_odds = self.odds_df[odds_mask].copy()
        
        # We only care about the latest odds before game start?
        # For simplicity, let's take the last available odds for each player/market/game
        # assuming the timestamp is roughly correct.
        # Actually, odds_log might have multiple entries. We want the closing line or close to it.
        # Let's take the last entry per (GameID, PlayerName, Market).
        
        closing_odds = relevant_odds.sort_values('Timestamp').groupby(['GameID', 'PlayerName', 'Market']).last().reset_index()
        
        # Merge predictions with odds
        # Note: PlayerName spelling must match. We fixed overrides so hopefully it's good.
        
        # Melt predictions to match odds structure
        pred_melted = test_df.melt(
            id_vars=['GameID', 'PlayerName', 'GameDate', 'PTS', 'REB', 'AST'], # Actuals
            value_vars=['Pred_PTS', 'Pred_REB', 'Pred_AST'],
            var_name='Market_Pred',
            value_name='Prediction'
        )
        
        # Map Market_Pred to Market
        market_map = {
            'Pred_PTS': 'player_points',
            'Pred_REB': 'player_rebounds',
            'Pred_AST': 'player_assists'
        }
        pred_melted['Market'] = pred_melted['Market_Pred'].map(market_map)
        
        # Create Date column for merging
        # Predictions have GameDate
        pred_melted['Date'] = pd.to_datetime(pred_melted['GameDate']).dt.date
        
        # Odds have Timestamp
        closing_odds['Date'] = pd.to_datetime(closing_odds['Timestamp']).dt.date
        
        # Merge
        print(f"Predictions shape: {pred_melted.shape}")
        print(f"Odds shape: {closing_odds.shape}")
        
        # Debug sample
        print("Sample Predictions:")
        print(pred_melted[['Date', 'PlayerName', 'Market', 'Prediction']].head())
        print("Sample Odds:")
        print(closing_odds[['Date', 'PlayerName', 'Market', 'Line', 'Odds']].head())
        
        merged = pd.merge(
            pred_melted,
            closing_odds,
            on=['Date', 'PlayerName', 'Market'],
            how='inner'
        )
        print(f"Merged shape: {merged.shape}")
        
        # 4. Simulate Betting
        print("Simulating bets...")
        
        bets = []
        for _, row in merged.iterrows():
            prediction = row['Prediction']
            line = row['Line']
            odds = row['Odds']
            actual = 0
            
            if row['Market'] == 'player_points':
                actual = row['PTS']
            elif row['Market'] == 'player_rebounds':
                actual = row['REB']
            elif row['Market'] == 'player_assists':
                actual = row['AST']
                
            # Calculate Edge
            # Simple edge: Prediction - Line
            diff = prediction - line
            
            # Bet Logic
            bet_type = None
            if diff > min_edge:
                bet_type = 'OVER'
            elif diff < -min_edge:
                bet_type = 'UNDER'
                
            if bet_type:
                # Check outcome
                win = False
                if bet_type == 'OVER':
                    win = actual > line
                else:
                    win = actual < line
                    
                # PnL
                stake = 100
                pnl = 0
                if win:
                    if odds > 0:
                        pnl = stake * (odds / 100)
                    else:
                        pnl = stake * (100 / abs(odds))
                else:
                    pnl = -stake
                    
                bets.append({
                    'Date': row['GameDate'], # From features
                    'Player': row['PlayerName'],
                    'Market': row['Market'],
                    'Line': line,
                    'Prediction': prediction,
                    'Bet': bet_type,
                    'Odds': odds,
                    'Result': 'WIN' if win else 'LOSS',
                    'PnL': pnl,
                    'Actual': actual
                })
                
        results_df = pd.DataFrame(bets)
        
        if len(results_df) > 0:
            self.print_summary(results_df)
        else:
            print("No bets placed.")
            
        return results_df

    def print_summary(self, df):
        print("\n=== Backtest Results ===")
        total_bets = len(df)
        wins = len(df[df['Result'] == 'WIN'])
        win_rate = (wins / total_bets) * 100
        total_pnl = df['PnL'].sum()
        roi = (total_pnl / (total_bets * 100)) * 100
        
        print(f"Total Bets: {total_bets}")
        print(f"Win Rate: {win_rate:.2f}%")
        print(f"Total PnL: ${total_pnl:.2f}")
        print(f"ROI: {roi:.2f}%")
        
        print("\nBy Market:")
        for market in df['Market'].unique():
            m_df = df[df['Market'] == market]
            m_roi = (m_df['PnL'].sum() / (len(m_df) * 100)) * 100
            print(f"  {market}: {len(m_df)} bets, ROI: {m_roi:.2f}%")

if __name__ == '__main__':
    engine = BacktestEngine()
    engine.load_data()
    engine.run_backtest()
