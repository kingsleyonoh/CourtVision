"""
Backtesting engine for CourtVision ("The Time Machine").
Validates predictions against historical data with execution friction.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy import create_engine
from generate_scenarios import ScenarioEngine
from setup import BacktestLogs, init_database
import argparse


class BacktestEngine:
    """Backtesting engine with execution friction simulation"""
    
    def __init__(self, db_path='data/courtvision.db', slippage_range=(0.5, 1.0)):
        """
        Initialize backtest engine.
        
        Args:
            db_path: Path to SQLite database
            slippage_range: Range of slippage to apply against us
        """
        self.db_path = db_path
        self.slippage_range = slippage_range
        self.engine = create_engine(f'sqlite:///{db_path}')
        self.scenario_engine = ScenarioEngine(db_path)
        
    def get_historical_games(self, start_date, end_date):
        """
        Fetch historical games for backtest period.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            
        Returns:
            pd.DataFrame: Games in the date range
        """
        query = f"""
        SELECT * FROM games_log
        WHERE GameDate BETWEEN '{start_date}' AND '{end_date}'
        ORDER BY GameDate
        """
        
        return pd.read_sql(query, self.engine)
    
    def simulate_betting(self, date, predictions_df, actual_df):
        """
        Simulate betting for a single day.
        
        Args:
            date: Game date
            predictions_df: Predicted stats
            actual_df: Actual game results
            
        Returns:
            list: Bet records
        """
        bet_records = []
        
        # Merge predictions with actuals
        merged = predictions_df.merge(
            actual_df[['PlayerName', 'PTS', 'REB', 'AST']],
            left_on='player',
            right_on='PlayerName',
            how='inner'
        )
        
        for _, row in merged.iterrows():
            # For simplicity, simulate PTS prop betting
            predicted_pts = row['pts']
            actual_pts = row['PTS']
            
            # Mock odds line (use prediction with small random variation)
            market_line = predicted_pts + np.random.normal(0, 2)
            
            # Determine if we have edge
            edge = predicted_pts - market_line
            
            if abs(edge) >= 3.0:  # Threshold for placing bet
                # Apply slippage against us
                slippage = np.random.uniform(*self.slippage_range)
                
                if edge > 0:
                    # We bet OVER
                    bet_type = 'OVER'
                    effective_line = market_line + slippage
                    win = actual_pts > effective_line
                else:
                    # We bet UNDER
                    bet_type = 'UNDER'
                    effective_line = market_line - slippage
                    win = actual_pts < effective_line
                
                # Calculate P&L (assume -110 odds)
                odds = -110
                stake = 100
                
                if win:
                    pnl = stake * (100 / abs(odds))  # Win $90.91 on $100 bet
                    result = 'WIN'
                else:
                    pnl = -stake  # Lose $100
                    result = 'LOSS'
                
                bet_records.append({
                    'Date': date,
                    'Player': row['player'],
                    'Market': 'player_points',
                    'Scenario': row.get('scenario', 'BASE'),
                    'Bet_Line': effective_line,
                    'Bet_Type': bet_type,
                    'Odds': odds,
                    'Realized_Line': actual_pts,
                    'Result': result,
                    'PnL': pnl,
                    'Edge': edge,
                    'CLV_Beat': None  # Would need closing line data
                })
        
        return bet_records
    
    def run_backtest(self, start_date, end_date, max_bets_per_team=1):
        """
        Run full backtest simulation.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            max_bets_per_team: Maximum bets per team per day
            
        Returns:
            pd.DataFrame: All bet results
        """
        print(f"\n=== Backtesting: {start_date} to {end_date} ===\n")
        
        # Get historical games
        games_df = self.get_historical_games(start_date, end_date)
        print(f"Loaded {len(games_df)} historical games")
        
        # Get unique dates
        games_df['GameDate'] = pd.to_datetime(games_df['GameDate'])
        dates = sorted(games_df['GameDate'].dt.date.unique())
        
        all_bets = []
        
        for date in dates:
            print(f"\nProcessing {date}...")
            
            # Get games for this date
            day_games = games_df[games_df['GameDate'].dt.date == date]
            
            # Build roster data for predictions
            # (In real implementation, would use data only before this date)
            roster = []
            for _, player in day_games.iterrows():
                roster.append({
                    'name': player['PlayerName'],
                    'avg_minutes': player.get('Minutes', 25),
                    'usg_avg': 0.25,  # Placeholder
                    'role': 'Starter',
                    'rest_days': player.get('Rest_Days', 1),
                    'is_home': player.get('Is_Home', 1),
                    'opponent_pace': 100.0,
                    'games_played': 50
                })
            
            # Generate scenarios
            try:
                scenarios_df = self.scenario_engine.generate_base_scenario(roster)
                
                # Simulate betting
                bets = self.simulate_betting(date, scenarios_df, day_games)
                
                # Apply max bets per team rule
                if len(bets) > 0:
                    bets_df = pd.DataFrame(bets)
                    
                    # Get team from player name (would need proper mapping)
                    # For now, just limit total bets
                    bets_df = bets_df.nlargest(max_bets_per_team * 5, 'Edge')
                    
                    all_bets.extend(bets_df.to_dict('records'))
                    
                    print(f"  Placed {len(bets_df)} bets")
                
            except Exception as e:
                print(f"  Error processing {date}: {e}")
                continue
        
        results_df = pd.DataFrame(all_bets)
        
        # Print summary
        if len(results_df) > 0:
            self.print_backtest_summary(results_df)
        
        return results_df
    
    def print_backtest_summary(self, results_df):
        """Print backtest performance summary"""
        print("\n" + "="*50)
        print("BACKTEST SUMMARY")
        print("="*50)
        
        total_bets = len(results_df)
        wins = len(results_df[results_df['Result'] == 'WIN'])
        losses = len(results_df[results_df['Result'] == 'LOSS'])
        
        total_pnl = results_df['PnL'].sum()
        total_wagered = total_bets * 100  # $100 per bet
        roi = (total_pnl / total_wagered) * 100
        
        win_rate = (wins / total_bets) * 100 if total_bets > 0 else 0
        
        print(f"\nTotal Bets: {total_bets}")
        print(f"Wins: {wins} ({win_rate:.1f}%)")
        print(f"Losses: {losses}")
        print(f"\nTotal P&L: ${total_pnl:.2f}")
        print(f"Total Wagered: ${total_wagered:.2f}")
        print(f"ROI: {roi:.2f}%")
        
        # By market
        if 'Market' in results_df.columns:
            print("\n--- By Market ---")
            for market in results_df['Market'].unique():
                market_df = results_df[results_df['Market'] == market]
                market_roi = (market_df['PnL'].sum() / (len(market_df) * 100)) * 100
                print(f"{market}: {len(market_df)} bets, ROI: {market_roi:.2f}%")
        
        # ROI threshold check
        print("\n" + "="*50)
        if roi > 5.0:
            print("✓ SUCCESS: ROI > 5% target!")
        else:
            print("✗ FAIL: ROI < 5% - Iterate on features/models")
        print("="*50)
    
    def save_backtest_results(self, results_df):
        """Save backtest results to database"""
        _, SessionMaker = init_database(self.db_path)
        session = SessionMaker()
        
        try:
            for _, row in results_df.iterrows():
                log = BacktestLogs(
                    Date=pd.to_datetime(row['Date']),
                    Player=row['Player'],
                    Market=row['Market'],
                    Scenario=row.get('Scenario'),
                    Bet_Line=row['Bet_Line'],
                    Bet_Type=row['Bet_Type'],
                    Odds=row['Odds'],
                    Realized_Line=row['Realized_Line'],
                    Result=row['Result'],
                    PnL=row['PnL'],
                    CLV_Beat=row.get('CLV_Beat'),
                    Edge=row.get('Edge')
                )
                session.add(log)
            
            session.commit()
            print(f"\n✓ Saved {len(results_df)} backtest results to database")
            
        except Exception as e:
            session.rollback()
            print(f"Error saving backtest results: {e}")
        finally:
            session.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run CourtVision backtest')
    parser.add_argument('--start-date', type=str, default='2023-05-03', 
                       help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, default='2023-10-31',
                       help='End date (YYYY-MM-DD)')
    parser.add_argument('--report', action='store_true',
                       help='Generate detailed report')
    
    args = parser.parse_args()
    
    # Run backtest
    engine = BacktestEngine()
    results = engine.run_backtest(args.start_date, args.end_date)
    
    # Save results
    if len(results) > 0:
        engine.save_backtest_results(results)
    
    print("\n✓ Backtest complete!")
