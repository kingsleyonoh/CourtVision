"""
Paper Trading System for CourtVision 📉
Tracks performance of betting strategies with a simulated bankroll.

Features:
- Dual Portfolio Tracking: "Selected Bets" (Final) vs "All Bets" (Raw)
- Scenario Verification: Checks if injury conditions actually occurred
- Bankroll Management: 2% fixed stake strategy
- Idempotency: Can be run multiple times safely
"""

import pandas as pd
import numpy as np
import os
import glob
from datetime import datetime
import time
from nba_api.stats.endpoints import boxscoretraditionalv3, scoreboardv2

# Configuration
INITIAL_BANKROLL = 100000.0  # Naira
STAKE_PCT = 0.02             # 2% per bet
MIN_STAKE = 1000.0           # Minimum stake floor
LOG_FILE = 'data/paper_trading_log.csv'

class PaperTrader:
    def __init__(self):
        self.load_log()
        
    def load_log(self):
        """Load existing trading log or create new one"""
        if os.path.exists(LOG_FILE):
            self.log_df = pd.read_csv(LOG_FILE)
            # Get latest bankroll for each portfolio
            if not self.log_df.empty:
                # Handle case where portfolio might be missing in older logs
                if 'Portfolio' not in self.log_df.columns:
                    self.log_df['Portfolio'] = 'Selected'
                
                sel = self.log_df[self.log_df['Portfolio'] == 'Selected']
                all_b = self.log_df[self.log_df['Portfolio'] == 'All']
                
                self.bankroll_A = sel['Bankroll'].iloc[-1] if not sel.empty else INITIAL_BANKROLL
                self.bankroll_B = all_b['Bankroll'].iloc[-1] if not all_b.empty else INITIAL_BANKROLL
            else:
                self.bankroll_A = INITIAL_BANKROLL
                self.bankroll_B = INITIAL_BANKROLL
        else:
            self.log_df = pd.DataFrame(columns=[
                'Date', 'Portfolio', 'Player', 'Team', 'Market', 'Bet', 'Line', 'Odds', 
                'Stake', 'Scenario', 'Condition_Met', 'Actual_Stat', 'Result', 'PnL', 'Bankroll'
            ])
            self.bankroll_A = INITIAL_BANKROLL
            self.bankroll_B = INITIAL_BANKROLL
            
    def get_pending_bets(self):
        """Find bets from CSVs that haven't been processed yet"""
        # 1. Load all bet sheets
        final_files = glob.glob('data/final_bets_*.csv')
        all_files = glob.glob('data/all_bets_*.csv')
        
        pending_bets = []
        
        # Process "Selected" bets (Portfolio A)
        for f in final_files:
            try:
                df = pd.read_csv(f)
                if not df.empty:
                    df['Portfolio'] = 'Selected'
                    df['SourceFile'] = f
                    # Rename columns to match expected format
                    if 'bm_line' in df.columns:
                        df = df.rename(columns={
                            'bm_line': 'Line', 
                            'odds': 'Odds', 
                            'scenario': 'Scenario',
                            'bet': 'bet'
                        })
                    pending_bets.append(df)
            except Exception as e:
                print(f"Error reading {f}: {e}")

        # Process "All Bets" (Portfolio B)
        for f in all_files:
            try:
                df = pd.read_csv(f)
                if not df.empty:
                    df['Portfolio'] = 'All Bets'
                    df['SourceFile'] = f
                    # Rename columns to match expected format
                    if 'bm_line' in df.columns:
                        df = df.rename(columns={
                            'bm_line': 'Line', 
                            'odds': 'Odds', 
                            'scenario': 'Scenario',
                            'bet': 'bet'
                        })
                    pending_bets.append(df)
            except Exception as e:
                print(f"Error reading {f}: {e}")
            
        if not pending_bets:
            return pd.DataFrame()
            
        combined = pd.concat(pending_bets, ignore_index=True)
        
        # Filter out bets already in log
        # Create unique ID for deduplication: Date + Player + Market + Portfolio
        if 'game_time' in combined.columns:
            combined['Date'] = pd.to_datetime(combined['game_time']).dt.strftime('%Y-%m-%d')
        else:
            # Fallback if game_time missing
            combined['Date'] = datetime.now().strftime('%Y-%m-%d')
            
        combined['uid'] = combined['Date'] + combined['player'] + combined['market'] + combined['Portfolio']
        
        if not self.log_df.empty:
            existing_uids = set(self.log_df['Date'] + self.log_df['Player'] + self.log_df['Market'] + self.log_df['Portfolio'])
            combined = combined[~combined['uid'].isin(existing_uids)]
            
        return combined

    def verify_scenario(self, scenario, game_id, home_team, away_team):
        """
        Check if scenario condition was met.
        Returns: (True/False, Reason)
        """
        if scenario == 'BASE':
            return True, "Base scenario always active"
            
        # Parse scenario: "Player Name_OUT"
        if '_OUT' not in scenario:
            return True, "Unknown scenario type"
            
        target_player = scenario.replace('_OUT', '')
        
        # Fetch boxscore to see if player played
        try:
            box = boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=game_id)
            players = box.get_data_frames()[0]
            
            # Construct full name if playerName missing
            if 'playerName' not in players.columns and 'firstName' in players.columns:
                players['playerName'] = players['firstName'] + ' ' + players['familyName']
            
            # Find player
            player_stat = players[players['playerName'] == target_player]
            
            if len(player_stat) == 0:
                # Player not in boxscore -> DNP -> Scenario Met!
                return True, f"{target_player} DNP (Not in boxscore)"
                
            # Check minutes
            minutes = player_stat.iloc[0]['minutes']
            if minutes == '00:00' or minutes == '' or pd.isna(minutes):
                 return True, f"{target_player} DNP (0 minutes)"
            
            # Player played -> Scenario Failed
            return False, f"{target_player} played {minutes}"
            
        except Exception as e:
            print(f"Error checking scenario {scenario}: {e}")
            return False, "Error verifying"

    def get_game_id(self, team_name, date_str):
        """Find GameID for a team on a specific date"""
        try:
            # Convert date to MM/DD/YYYY for NBA API
            dt = datetime.strptime(date_str, '%Y-%m-%d')
            formatted_date = dt.strftime('%m/%d/%Y')
            
            board = scoreboardv2.ScoreboardV2(game_date=formatted_date)
            games = board.get_data_frames()[0]
            
            # Look for team in Home or Away columns
            # Note: Team names might differ (abbr vs full), need robust matching
            # Simplified: Check if any part of team name matches
            
            # Get team ID from static map if possible, or fuzzy match
            from nba_api.stats.static import teams
            nba_teams = teams.get_teams()
            
            team_id = None
            for t in nba_teams:
                if t['full_name'] == team_name or t['abbreviation'] == team_name:
                    team_id = t['id']
                    break
            
            if not team_id:
                return None
                
            # Find game with this team
            game = games[(games['HOME_TEAM_ID'] == team_id) | (games['VISITOR_TEAM_ID'] == team_id)]
            
            if not game.empty:
                return game.iloc[0]['GAME_ID']
            return None
            
        except Exception as e:
            print(f"Error finding game: {e}")
            return None

    def get_player_stats(self, game_id, player_name):
        """Fetch actual stats from boxscore"""
        try:
            box = boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=game_id)
            players = box.get_data_frames()[0]
            
            # Construct full name if playerName missing
            if 'playerName' not in players.columns and 'firstName' in players.columns:
                players['playerName'] = players['firstName'] + ' ' + players['familyName']
            
            # Fuzzy match player name
            player = players[players['playerName'] == player_name]
            if player.empty:
                # Try partial match
                player = players[players['playerName'].str.contains(player_name.split()[-1], na=False)]
                
            if not player.empty:
                stats = player.iloc[0]
                return {
                    'PTS': stats['points'],
                    'REB': stats['reboundsTotal'],
                    'AST': stats['assists'],
                    'MIN': stats['minutes']
                }
            return None # DNP
            
        except Exception as e:
            print(f"Error stats: {e}")
            try:
                print(f"Available columns: {players.columns.tolist()}")
            except:
                pass
            return None

    def process_bets(self):
        """Process all pending bets"""
        pending = self.get_pending_bets()
        if pending.empty:
            print("No pending bets to process.")
            return

        print(f"Processing {len(pending)} pending bets...")
        
        # Group by date to minimize API calls
        for date, group in pending.groupby('Date'):
            print(f"\nProcessing {date}...")
            
            # Check if games are finished (simple check: is date before today?)
            # In real usage, we'd check game status
            today = datetime.now().strftime('%Y-%m-%d')
            if date >= today:
                print(f"  Skipping {date} (Game not finished/future)")
                continue
            
            for idx, row in group.iterrows():
                player = row['player']
                team = row['Team_Full'] if 'Team_Full' in row else row['team'] # Handle different CSV formats
                market = row['market']
                line = float(row['Line'])
                bet_type = row['bet'] # OVER/UNDER
                odds = float(row['Odds'])
                scenario = row['Scenario']
                portfolio = row['Portfolio']
                
                # 1. Validate Data
                if pd.isna(team) or pd.isna(date):
                    print(f"  ⚠️  Skipping row with missing Team/Date: {player}")
                    continue
                    
                # 1. Get Game ID
                game_id = self.get_game_id(team, date)
                if not game_id:
                    print(f"  ⚠️  Game not found for {team} on {date}")
                    continue
                    
                # 2. Verify Scenario
                if pd.isna(scenario) or not isinstance(scenario, str):
                    print(f"  ⚠️  Invalid scenario for {player}: {scenario}")
                    continue
                    
                condition_met, reason = self.verify_scenario(scenario, game_id, None, None)
                if not condition_met:
                    print(f"  ⚪ VOID: {player} ({scenario}) - {reason}")
                    self.log_bet(row, 'VOID', 0, 0, reason, portfolio)
                    continue
                    
                # 3. Get Actual Stats
                stats = self.get_player_stats(game_id, player)
                if not stats:
                    print(f"  ⚪ VOID: {player} DNP")
                    self.log_bet(row, 'VOID', 0, 0, "Player DNP", portfolio)
                    continue
                    
                actual = stats.get(market, 0)
                
                # 4. Grade Bet
                result = 'LOSS'
                pnl = 0
                
                if bet_type == 'OVER':
                    if actual > line: result = 'WIN'
                    elif actual == line: result = 'PUSH'
                elif bet_type == 'UNDER':
                    if actual < line: result = 'WIN'
                    elif actual == line: result = 'PUSH'
                    
                # 5. Calculate PnL
                bankroll = self.bankroll_A if portfolio == 'Selected' else self.bankroll_B
                stake = max(MIN_STAKE, bankroll * STAKE_PCT)
                
                if result == 'WIN':
                    pnl = stake * (odds - 1)
                elif result == 'LOSS':
                    pnl = -stake
                
                print(f"  {result}: {player} {market} {actual} vs {line} ({scenario})")
                self.log_bet(row, result, pnl, actual, reason, portfolio)

    def log_bet(self, row, result, pnl, actual, condition_note, portfolio):
        """Append bet result to log"""
        # Update bankroll in memory
        if portfolio == 'Selected':
            self.bankroll_A += pnl
            current_br = self.bankroll_A
        else:
            self.bankroll_B += pnl
            current_br = self.bankroll_B
            
        new_row = {
            'Date': row['Date'],
            'Portfolio': portfolio,
            'Player': row['player'],
            'Team': row.get('Team_Full', row.get('team')),
            'Market': row['market'],
            'Bet': row['bet'],
            'Line': row['Line'],
            'Odds': row['Odds'],
            'Stake': max(MIN_STAKE, current_br * STAKE_PCT) if result != 'VOID' else 0,
            'Scenario': row['Scenario'],
            'Condition_Met': condition_note,
            'Actual_Stat': actual,
            'Result': result,
            'PnL': pnl,
            'Bankroll': current_br
        }
        
        # Append to DataFrame and Save
        self.log_df = pd.concat([self.log_df, pd.DataFrame([new_row])], ignore_index=True)
        self.log_df.to_csv(LOG_FILE, index=False)

    def run(self):
        print("=== CourtVision Paper Trader ===")
        print(f"Bankroll A (Selected): ₦{self.bankroll_A:,.2f}")
        print(f"Bankroll B (All Bets): ₦{self.bankroll_B:,.2f}")
        
        self.process_bets()
        
        print("\n=== Updated Status ===")
        print(f"Bankroll A (Selected): ₦{self.bankroll_A:,.2f}")
        print(f"Bankroll B (All Bets): ₦{self.bankroll_B:,.2f}")

if __name__ == "__main__":
    trader = PaperTrader()
    trader.run()
