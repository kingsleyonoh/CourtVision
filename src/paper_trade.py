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
try:
    from src.security_utils import sanitize_csv_dataframe, sanitize_error
except ImportError:
    from security_utils import sanitize_csv_dataframe, sanitize_error

# Configuration
INITIAL_BANKROLL = 100000.0  # Naira
STAKE_PCT = 0.02             # 2% per bet
MIN_STAKE = 1000.0           # Minimum stake floor
LOG_FILE = 'data/paper_trading_log.csv'
_MAX_CACHE_ENTRIES = 64


class PaperTrader:
    def __init__(self):
        self._scoreboard_cache = {}
        self._boxscore_cache = {}
        self._team_id_map = None
        self._dirty_log = False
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
                all_b = self.log_df[self.log_df['Portfolio'].isin(['All', 'All Bets'])]
                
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
            
        combined['uid'] = (
            combined['Date'].fillna('').astype(str)
            + combined['player'].fillna('').astype(str)
            + combined['market'].fillna('').astype(str)
            + combined['Portfolio'].fillna('').astype(str)
        )
        
        if not self.log_df.empty:
            existing_uids = set(
                self.log_df['Date'].fillna('').astype(str)
                + self.log_df['Player'].fillna('').astype(str)
                + self.log_df['Market'].fillna('').astype(str)
                + self.log_df['Portfolio'].fillna('').astype(str)
            )
            combined = combined[~combined['uid'].isin(existing_uids)]
            
        return combined

    def _get_boxscore_players(self, game_id):
        """Fetch and cache BoxScoreTraditionalV3 player DataFrame per game_id (bounded)."""
        if game_id in self._boxscore_cache:
            return self._boxscore_cache[game_id]
        box = boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=game_id, timeout=30)
        players = box.get_data_frames()[0].copy()
        if 'playerName' not in players.columns and 'firstName' in players.columns:
            players['playerName'] = players['firstName'] + ' ' + players['familyName']
        if len(self._boxscore_cache) >= _MAX_CACHE_ENTRIES:
            self._boxscore_cache.pop(next(iter(self._boxscore_cache)))
        self._boxscore_cache[game_id] = players
        return players

    def _get_team_id_map(self):
        """Cache static NBA team name/abbreviation -> id map once."""
        if self._team_id_map is None:
            from nba_api.stats.static import teams
            mapping = {}
            for t in teams.get_teams():
                mapping[t['full_name']] = t['id']
                mapping[t['abbreviation']] = t['id']
            self._team_id_map = mapping
        return self._team_id_map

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
        
        # Fetch cached boxscore to see if player played
        try:
            players = self._get_boxscore_players(game_id)
            
            # Find player
            player_stat = players[players['playerName'] == target_player]
            
            if len(player_stat) == 0:
                return True, f"{target_player} DNP (Not in boxscore)"
                
            minutes = player_stat.iloc[0]['minutes']
            if minutes == '00:00' or minutes == '' or pd.isna(minutes):
                return True, f"{target_player} DNP (0 minutes)"
            
            return False, f"{target_player} played {minutes}"
            
        except Exception as e:
            print(f"Error checking scenario {scenario}: {sanitize_error(e)}")
            return False, "Error verifying"

    def get_game_id(self, team_name, date_str):
        """Find GameID for a team on a specific date (cached per date)."""
        try:
            if date_str not in self._scoreboard_cache:
                dt = datetime.strptime(date_str, '%Y-%m-%d')
                formatted_date = dt.strftime('%m/%d/%Y')
                board = scoreboardv2.ScoreboardV2(game_date=formatted_date, timeout=30)
                if len(self._scoreboard_cache) >= _MAX_CACHE_ENTRIES:
                    self._scoreboard_cache.pop(next(iter(self._scoreboard_cache)))
                self._scoreboard_cache[date_str] = board.get_data_frames()[0]

            games = self._scoreboard_cache[date_str]
            team_id = self._get_team_id_map().get(team_name)
            if not team_id:
                return None
                
            game = games[(games['HOME_TEAM_ID'] == team_id) | (games['VISITOR_TEAM_ID'] == team_id)]
            
            if not game.empty:
                return game.iloc[0]['GAME_ID']
            return None
            
        except Exception as e:
            print(f"Error finding game: {sanitize_error(e)}")
            return None

    def get_player_stats(self, game_id, player_name):
        """Fetch actual stats from cached boxscore."""
        players = None
        try:
            players = self._get_boxscore_players(game_id)
            
            player = players[players['playerName'] == player_name]
            if player.empty and player_name:
                last_name = str(player_name).split()[-1]
                player = players[players['playerName'].str.contains(last_name, na=False, regex=False)]
                
            if not player.empty:
                stats = player.iloc[0]
                return {
                    'PTS': stats['points'],
                    'REB': stats['reboundsTotal'],
                    'AST': stats['assists'],
                    'MIN': stats['minutes']
                }
            return None  # DNP
            
        except Exception as e:
            print(f"Error stats: {sanitize_error(e)}")
            return None

    def process_bets(self):
        """Process all pending bets"""
        pending = self.get_pending_bets()
        if pending.empty:
            print("No pending bets to process.")
            return

        print(f"Processing {len(pending)} pending bets...")
        
        # Group by date to minimize API calls
        try:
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
                        self.log_bet(row, 'VOID', 0, 0, reason, portfolio, flush=False)
                        continue
                        
                    # 3. Get Actual Stats
                    stats = self.get_player_stats(game_id, player)
                    if not stats:
                        print(f"  ⚪ VOID: {player} DNP")
                        self.log_bet(row, 'VOID', 0, 0, "Player DNP", portfolio, flush=False)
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
                    self.log_bet(row, result, pnl, actual, reason, portfolio, flush=False)
        finally:
            self.flush_log()

    def flush_log(self):
        """Persist trading log to disk once after batch processing."""
        if not self._dirty_log:
            return
        parent_dir = os.path.dirname(LOG_FILE)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        sanitize_csv_dataframe(self.log_df).to_csv(LOG_FILE, index=False)
        self._dirty_log = False

    def log_bet(self, row, result, pnl, actual, condition_note, portfolio, flush=True):
        """Append bet result to log (set flush=False to batch CSV writes)."""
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
        
        new_df = pd.DataFrame([new_row])
        if self.log_df.empty:
            self.log_df = new_df
        else:
            self.log_df = pd.concat([self.log_df, new_df], ignore_index=True)
        self._dirty_log = True
        if flush:
            self.flush_log()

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
