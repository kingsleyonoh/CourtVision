"""
Generate player prop scenarios for betting.
Predicts base case + injury/rest scenarios for limit orders.
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
from src.train_minutes import load_models as load_minutes_models, predict_minutes
from src.train_stats import load_stats_model, predict_stats, create_prediction_features
from src.features import load_player_positions, calculate_missing_usage, build_training_features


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
        
        # Load features
        print("Loading player features...")
        self.features_df = build_training_features(db_path)
        
        print("✓ Models and features loaded")
    
    def load_active_players(self, active_players_path='data/active_players.json'):
        """
        Load active players from TheOddsAPI fetch.
        Returns empty set if file doesn't exist (graceful degradation).
        """
        import json
        try:
            with open(active_players_path, 'r') as f:
                data = json.load(f)
            return set(data['players'])
        except FileNotFoundError:
            print(f"  Warning: {active_players_path} not found, skipping active player filter")
            return set()  # Return empty set = no filtering
    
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
        
        # --- GHOST PLAYER FILTER ---
        # If projected for less than 20 minutes, skip prediction
        # This filters out bench players who won't get meaningful playing time
        if minutes_pred[0] < 20.0:
            return None
        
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
            if pred is None:
                continue
                
            pred['player'] = player['name']
            pred['scenario'] = 'BASE'
            pred['game_time'] = player.get('game_time', '')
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
            if pred is None:
                continue
                
            pred['player'] = player['name']
            pred['scenario'] = f'{injured_player_name}_OUT'
            pred['usage_boost'] = usage_boost
            pred['game_time'] = player.get('game_time', '')
            predictions.append(pred)
        
        return pd.DataFrame(predictions)
    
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

    def fetch_todays_games(self):
        """
        Fetch today's games from NBA API.
        
        Returns:
            list: List of game dicts {home_team, away_team, game_id}
        """
        from nba_api.live.nba.endpoints import scoreboard
        
        print("Fetching today's schedule...")
        try:
            board = scoreboard.ScoreBoard()
            games = board.games.get_dict()
            
            schedule = []
            for game in games:
                schedule.append({
                    'game_id': game['gameId'],
                    'home_team': game['homeTeam']['teamTricode'],
                    'away_team': game['awayTeam']['teamTricode'],
                    'game_time': game['gameTimeUTC']
                })
            
            print(f"✓ Found {len(schedule)} games today")
            return schedule
            
        except Exception as e:
            print(f"Error fetching schedule: {e}")
            return []

    def get_team_roster_features(self, team_abbr, game_id=None):
        """
        Get features for ACTIVE players on a team's current roster.
        
        Args:
            team_abbr: Team abbreviation (e.g., 'PHI')
            game_id: Optional game ID (not used, kept for compatibility)
            
        Returns:
            list: List of player feature dicts
        """
        # Fetch the CURRENT NBA roster for this team
        active_players = None
        try:
            from nba_api.stats.endpoints import commonteamroster
            from nba_api.stats.static import teams as nba_teams
            
            # Get team ID
            all_teams = nba_teams.get_teams()
            team_data = [t for t in all_teams if t['abbreviation'] == team_abbr]
            
            if team_data:
                team_id = team_data[0]['id']
                roster_data = commonteamroster.CommonTeamRoster(team_id=team_id, season='2024-25')
                roster_df = roster_data.get_data_frames()[0]
                active_players = roster_df['PLAYER'].tolist()
                print(f"  Found {len(active_players)} players on {team_abbr} 2024-25 roster")
            else:
                print(f"  Warning: Could not find team ID for {team_abbr}")
                
        except Exception as e:
            print(f"  Warning: Could not fetch roster for {team_abbr}: {e}")
        
        # Filter features for this team's most recent games (from historical data)
        team_players = self.features_df[self.features_df['Team'] == team_abbr].copy()
        
        if len(team_players) == 0:
            print(f"  No historical data found for {team_abbr}")
            return []
            
        # CRITICAL FIX: Only use games BEFORE today (no future data!)
        # This prevents using knowledge of future trades/games
        from datetime import datetime
        today = datetime.now().strftime('%Y-%m-%d')
        
        # Convert GameDate to comparable format
        all_games = self.features_df.copy()
        all_games['GameDate'] = pd.to_datetime(all_games['GameDate'])
        
        # Filter to only games before today
        past_games = all_games[all_games['GameDate'] < today]
        
        # Get latest game for each player from PAST games only
        # This ensures we get the player's MOST RECENT team assignment (before today)
        all_latest_games = past_games.sort_values('GameDate').groupby('PlayerName').tail(1)
        
        # Now filter to only players whose LATEST team matches team_abbr
        # This prevents De'Aaron Fox (currently SAC) from appearing in SAS roster
        # even if he has future SAS data from games that haven't happened yet
        latest_games = all_latest_games[all_latest_games['Team'] == team_abbr].copy()
        
        # If we have 2024-25 roster, filter to ONLY those players who are ALSO on current roster
        # This ensures we predict for current roster, not historical ghosts
        if active_players:
            latest_games = latest_games[latest_games['PlayerName'].isin(active_players)]
            print(f"  Matched {len(latest_games)} players with historical data on {team_abbr} (before {today})")
        
        # No Minutes_Avg filter - let the model decide who will play
        # The model's minutes prediction will naturally filter out bench/inactive players
        
        roster = []
        for _, row in latest_games.iterrows():
            roster.append({
                'name': row['PlayerName'],
                'avg_minutes': row['Minutes_Avg'],
                'usg_avg': row['USG_Avg'],
                'role': row['Role'],
                'rest_days': row['Rest_Days'],
                'is_home': row['Is_Home'],
                'opponent_pace': row['Opponent_Pace'],
                'games_played': row['Games_Played']
            })
        
        return roster

    def run_live_predictions(self):
        """Run predictions for today's games"""
        schedule = self.fetch_todays_games()
        
        if not schedule:
            print("No games found for today.")
            return
        
        all_predictions = []
        
        for game in schedule:
            home = game['home_team']
            away = game['away_team']
            game_id = game['game_id']
            print(f"\nProcessing {away} @ {home}...")
            
            # Get rosters (pass game_id to fetch LIVE active players)
            home_roster = self.get_team_roster_features(home, game_id=game_id)
            away_roster = self.get_team_roster_features(away, game_id=game_id)
            
            # Update context (Is_Home, Opponent_Pace)
            # Note: Opponent_Pace ideally comes from the opponent's recent stats. 
            # For now, we'll use the player's last stored Opponent_Pace as a proxy or default to 100.
            # A better way would be to fetch team stats.
            
            game_time = game.get('game_time', '')

            for p in home_roster:
                p['is_home'] = 1
                p['game_time'] = game_time
                # p['opponent_pace'] = ... (Need team stats for this)
            
            for p in away_roster:
                p['is_home'] = 0
                p['game_time'] = game_time
            
            # Generate scenarios
            # 1. Base Scenario (Current Roster)
            home_preds = self.generate_base_scenario(home_roster)
            away_preds = self.generate_base_scenario(away_roster)
            
            if not home_preds.empty:
                home_preds['Team'] = home
                home_preds['Opponent'] = away
                all_predictions.append(home_preds)
                
            if not away_preds.empty:
                away_preds['Team'] = away
                away_preds['Opponent'] = home
                all_predictions.append(away_preds)

            # 2. Injury Scenarios (What if Top Players are OUT?)
            # CRITICAL: Only generate scenarios for players who are ACTUALLY ACTIVE
            # Load today's active players from TheOddsAPI
            active_players_set = self.load_active_players()
            
            # Load News Triggers
            news_triggers = []
            if os.path.exists('data/injury_news.json'):
                try:
                    with open('data/injury_news.json', 'r') as f:
                        news = json.load(f)
                        for item in news:
                            if item.get('status') in ['OUT', 'DOUBTFUL']:
                                news_triggers.append(item['player'])
                except Exception as e:
                    print(f"⚠️ Error loading news: {e}")

            # Identify players for injury scenarios
            # CRITICAL UPDATE: Only generate scenarios if there is ACTUAL NEWS
            # We no longer speculate on "What if Star X is out?" unless news confirms it.
            
            home_top_usage = []
            for p in home_roster:
                if p['name'] in news_triggers:
                    home_top_usage.append(p)

            away_top_usage = []
            for p in away_roster:
                if p['name'] in news_triggers:
                    away_top_usage.append(p)
            
            for star in home_top_usage:
                star_name = star['name']
                print(f"  Generating scenario: IF {star_name} OUT")
                injury_preds = self.generate_injury_scenario(home_roster, star_name)
                if not injury_preds.empty:
                    injury_preds['Team'] = home
                    injury_preds['Opponent'] = away
                    all_predictions.append(injury_preds)

            for star in away_top_usage:
                star_name = star['name']
                print(f"  Generating scenario: IF {star_name} OUT")
                injury_preds = self.generate_injury_scenario(away_roster, star_name)
                if not injury_preds.empty:
                    injury_preds['Team'] = away
                    injury_preds['Opponent'] = home
                    all_predictions.append(injury_preds)
        
        if all_predictions:
            final_df = pd.concat(all_predictions, ignore_index=True)
            
            # Filter for likely players OR injury scenarios
            # We want to see the injury scenarios even if play_prob is low (it shouldn't be, but safe side)
            final_df = final_df[
                (final_df['play_probability'] > 0.5) | 
                (final_df['scenario'] != 'BASE')
            ].sort_values('play_probability', ascending=False)
            
            # Map team names
            TEAM_MAPPING = {
                'ATL': 'Atlanta Hawks', 'BOS': 'Boston Celtics', 'BKN': 'Brooklyn Nets', 'CHA': 'Charlotte Hornets',
                'CHI': 'Chicago Bulls', 'CLE': 'Cleveland Cavaliers', 'DAL': 'Dallas Mavericks', 'DEN': 'Denver Nuggets',
                'DET': 'Detroit Pistons', 'GSW': 'Golden State Warriors', 'HOU': 'Houston Rockets', 'IND': 'Indiana Pacers',
                'LAC': 'Los Angeles Clippers', 'LAL': 'Los Angeles Lakers', 'MEM': 'Memphis Grizzlies', 'MIA': 'Miami Heat',
                'MIL': 'Milwaukee Bucks', 'MIN': 'Minnesota Timberwolves', 'NOP': 'New Orleans Pelicans', 'NYK': 'New York Knicks',
                'OKC': 'Oklahoma City Thunder', 'ORL': 'Orlando Magic', 'PHI': 'Philadelphia 76ers', 'PHX': 'Phoenix Suns',
                'POR': 'Portland Trail Blazers', 'SAC': 'Sacramento Kings', 'SAS': 'San Antonio Spurs', 'TOR': 'Toronto Raptors',
                'UTA': 'Utah Jazz', 'WAS': 'Washington Wizards'
            }
            
            # Add context columns
            final_df['Team_Full'] = final_df['Team'].map(TEAM_MAPPING).fillna(final_df['Team'])
            final_df['Opponent_Full'] = final_df['Opponent'].map(TEAM_MAPPING).fillna(final_df['Opponent'])
            
            # Format Game Time (UTC to ET)
            # Assuming game_time is in the dataframe. Wait, I need to propagate game_time from the schedule loop to the preds.
            # I'll do that by adding it to the roster dicts in the loop above.
            
            # Create readable Matchup
            final_df['Matchup'] = final_df['Team_Full'] + ' vs ' + final_df['Opponent_Full']
            
            # Select and rename columns for display
            display_cols = {
                'game_time': 'Time (ET)',
                'player': 'Player',
                'Matchup': 'Matchup',
                'scenario': 'Scenario',
                'minutes': 'Mins',
                'pts': 'PTS',
                'reb': 'REB',
                'ast': 'AST'
            }
            
            # Check if game_time exists, if not fill with 'TBD'
            if 'game_time' not in final_df.columns:
                 final_df['game_time'] = 'TBD'

            # Convert time if possible
            try:
                final_df['Time (ET)'] = pd.to_datetime(final_df['game_time']).dt.tz_convert('US/Eastern').dt.strftime('%I:%M %p')
            except:
                final_df['Time (ET)'] = final_df['game_time']

            output_df = final_df.rename(columns=display_cols)
            cols_order = ['Time (ET)', 'Player', 'Matchup', 'Scenario', 'Mins', 'PTS', 'REB', 'AST']
            
            print("\n=== CourtVision Cheat Sheet (Top 20) ===")
            print(output_df[cols_order].head(20).to_string(index=False))
            
            # Save to CSV
            date_str = datetime.now().strftime('%Y-%m-%d')
            filename = f"data/predictions_{date_str}.csv"
            final_df.to_csv(filename, index=False)
            print(f"\n✓ Saved predictions to {filename}")
            
        else:
            print("No predictions generated.")


def export_limit_orders(bets_df, output_path='data/limit_orders.csv'):
    """Export limit orders to CSV"""
    bets_df.to_csv(output_path, index=False)
    print(f"✓ Exported {len(bets_df)} limit orders to {output_path}")





    def analyze_impact(self, player_name, team_abbr):
        """
        Analyze impact of a player being OUT.
        Returns list of dicts: [{'player': 'Name', 'pts_diff': 4.2, ...}]
        """
        print(f"  [INFO] Analyzing impact if {player_name} is OUT for {team_abbr}...")
        
        # 1. Get Roster
        roster = self.get_team_roster_features(team_abbr)
        if not roster:
            print(f"  [WARN] Could not fetch roster for {team_abbr}")
            return []
        
        # 2. Check/Force Player Active
        # We need to ensure the player exists in the roster to simulate the "Before" state.
        player_found = False
        for p in roster:
            if p['name'] == player_name:
                player_found = True
                # Force them to be a significant part of the rotation for the BASE case
                # This ensures we have a valid baseline to compare against.
                if p.get('usg_avg', 0) < 0.15: 
                    p['usg_avg'] = 0.20
                break
        
        if not player_found:
            print(f"  [WARN] Player {player_name} not found in {team_abbr} roster features.")
            return []

        # 3. Base Scenario (Player IN)
        base_df = self.generate_base_scenario(roster)
        if base_df.empty: return []
        
        # 4. Injury Scenario (Player OUT)
        injury_df = self.generate_injury_scenario(roster, player_name)
        if injury_df.empty: return []
        
        # 5. Calculate Deltas
        # Merge on player name
        merged = pd.merge(base_df, injury_df, on='player', suffixes=('_base', '_inj'))
        
        # 6. Fetch Odds for Betting Recommendations
        try:
            from src.ingest import fetch_odds_data, parse_odds_to_dataframe
            
            # Fetch points, rebounds, assists
            odds_data = []
            for market in ['player_points', 'player_rebounds', 'player_assists']:
                raw = fetch_odds_data(market=market)
                if raw:
                    parsed = parse_odds_to_dataframe(raw)
                    if not parsed.empty:
                        odds_data.append(parsed)
            
            odds_df = pd.concat(odds_data, ignore_index=True) if odds_data else pd.DataFrame()
            
        except Exception as e:
            print(f"  [WARN] Could not fetch odds: {e}")
            odds_df = pd.DataFrame()

        impacts = []
        for _, row in merged.iterrows():
            if row['player'] == player_name: continue
            
            diff_pts = row['pts_inj'] - row['pts_base']
            diff_reb = row['reb_inj'] - row['reb_base']
            diff_ast = row['ast_inj'] - row['ast_base']
            
            # Filter for significant impact (at least +0.5 in one cat)
            if diff_pts > 0.5 or diff_reb > 0.5 or diff_ast > 0.5:
                
                # Find Bets
                bets = []
                if not odds_df.empty:
                    # Check Points
                    p_odds = odds_df[(odds_df['PlayerName'] == row['player']) & (odds_df['Market'] == 'player_points')]
                    if not p_odds.empty:
                        line = p_odds.iloc[0]['Line']
                        proj = row['pts_inj']
                        if proj > line + 1.5: # 1.5 pt edge
                            bets.append(f"OVER {line} PTS (Proj: {proj:.1f})")
                        elif proj < line - 1.5:
                            bets.append(f"UNDER {line} PTS (Proj: {proj:.1f})")
                            
                    # Check Rebounds
                    r_odds = odds_df[(odds_df['PlayerName'] == row['player']) & (odds_df['Market'] == 'player_rebounds')]
                    if not r_odds.empty:
                        line = r_odds.iloc[0]['Line']
                        proj = row['reb_inj']
                        if proj > line + 1.0:
                            bets.append(f"OVER {line} REB (Proj: {proj:.1f})")
                            
                    # Check Assists
                    a_odds = odds_df[(odds_df['PlayerName'] == row['player']) & (odds_df['Market'] == 'player_assists')]
                    if not a_odds.empty:
                        line = a_odds.iloc[0]['Line']
                        proj = row['ast_inj']
                        if proj > line + 1.0:
                            bets.append(f"OVER {line} AST (Proj: {proj:.1f})")

                impacts.append({
                    'player': row['player'],
                    'pts_base': row['pts_base'],
                    'pts_inj': row['pts_inj'],
                    'pts_diff': diff_pts,
                    'reb_base': row['reb_base'],
                    'reb_inj': row['reb_inj'],
                    'reb_diff': diff_reb,
                    'ast_base': row['ast_base'],
                    'ast_inj': row['ast_inj'],
                    'ast_diff': diff_ast,
                    'total_impact': diff_pts + diff_reb + diff_ast,
                    'bets': bets
                })
        
        # Sort by total impact (descending)
        impacts.sort(key=lambda x: x['total_impact'], reverse=True)
        
        # Return top 3
        return impacts[:3]

if __name__ == '__main__':
    from sqlalchemy import create_engine # Import here for get_team_roster_features
    
    print("=== CourtVision Live Predictor ===\n")
    
    engine = ScenarioEngine()
    engine.run_live_predictions()
