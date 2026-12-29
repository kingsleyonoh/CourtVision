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
from src.team_mapping import NBA_TEAMS
from src.security_utils import sanitize_csv_dataframe, sanitize_error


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
        
        # Load features and precompute parsed GameDate once
        print("Loading player features...")
        self.features_df = build_training_features(db_path)
        if 'GameDate' in self.features_df.columns:
            self.features_df['GameDate'] = pd.to_datetime(self.features_df['GameDate'])
        self._latest_games_cache = {}
        self._team_id_map = None
        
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
            board = scoreboard.ScoreBoard(timeout=30)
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
            print(f"Error fetching schedule: {sanitize_error(e)}")
            return []

    def _get_team_id_map(self):
        """Cache static NBA team abbreviation -> team_id lookup once."""
        if self._team_id_map is None:
            from nba_api.stats.static import teams as nba_teams
            self._team_id_map = {t['abbreviation']: t['id'] for t in nba_teams.get_teams()}
        return self._team_id_map

    def _get_latest_games_before(self, today_str):
        """Cache latest historical game per player before today_str (bounded)."""
        if today_str not in self._latest_games_cache:
            if len(self._latest_games_cache) >= 4:
                self._latest_games_cache.clear()
            past_games = self.features_df[self.features_df['GameDate'] < today_str]
            self._latest_games_cache[today_str] = (
                past_games.sort_values('GameDate').groupby('PlayerName').tail(1)
            )
        return self._latest_games_cache[today_str]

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
            team_id = self._get_team_id_map().get(team_abbr)
            
            if team_id:
                roster_data = commonteamroster.CommonTeamRoster(
                    team_id=team_id,
                    season='2024-25',
                    timeout=30
                )
                roster_df = roster_data.get_data_frames()[0]
                active_players = roster_df['PLAYER'].tolist()
                print(f"  Found {len(active_players)} players on {team_abbr} 2024-25 roster")
            else:
                print(f"  Warning: Could not find team ID for {team_abbr}")
                
        except Exception as e:
            print(f"  Warning: Could not fetch roster for {team_abbr}: {sanitize_error(e)}")
        
        # CRITICAL FIX: Only use games BEFORE today (no future data!)
        today = datetime.now().strftime('%Y-%m-%d')
        all_latest_games = self._get_latest_games_before(today)
        latest_games = all_latest_games[all_latest_games['Team'] == team_abbr]
        
        if latest_games.empty:
            print(f"  No historical data found for {team_abbr}")
            return []
        
        # If we have 2024-25 roster, filter to ONLY those players who are ALSO on current roster
        if active_players:
            latest_games = latest_games[latest_games['PlayerName'].isin(active_players)]
            print(f"  Matched {len(latest_games)} players with historical data on {team_abbr} (before {today})")
        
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
        
        # Load news triggers ONCE outside the game loop
        news_triggers = set()
        if os.path.exists('data/injury_news.json'):
            try:
                with open('data/injury_news.json', 'r', encoding='utf-8') as f:
                    news = json.load(f)
                    for item in news:
                        if item.get('status') in ['OUT', 'DOUBTFUL'] and item.get('player'):
                            news_triggers.add(item['player'])
            except Exception as e:
                print(f"⚠️ Error loading news: {sanitize_error(e)}")
        
        all_predictions = []
        
        for game in schedule:
            home = game['home_team']
            away = game['away_team']
            game_id = game['game_id']
            print(f"\nProcessing {away} @ {home}...")
            
            # Get rosters (pass game_id to fetch LIVE active players)
            home_roster = self.get_team_roster_features(home, game_id=game_id)
            away_roster = self.get_team_roster_features(away, game_id=game_id)
            
            game_time = game.get('game_time', '')

            for p in home_roster:
                p['is_home'] = 1
                p['game_time'] = game_time
            
            for p in away_roster:
                p['is_home'] = 0
                p['game_time'] = game_time
            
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

            # 2. Injury Scenarios (only when actual news confirms OUT/DOUBTFUL)
            home_top_usage = [p for p in home_roster if p['name'] in news_triggers]
            away_top_usage = [p for p in away_roster if p['name'] in news_triggers]
            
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
            
            # Add context columns using shared NBA_TEAMS mapping
            final_df['Team_Full'] = final_df['Team'].map(NBA_TEAMS).fillna(final_df['Team'])
            final_df['Opponent_Full'] = final_df['Opponent'].map(NBA_TEAMS).fillna(final_df['Opponent'])
            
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
            except Exception:
                final_df['Time (ET)'] = final_df['game_time']

            output_df = final_df.rename(columns=display_cols)
            cols_order = ['Time (ET)', 'Player', 'Matchup', 'Scenario', 'Mins', 'PTS', 'REB', 'AST']
            
            print("\n=== CourtVision Cheat Sheet (Top 20) ===")
            print(output_df[cols_order].head(20).to_string(index=False))
            
            # Save to CSV (neutralize CSV formula injection)
            date_str = datetime.now().strftime('%Y-%m-%d')
            filename = f"data/predictions_{date_str}.csv"
            os.makedirs('data', exist_ok=True)
            sanitize_csv_dataframe(final_df).to_csv(filename, index=False)
            print(f"\n✓ Saved predictions to {filename}")
            
        else:
            print("No predictions generated.")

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
        player_found = False
        for p in roster:
            if p['name'] == player_name:
                player_found = True
                if p.get('usg_avg', 0) < 0.15:
                    p['usg_avg'] = 0.20
                break
        
        if not player_found:
            print(f"  [WARN] Player {player_name} not found in {team_abbr} roster features.")
            return []

        # 3. Base Scenario (Player IN)
        base_df = self.generate_base_scenario(roster)
        if base_df.empty:
            return []
        
        # 4. Injury Scenario (Player OUT)
        injury_df = self.generate_injury_scenario(roster, player_name)
        if injury_df.empty:
            return []
        
        # 5. Calculate Deltas
        merged = pd.merge(base_df, injury_df, on='player', suffixes=('_base', '_inj'))
        
        # 6. Fetch Odds and pre-index by (PlayerName, Market) for O(1) lookup
        odds_index = {}
        try:
            from src.ingest import fetch_odds_data, parse_odds_to_dataframe
            
            odds_data = []
            for market in ['player_points', 'player_rebounds', 'player_assists']:
                raw = fetch_odds_data(market=market)
                if raw:
                    parsed = parse_odds_to_dataframe(raw)
                    if not parsed.empty:
                        odds_data.append(parsed)
            
            if odds_data:
                odds_df = pd.concat(odds_data, ignore_index=True)
                for row_o in odds_df.itertuples(index=False):
                    key = (row_o.PlayerName, row_o.Market)
                    if key not in odds_index:
                        odds_index[key] = row_o.Line
            
        except Exception as e:
            print(f"  [WARN] Could not fetch odds: {sanitize_error(e)}")

        impacts = []
        for _, row in merged.iterrows():
            if row['player'] == player_name:
                continue
            
            diff_pts = row['pts_inj'] - row['pts_base']
            diff_reb = row['reb_inj'] - row['reb_base']
            diff_ast = row['ast_inj'] - row['ast_base']
            
            if diff_pts > 0.5 or diff_reb > 0.5 or diff_ast > 0.5:
                bets = []
                if odds_index:
                    p_line = odds_index.get((row['player'], 'player_points'))
                    if p_line is not None:
                        proj = row['pts_inj']
                        if proj > p_line + 1.5:
                            bets.append(f"OVER {p_line} PTS (Proj: {proj:.1f})")
                        elif proj < p_line - 1.5:
                            bets.append(f"UNDER {p_line} PTS (Proj: {proj:.1f})")
                    r_line = odds_index.get((row['player'], 'player_rebounds'))
                    if r_line is not None and row['reb_inj'] > r_line + 1.0:
                        bets.append(f"OVER {r_line} REB (Proj: {row['reb_inj']:.1f})")
                    a_line = odds_index.get((row['player'], 'player_assists'))
                    if a_line is not None and row['ast_inj'] > a_line + 1.0:
                        bets.append(f"OVER {a_line} AST (Proj: {row['ast_inj']:.1f})")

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
        
        impacts.sort(key=lambda x: x['total_impact'], reverse=True)
        return impacts[:3]


def export_limit_orders(bets_df, output_path='data/limit_orders.csv'):
    """Export limit orders to CSV (with formula-injection neutralization)."""
    sanitize_csv_dataframe(bets_df).to_csv(output_path, index=False)
    print(f"✓ Exported {len(bets_df)} limit orders to {output_path}")

if __name__ == '__main__':
    from sqlalchemy import create_engine # Import here for get_team_roster_features
    
    print("=== CourtVision Live Predictor ===\n")
    
    engine = ScenarioEngine()
    engine.run_live_predictions()
