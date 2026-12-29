"""
Generate final betting sheet by comparing model predictions vs bookmaker odds.
Shows only the best edges, ranked by confidence.
"""

import os
import requests
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
try:
    from src.security_utils import (
        safe_http_get_json, sanitize_error,
        validate_path_segment, sanitize_csv_dataframe, clamp_limit
    )
except ImportError:
    from security_utils import (
        safe_http_get_json, sanitize_error,
        validate_path_segment, sanitize_csv_dataframe, clamp_limit
    )

load_dotenv()

ODDS_API_KEY = os.getenv('ODDS_API_KEY')
ODDS_API_BASE = 'https://api.the-odds-api.com/v4'


def fetch_player_props():
    """
    Fetch current player props from TheOddsAPI.
    Returns dict: {player_name: {market: {line, odds}}}
    """
    print("\n=== Fetching Bookmaker Odds ===\n")
    
    if not ODDS_API_KEY:
        print("ERROR: ODDS_API_KEY not found in .env")
        return {}
    
    # Step 1: Get today's games
    games_url = f"{ODDS_API_BASE}/sports/basketball_nba/events"
    try:
        games, _ = safe_http_get_json(games_url, params={'apiKey': ODDS_API_KEY})
    except (requests.exceptions.RequestException, ValueError) as e:
        print(f"✗ Error fetching games: {sanitize_error(e)}")
        return {}
    
    if not isinstance(games, list):
        print("✗ Unexpected games response format")
        return {}
    
    print(f"✓ Found {len(games)} games")
    
    # Step 2: Fetch props for each game
    all_props = {}
    
    for game in games[:8]:  # Limit to today's 8 games to save credits
        event_id = game['id']
        home = game['home_team']
        away = game['away_team']
        
        print(f"  Fetching props: {away} @ {home}")
        
        try:
            safe_event_id = validate_path_segment(str(event_id), label='event_id')
            props_url = f"{ODDS_API_BASE}/sports/basketball_nba/events/{safe_event_id}/odds"
            props_params = {
                'apiKey': ODDS_API_KEY,
                'regions': 'us',
                'markets': 'player_points,player_rebounds,player_assists',
                'oddsFormat': 'decimal'
            }
            
            props_data, _ = safe_http_get_json(props_url, params=props_params)
            
            # Parse bookmaker data
            if isinstance(props_data, dict) and 'bookmakers' in props_data and len(props_data['bookmakers']) > 0:
                bookmaker = props_data['bookmakers'][0]  # Use first bookmaker (usually DraftKings)
                
                for market in bookmaker.get('markets', []):
                    market_key = market['key']
                    
                    for outcome in market.get('outcomes', []):
                        player = outcome.get('description') or outcome.get('name')
                        line = outcome.get('point')
                        odds = outcome.get('price')
                        
                        if player and line is not None and odds is not None:
                            if player not in all_props:
                                all_props[player] = {}
                            
                            # Store line and odds
                            all_props[player][market_key] = {
                                'line': line,
                                'odds': odds,
                                'bookmaker': bookmaker['title']
                            }
        
        except (requests.exceptions.RequestException, ValueError) as e:
            print(f"    ✗ Error: {sanitize_error(e)}")
    
    print(f"\n✓ Fetched props for {len(all_props)} players")
    return all_props


def calculate_edges(predictions_df, props_data):
    """
    Calculate edges by comparing model predictions vs bookmaker lines.
    
    Returns: DataFrame with edges ranked by confidence
    """
    print("\n=== Calculating Edges ===\n")
    
    edges = []
    
    for _, row in predictions_df.iterrows():
        player = row['player']
        
        # Skip if no bookmaker data
        if player not in props_data:
            continue
        
        # Points edge
        if 'player_points' in props_data[player]:
            bm_line = props_data[player]['player_points']['line']
            bm_odds = props_data[player]['player_points']['odds']
            model_pred = row['pts']
            edge = model_pred - bm_line
            
            # SANITY CHECK: Points lines are typically 8-40
            # If line < 5, it's probably an assists line (data error)
            if bm_line < 5.0:
                print(f"  ⚠️  Skipping {player} PTS (line {bm_line} too low, likely data error)")
                continue
            
            # SANITY CHECK: If player projects 20+ PPG, line shouldn't be < 15
            # This catches cases like Paul George line at 13.5 (likely wrong market)
            if model_pred > 20.0 and bm_line < 15.0:
                print(f"  ⚠️  Skipping {player} PTS (line {bm_line} too low for {model_pred:.1f} PPG scorer - likely wrong market)")
                continue
            
            # SANITY CHECK: Edge shouldn't exceed 15 points (likely data mismatch)
            if abs(edge) > 15.0:
                print(f"  ⚠️  Skipping {player} PTS (edge {edge:.1f} unrealistic, likely wrong market)")
                continue
            
            if abs(edge) >= 2.0:  # Only show 2+ point edges
                edges.append({
                    'player': player,
                    'team': row['Team_Full'],
                    'opponent': row['Opponent_Full'],
                    'game_time': row['game_time'],
                    'scenario': row['scenario'],
                    'market': 'PTS',
                    'model_pred': round(model_pred, 1),
                    'bm_line': bm_line,
                    'edge': round(edge, 1),
                    'odds': bm_odds,
                    'bet': 'OVER' if edge > 0 else 'UNDER',
                    'minutes': row['minutes']
                })
        
        # Rebounds edge
        if 'player_rebounds' in props_data[player]:
            bm_line = props_data[player]['player_rebounds']['line']
            bm_odds = props_data[player]['player_rebounds']['odds']
            model_pred = row['reb']
            edge = model_pred - bm_line
            
            # SANITY CHECK: Rebound lines are typically 2-15
            if bm_line < 1.0 or bm_line > 20.0:
                print(f"  ⚠️  Skipping {player} REB (line {bm_line} suspicious)")
                continue
            
            # SANITY CHECK: Edge shouldn't exceed 8 rebounds
            if abs(edge) > 8.0:
                print(f"  ⚠️  Skipping {player} REB (edge {edge:.1f} unrealistic)")
                continue
            
            if abs(edge) >= 2.0:
                edges.append({
                    'player': player,
                    'team': row['Team_Full'],
                    'opponent': row['Opponent_Full'],
                    'game_time': row['game_time'],
                    'scenario': row['scenario'],
                    'market': 'REB',
                    'model_pred': round(model_pred, 1),
                    'bm_line': bm_line,
                    'edge': round(edge, 1),
                    'odds': bm_odds,
                    'bet': 'OVER' if edge > 0 else 'UNDER',
                    'minutes': row['minutes']
                })
        
        # Assists edge
        if 'player_assists' in props_data[player]:
            bm_line = props_data[player]['player_assists']['line']
            bm_odds = props_data[player]['player_assists']['odds']
            model_pred = row['ast']
            edge = model_pred - bm_line
            
            # SANITY CHECK: Assist lines are typically 1-12
            if bm_line < 0.5 or bm_line > 15.0:
                print(f"  ⚠️  Skipping {player} AST (line {bm_line} suspicious)")
                continue
            
            # SANITY CHECK: Edge shouldn't exceed 6 assists
            if abs(edge) > 6.0:
                print(f"  ⚠️  Skipping {player} AST (edge {edge:.1f} unrealistic)")
                continue
            
            if abs(edge) >= 2.0:
                edges.append({
                    'player': player,
                    'team': row['Team_Full'],
                    'opponent': row['Opponent_Full'],
                    'game_time': row['game_time'],
                    'scenario': row['scenario'],
                    'market': 'AST',
                    'model_pred': round(model_pred, 1),
                    'bm_line': bm_line,
                    'edge': round(edge, 1),
                    'odds': bm_odds,
                    'bet': 'OVER' if edge > 0 else 'UNDER',
                    'minutes': row['minutes']
                })
    
    edges_df = pd.DataFrame(edges)
    
    if len(edges_df) > 0:
        # Sort by absolute edge (biggest disagreements first)
        edges_df['abs_edge'] = edges_df['edge'].abs()
        edges_df = edges_df.sort_values('abs_edge', ascending=False)
        edges_df = edges_df.drop('abs_edge', axis=1)
    
    print(f"✓ Found {len(edges_df)} betting opportunities (2.0+ edge, validated)")
    
    return edges_df


def select_best_bets(edges_df, max_bets=5):
    """
    Select top N bets following rules:
    - Max 1 bet per game
    - Biggest edges first
    - Prioritize 30+ min players
    """
    print("\n=== Selecting Best Bets ===\n")
    
    if len(edges_df) == 0:
        print("No edges found!")
        return pd.DataFrame()
    
    bounded_max_bets = clamp_limit(max_bets, minimum=1, maximum=100, default=5)
    edges_df = edges_df.copy()
    
    # Add matchup identifier
    edges_df['matchup'] = edges_df['team'] + ' vs ' + edges_df['opponent']
    
    # Prioritize by minutes played AND news scenarios
    # News Boost: If scenario != 'BASE', multiply priority by 10
    def calculate_priority(row):
        base_priority = row['minutes'] * abs(row['edge'])
        if row['scenario'] != 'BASE':
            return base_priority * 10.0  # Massive boost for news
        return base_priority

    edges_df['priority'] = edges_df.apply(calculate_priority, axis=1)
    edges_df = edges_df.sort_values('priority', ascending=False)
    
    # Select 1 bet per game
    selected = []
    used_matchups = set()
    
    for _, row in edges_df.iterrows():
        if len(selected) >= bounded_max_bets:
            break
        
        matchup = row['matchup']
        
        if matchup not in used_matchups:
            selected.append(row)
            used_matchups.add(matchup)
    
    selected_df = pd.DataFrame(selected)
    
    print(f"✓ Selected {len(selected_df)} best bets (max 1 per game)")
    
    return selected_df


def display_bet_sheet(bet_df):
    """Display clean, at-a-glance betting sheet"""
    print("\n" + "="*120)
    print("🎯 COURTVISION BETTING SHEET 🎯")
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %I:%M %p UTC')}")
    print("="*120)
    
    if len(bet_df) == 0:
        print("\nNo strong edges found today. Skip betting or lower threshold.\n")
        return
    
    # Display columns
    cols = ['player', 'team', 'market', 'bet', 'model_pred', 'bm_line', 'edge', 'odds', 'game_time', 'scenario']
    
    # Format for display
    display_df = bet_df[cols].copy()
    display_df = display_df.rename(columns={
        'model_pred': 'Model',
        'bm_line': 'Line',
        'edge': 'Edge',
        'odds': 'Odds',
        'game_time': 'Time (UTC)',
        'scenario': 'Scenario'
    })
    
    print(display_df.to_string(index=False))
    print("\n" + "="*120)
    print("\n💡 BETTING GUIDE:")
    print("  • Bet OVER if Edge > 0 (model predicts higher than bookmaker)")
    print("  • Bet UNDER if Edge < 0 (model predicts lower than bookmaker)")
    print("  • Odds are in DECIMAL format (e.g., 1.91 = -110 American)")
    print("  • Max 1 bet per game to avoid correlation risk")
    print("\n")


if __name__ == '__main__':
    import sys
    
    # Paths
    date_str = datetime.now().strftime('%Y-%m-%d')
    predictions_path = f'data/betting_sheet_{date_str}.csv'
    output_path = f'data/final_bets_{date_str}.csv'
    
    print("="*60)
    print("CourtVision Bet Sheet Generator")
    print("="*60)
    
    # Step 1: Load filtered predictions
    print(f"\nLoading predictions from {predictions_path}...")
    try:
        predictions_df = pd.read_csv(predictions_path)
        print(f"✓ Loaded {len(predictions_df)} predictions")
    except FileNotFoundError:
        print(f"ERROR: {predictions_path} not found!")
        print("Run: python src/filter_predictions.py first")
        sys.exit(1)
    
    # Step 2: Fetch bookmaker odds
    props_data = fetch_player_props()
    
    # Step 3: Calculate edges
    edges_df = calculate_edges(predictions_df, props_data)
    
    # Step 4: Select best bets
    best_bets = select_best_bets(edges_df, max_bets=5)
    
    # Step 5: Display
    display_bet_sheet(best_bets)
    
    # Step 6: Save
    if len(best_bets) > 0:
        sanitize_csv_dataframe(best_bets).to_csv(output_path, index=False)
        print(f"✓ Saved betting sheet to {output_path}")
        
    # Step 7: Save ALL valid bets for Paper Trading (Portfolio B)
    if len(edges_df) > 0:
        all_bets_path = output_path.replace('final_bets', 'all_bets')
        sanitize_csv_dataframe(edges_df).to_csv(all_bets_path, index=False)
        print(f"✓ Saved all {len(edges_df)} valid bets to {all_bets_path}\n")
