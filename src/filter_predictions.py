"""
Filter predictions to only active players confirmed by TheOddsAPI.
Run this AFTER generate_scenarios.py to get the final betting sheet.
"""

import pandas as pd
import json
from datetime import datetime
try:
    from src.security_utils import sanitize_csv_dataframe
except ImportError:
    from security_utils import sanitize_csv_dataframe


def load_active_players(active_players_path='data/active_players.json'):
    """Load the active players list from TheOddsAPI fetch"""
    try:
        with open(active_players_path, 'r') as f:
            data = json.load(f)
        
        print(f"✓ Loaded {data['player_count']} active players")
        print(f"  Fetched at: {data['fetch_time']}")
        
        return set(data['players'])
        
    except FileNotFoundError:
        print(f"ERROR: {active_players_path} not found.")
        print("Run: python src/fetch_active_players.py first")
        return set()


def filter_predictions(predictions_path, active_players, output_path=None):
    """
    Filter predictions CSV to only active players.
    
    Args:
        predictions_path: Path to predictions CSV
        active_players: Set of active player names
        output_path: Where to save filtered CSV (optional)
        
    Returns:
        pd.DataFrame: Filtered predictions
    """
    df = pd.read_csv(predictions_path)
    
    print(f"\nFiltering predictions...")
    print(f"  Original predictions: {len(df)}")
    
    # Filter to active players
    filtered_df = df[df['player'].isin(active_players)].copy()
    
    print(f"  After active filter: {len(filtered_df)}")
    print(f"  Removed: {len(df) - len(filtered_df)} ghost players")
    
    # Save if output path provided (neutralize CSV formula injection)
    if output_path:
        sanitize_csv_dataframe(filtered_df).to_csv(output_path, index=False)
        print(f"\n✓ Saved filtered predictions to {output_path}")
    
    return filtered_df


def show_betting_sheet(filtered_df, top_n=20):
    """Display human-readable betting sheet"""
    print("\n" + "="*80)
    print(f"FINAL BETTING SHEET - {datetime.now().strftime('%Y-%m-%d %I:%M %p')}")
    print("="*80)
    
    # Sort by predicted minutes (highest first)
    display_df = filtered_df.nlargest(top_n, 'minutes')
    
    # Select key columns
    cols = ['player', 'Team_Full', 'Opponent_Full', 'scenario', 'minutes', 'pts', 'reb', 'ast']
    
    print(display_df[cols].to_string(index=False))
    print("\n" + "="*80)


if __name__ == '__main__':
    import sys
    
    # Paths
    date_str = datetime.now().strftime('%Y-%m-%d')
    active_players_path = 'data/active_players.json'
    predictions_path = f'data/predictions_{date_str}.csv'
    output_path = f'data/betting_sheet_{date_str}.csv'
    
    print("=== CourtVision Prediction Filter ===\n")
    
    # Load active players from TheOddsAPI
    active_players = load_active_players(active_players_path)
    
    if not active_players:
        print("\nNo active players loaded. Exiting.")
        sys.exit(1)
    
    # Filter predictions
    filtered_df = filter_predictions(predictions_path, active_players, output_path)
    
    # Show final betting sheet
    show_betting_sheet(filtered_df, top_n=30)
    
    print(f"\n✓ Final betting sheet ready: {output_path}")
