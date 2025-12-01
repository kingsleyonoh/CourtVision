import pandas as pd

print("="*60)
print("LOGICAL VALIDATION OF PIPELINE OUTPUT")
print("="*60)

# Load predictions
pred = pd.read_csv('data/predictions_2025-12-01.csv')
print(f"\n[1] PREDICTIONS FILE")
print(f"  Total predictions: {len(pred)}")
print(f"  Avg play probability: {pred['play_probability'].mean():.4f}")
print(f"  Avg minutes: {pred['minutes'].mean():.1f}")
print(f"  Avg points: {pred['pts'].mean():.1f}")
print(f"  Avg rebounds: {pred['reb'].mean():.1f}")
print(f"  Avg assists: {pred['ast'].mean():.1f}")

# Load bets
bets = pd.read_csv('data/all_bets_2025-12-01.csv')
print(f"\n[2] BETTING EDGES FILE")
print(f"  Total betting opportunities: {len(bets)}")
print(f"  Avg edge: {bets['edge'].abs().mean():.2f}")
print(f"  Max edge: {bets['edge'].abs().max():.2f}")
print(f"  OVER bets: {(bets['bet'] == 'OVER').sum()}")
print(f"  UNDER bets: {(bets['bet'] == 'UNDER').sum()}")

# Logic checks
print(f"\n[3] LOGICAL VALIDATION CHECKS")
print(f"  Points in valid range [0-50]: {(pred['pts'] >= 0).all() and (pred['pts'] <= 50).all()}")
print(f"  Probabilities in [0-1]: {(pred['play_probability'] >= 0).all() and (pred['play_probability'] <= 1).all()}")
print(f"  Minutes in [0-48]: {(pred['minutes'] >= 0).all() and (pred['minutes'] <= 48).all()}")
print(f"  High confidence predictions: {(pred['play_probability'] > 0.95).sum()} / {len(pred)}")
print(f"  Betting edges found: {len(bets) > 0}")

# Sample predictions
print(f"\n[4] SAMPLE PREDICTIONS (Top 3)")
top3 = pred.nlargest(3, 'pts')[['player', 'minutes', 'pts', 'reb', 'ast', 'play_probability']]
for idx, row in top3.iterrows():
    print(f"  {row['player']}: {row['pts']:.1f} pts, {row['minutes']:.1f} min, {row['play_probability']:.3f} prob")

# Sample bets
print(f"\n[5] SAMPLE BETTING EDGES (Top 3)")
bets['abs_edge'] = bets['edge'].abs()
top_bets = bets.nlargest(3, 'abs_edge')[['player', 'market', 'model_pred', 'bm_line', 'edge', 'bet']]
for idx, row in top_bets.iterrows():
    print(f"  {row['player']} ({row['market']}): Model={row['model_pred']:.1f}, Line={row['bm_line']:.1f}, Edge={row['edge']:.1f} -> {row['bet']}")

print("\n" + "="*60)
print("VALIDATION COMPLETE")
print("="*60)
