# CourtVision: NBA Player Prop Predictor

**Scenario Planning Engine for NBA Player Props** - Predicts player performance under injury/rest scenarios using Usage Vacuum modeling.

## Quick Start

### 1. Setup Environment
```bash
# Install dependencies
pip install -r requirements.txt

# Verify .env has ODDS_API_KEY
echo $ODDS_API_KEY
```

### 2. Initialize Database
```bash
python src/setup.py
```

### 3. Build Configuration
```bash
# Generate player positions from NBA API
python src/build_config.py
```

### 4. Ingest Data
```bash
# Fetch NBA game logs and cache them
python src/ingest.py
```

### 5. Train Models
```bash
# Train minutes prediction (two-stage)
python src/train_minutes.py

# Train stats prediction (multi-output)
python src/train_stats.py
```

### 6. Run Backtest
```bash
# Validate on 2023 season (ROI target: >5%)
python src/backtest.py --start-date 2023-05-03 --end-date 2023-10-31 --report
```

### 7. Run Unit Tests
```bash
# Run all tests with coverage
pytest tests/ -v --cov=src --cov-report=html

# Open coverage report
# coverage/index.html
```

## Project Structure

```
CourtVision/
│
├── config/
│   ├── player_positions.json    # Auto-generated position mappings
│   └── overrides.json           # Manual position corrections
│
├── data/
│   ├── courtvision.db           # SQLite database
│   ├── cache/                   # Cached NBA API responses
│   └── models/                  # Trained model files
│
├── logs/
│   ├── ingestion.log
│   └── execution.log
│
├── src/
│   ├── setup.py                 # Database initialization
│   ├── build_config.py          # Position config builder
│   ├── ingest.py                # Data ingestion pipeline
│   ├── features.py              # Leakage-proof feature engineering
│   ├── train_minutes.py         # Two-stage minutes model
│   ├── train_stats.py           # Multi-output stats model
│   ├── generate_scenarios.py    # Scenario generation engine
│   └── backtest.py              # Historical validation
│
├── tests/
│   ├── test_features.py
│   ├── test_models.py
│   ├── test_database.py
│   └── test_scenarios.py
│
├── .env                         # API keys (gitignored)
└── requirements.txt
```

## Key Features

### 1. Leakage-Proof Feature Engineering
All rolling statistics use `.shift(1)` to prevent lookahead bias:
```python
df['PTS_Avg'] = df.groupby('PlayerID')['PTS'].expanding().mean().shift(1)
```

### 2. Usage Vacuum Modeling
When a star player is injured, their usage is redistributed:
- **60%** goes to teammates in same position
- **40%** distributed to other positions

### 3. Two-Stage Minutes Prediction
- **Stage A**: Classifier predicts probability of playing
- **Stage B**: Regressor predicts minutes (only for active games)

### 4. Betting Rules
- **Max 1 bet per team** per day (highest edge only)
- **Edge threshold**: |edge| > 1.5 standard deviations
- **Slippage**: 0.5-1.0 points applied against us

## Database Schema

### games_log
- **Primary Key**: (PlayerID, GameID)
- Stores player game logs with 0-minute synthetic rows for DNPs

### odds_log
- **Indexed**: (GameID, PlayerID, Market, Timestamp)
- Historical odds from The Odds API

### scenario_cache
- Pre-computed injury/rest scenarios

### backtest_logs
- Bet results with P&L and CLV tracking

## Testing

Run comprehensive test suite:
```bash
pytest tests/ -v --cov=src
```

### Test Coverage
- **test_features.py**: Lookahead bias prevention, usage vacuum
- **test_models.py**: Two-stage architecture, multi-output model
- **test_database.py**: Composite keys, indexes, DNP rows
- **test_scenarios.py**: Betting rules, edge calculations

## PRD Compliance

✅ Two-stage minutes model (classifier + regressor)  
✅ Multi-output stats model (PTS, REB, AST simultaneously)  
✅ Composite primary key on (PlayerID, GameID)  
✅ Synthetic 0-minute rows for inactive players  
✅ Lookahead bias prevention with .shift(1)  
✅ Usage Vacuum calculations by position buckets  
✅ Max 1 bet per team rule enforced  
✅ Slippage applied against our positions  
✅ ROI tracking with 5% target  

## API Keys Required

### NBA API
- No authentication needed
- Automatic rate limiting (0.6s between requests)

### The Odds API
- Add to `.env`: `ODDS_API_KEY=your_key_here`
- Paid plan required for historical data
- Player props available from May 3, 2023 onwards

## Next Steps (V2)

1. **Real-time Injury Detection**: Apify + Twitter monitoring
2. **LLM Parser**: Extract injury news and match to scenarios
3. **Telegram Alerts**: Automated limit order notifications
4. **Dashboard**: Streamlit UI for scenario visualization

## License

MIT
