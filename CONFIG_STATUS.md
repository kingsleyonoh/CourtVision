# CourtVision - Config Build Status & Next Steps

## What Happened:
- `build_config.py` ran for 42 minutes
- NBA API experienced widespread timeout issues
- Script was interrupted before completing
- **No `player_positions.json` was created**

## Current Options:

### Option 1: Use Manual Override Only (Quick Start)
Create a minimal config with just key players:

```bash
# This creates a basic config with ~30 top players
python -c "from src.build_config import *; import json; 
config = {
    'Joel Embiid': 'Big', 'Nikola Jokic': 'Big', 'Anthony Davis': 'Big',
    'Giannis Antetokounmpo': 'Big', 'Karl-Anthony Towns': 'Big',
    'Luka Doncic': 'Guard', 'Stephen Curry': 'Guard', 'Damian Lillard': 'Guard',
    'Tyrese Maxey': 'Guard', 'Trae Young': 'Guard', 'Donovan Mitchell': 'Guard',
    'LeBron James': 'Wing', 'Kevin Durant': 'Wing', 'Jayson Tatum': 'Wing',
    'Paul George': 'Wing', 'Kawhi Leonard': 'Wing', 'Jimmy Butler': 'Wing'
};
import os; os.makedirs('config', exist_ok=True);
with open('config/player_positions.json', 'w') as f: json.dump(config, f, indent=2)"
```

**Pros**: Can proceed immediately to data ingestion  
**Cons**: Missing most players (but models will still work)

### Option 2: Wait & Retry Later (1-2 hours)
```bash
# Wait for NBA API to recover, then:
python src/build_config.py
```

**Pros**: Complete config with all players  
**Cons**: Need to wait for NBA server recovery

### Option 3: Skip Config Entirely for Now
Proceed with data ingestion and model training WITHOUT position config:

```bash
python src/ingest.py  # Still fetches ALL game data
python src/train_minutes.py  # Works without positions
python src/train_stats.py  # Works without positions
```

**Pros**: Can build and test the system today  
**Cons**: Can't do usage vacuum scenarios (but predictions still work)

## Recommended Path:

**For today (to get system working):**
1. Use Option 3 - skip config for now
2. Ingest data and train models
3. Test basic predictions

**Later (when NBA API recovers):**
1. Run `build_config.py` again
2. Or use `retry_config.py` 
3. Enable usage vacuum scenarios

## Why This Still Works:

The position config is ONLY used for:
- ✗ Usage vacuum calculations (redistributing usage when star is out)

Everything else works WITHOUT it:
- ✅ Data ingestion (gets all players)
- ✅ Feature engineering
- ✅ Model training (minutes + stats)
- ✅ Base case predictions
- ✅ Backtesting

You can get 80% of the system working today and add position-based scenarios later!

## Next Command to Run:

If you want to proceed now:
```bash
python src/ingest.py
```

This will fetch all NBA game data regardless of whether we have position mappings.
