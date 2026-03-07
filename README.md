# CourtVision — NBA prop betting intelligence engine that detects market edges from injury news

Built by [Kingsley Onoh](https://kingsleyonoh.com) · Systems Architect

## The Problem

When a high-usage NBA player is ruled out, sportsbooks take 15–45 minutes to adjust the lines for backup players who absorb those minutes. In that window, prop lines for secondary players are mispriced — sometimes by 3+ points. CourtVision monitors injury news in real-time, models the downstream stat redistribution using a "Usage Vacuum" approach, and fires Telegram alerts before lines correct.

## Architecture

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#3B82F6','primaryTextColor':'#F0F0F5','primaryBorderColor':'#3B82F6','lineColor':'#3B82F6','secondaryColor':'#141418','tertiaryColor':'#0D0D0F','background':'#0D0D0F','mainBkg':'#141418','nodeBorder':'#3B82F6','clusterBkg':'#0D0D0F','clusterBorder':'#33333F','titleColor':'#F0F0F5','edgeLabelBackground':'#141418'}}}%%
graph TB
    subgraph Ingestion
        A[NBA API] --> B[Data Ingestion]
        C[Apify Scraper] --> D[News Monitor]
        D --> E[OpenAI Parser]
    end

    subgraph Modeling
        B --> F[Feature Engineering]
        F --> G[Minutes Classifier]
        F --> H[Minutes Regressor]
        F --> I[Stats Model]
    end

    subgraph Execution
        E --> J[Scenario Engine]
        G --> J
        H --> J
        I --> J
        J --> K[Edge Calculator]
        L[The Odds API] --> K
    end

    K --> M[Telegram Alerts]
    K --> N[Paper Trader]
```

## Key Decisions

- I chose **SQLite** over PostgreSQL because the workload is high-frequency analytical reads on a single machine. A networked database would add latency for zero benefit — every query hits local disk, not a TCP socket.

- I chose a **two-stage minutes model** (classifier + regressor) over a single regressor because NBA minutes are bi-modal. A player either doesn't play (0 minutes) or plays some range (15–38). A single regressor fights the zero-inflation from DNPs; separating the "will they play?" question from "how many minutes?" gives cleaner predictions.

- I chose **custom feature engineering with `.shift(1)`** over scikit-learn pipelines because sports betting backtests are hypersensitive to look-ahead bias. Even a single leaked future value hallucinates an unachievable ROI. Manual rolling windows with explicit shifts guarantee temporal integrity.

- I chose **LLM-based news parsing** (OpenAI) over regex scrapers because injury news is unstructured and ambiguous. "Trending towards playing" and "unlikely to play" require semantic understanding that deterministic parsers can't capture.

## Setup

### Prerequisites

- Python 3.13+
- pip

### Installation

```bash
git clone https://github.com/kingsleyonoh/CourtVision.git
cd CourtVision
python -m venv venv
.\venv\Scripts\Activate.ps1    # Windows
pip install -r requirements.txt
```

### Environment

```bash
cp .env.example .env
```

| Variable | Purpose |
|----------|---------|
| `ODDS_API_KEY` | The Odds API — live and historical odds |
| `ODDS_REGIONS` | Region filter (default: `us`) |
| `ODDS_MARKETS` | Markets to track (`player_points,player_assists,player_rebounds`) |
| `ODDS_FORMAT` | Odds format (default: `american`) |
| `DATABASE_URL` | SQLite connection string |
| `APIFY_API_KEY` | Apify — injury news scraping |
| `OPENAI_API_KEY` | OpenAI — semantic news parsing |
| `TELEGRAM_BOT_TOKEN` | Telegram Bot — alert delivery |

### Run

```bash
python main.py --full    # Complete daily pipeline (news → predict → paper-trade)
```

## Usage

```bash
python main.py --predict              # Daily prediction pipeline
python main.py --retrain              # Weekly model retraining
python main.py --news                 # Fetch and parse injury news
python main.py --paper-trade          # Process paper trading results
python main.py --predict --date 2025-12-01  # Run for a specific date
```

## Tests

```bash
pytest tests/ -v --cov=src
```

---

[Read the full case study →](https://www.kingsleyonoh.com/projects/nba-scenario-engine)
