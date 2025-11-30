# **Product Requirement Document (PRD): "CourtVision" NBA Prop Engine**

## **0\. Research Context (The "Why")**

* **Philosophy:** Anticipate line movements instead of reacting to them.  
* **Method:** Pre-compute injury/rest scenarios using a "Usage Vacuum" model.  
* **Constraint:** Hard ban on lookahead bias and feature leakage.

## **1\. Executive Summary**

Objective: Build a Scenario Planning Engine that predicts player minutes and stats to simulate injury/rest scenarios and generate limit orders.

Success Metric: ROI \> 5% on the 2023 season after slippage and execution friction.

## **2\. Technical Stack**

* **Language:** Python 3.10+  
* **Database:** SQLite (courtvision.db) accessed via **SQLAlchemy**.  
* **Libraries:** nba\_api, The-Odds-API, pandas, scikit-learn.  
* **Config Files:**  
  * player\_positions.json (Auto-generated Source of Truth).  
  * overrides.json (Manual corrections).

## **3\. Data Strategy & Guardrails**

### **3.1 Betting Rules**

* **Market:** Main Lines Only (1.70 – 2.10).  
* **Risk:** **Max 1 bet per team** (highest edge) to prevent correlation losses.

### **3.2 Database Schema**

* **games\_log**:  
  * *PK:* (PlayerID, GameID)  
  * *Fields:* Minutes, PTS, REB, AST, FGA, FTA, Status, Is\_Home.  
* **odds\_log**:  
  * *Fields:* GameID, PlayerID, Market, Line, Odds, Bookmaker, Timestamp.  
* **scenario\_cache**:  
  * *Structure:*

{

  "trigger": "Embiid OUT",

  "affected\_players": \["Maxey", "Harris"\],

  "missing\_usage\_big": 0.32,

  "timestamp": "2023-11-14 12:00:00"

}

*   
* **backtest\_logs**:  
  * *Fields:* Date, Player, Scenario, Bet\_Line, Realized\_Line, Result, PnL, CLV\_Beat.

### **3.3 "Secret Sauce" Feature List**

1. **Missing\_Usage\_Guards/Wings/Bigs:** Positional usage buckets.  
2. **Is\_Home:** Binary (Home/Away).  
3. **Rest\_Days:** Fatigue indicator (0 \= Back-to-Back).  
4. **Role:** Star / Starter / Rotation / Bench.  
5. **Raw\_Spread:** Continuous variable.  
6. **Opponent\_Pace:** Game speed proxy.  
7. **Sample\_Size:** Tag for stability weighting (\<10 games \= High Variance).

## **4\. Algorithm Overview (The Cheat Sheet)**

### **Step 1: Minutes Engine (Two-Stage)**

* **Stage A (Classifier):** Will\_Play (Prob \> 0.1).  
* **Stage B (Regressor):** Projected\_Minutes.  
* **Inputs:** Raw\_Spread, Avg\_Minutes, Fouls\_Per\_36, Rest\_Days, Role, Opponent\_Pace.

### **Step 2: Feature Engineering (Leakage-Proof)**

* **Rule:** All rolling stats use expanding().mean().shift(1).  
* **Fill Logic:** If Games\_Played \< 10, blend current season with previous season (50/50).  
* **Missing Usage Definition:** For each game, sum the USG% of all missing "Core Players" (\>15 MPG), bucketed by position.

### **Step 3: Scenario Generation**

* **Base Case:** No injuries (Missing\_Usage \= 0).  
* **Injury Case:** Add Star\_Usage to the matching positional bucket.  
* **Rest Case:** If Rest\_Days \= 0 (B2B), automatically create a "Star Rests" scenario.

## **5\. Implementation Specifications**

### **5.0 Config System (build\_config.py)**

* **Requirement:** Generate player\_positions.json using last season’s averages.  
* **Overrides:** Apply overrides.json last to fix edge cases (e.g., Jokic \= Big).

### **5.1 Database Infrastructure (setup.py)**

* **Requirement:** Initialize courtvision.db with SQLAlchemy. Ensure Composite Index on (PlayerID, GameID).

### **5.2 Ingestion Pipeline (ingest.py)**

* **Requirement:** Fetch logs with **Local Caching**.  
* **Synthetic Rows:** Create 0-minute rows for Inactives (Crucial for Usage Vacuum logic).  
* **Feature Calc:** Compute Season\_To\_Date\_USG using groupby().expanding().mean().shift(1).

### **5.3 Feature Engineering Logic (features.py)**

* **Workflow:**  
  1. Load player\_stats.  
  2. Apply player\_positions.json.  
  3. Filter for **Core Players** (\>15 MPG).  
  4. Compute Missing\_Usage buckets (G/W/B).  
  5. Merge into model training dataset.

### **5.4 Minutes Model Training (train\_minutes.py)**

* **Task:** Train two models (Classifier \+ Regressor).  
* **Training Data:** Classifier uses ALL games. Regressor uses ONLY games where Minutes \> 0.

### **5.5 Stat Model Training (train\_stats.py)**

* **Task:** Train MultiOutput HistGradientBoostingRegressor.  
* **Inputs:** \[Projected\_Minutes, Pace, Pos\_Def\_Rtg, Missing\_Usage\_G/W/B, Is\_Home\].  
* **Training Rule:** Train ONLY on "Representative Games" (Minutes \> 10).

### **5.6 Backtest Engine (backtest.py) \- "The Time Machine"**

* **Requirement:** Simulate 2023 Season with execution friction.  
* **Loop:**  
  1. **Noon:** Generate predictions using strictly past data.  
  2. **News:** If player listed Inactive \-\> Activate Scenario.  
  3. **Validation:** Enforce Max 1 bet per team.  
  4. **Slippage:** Apply 0.5 \- 1.0 points against us.  
  5. **Log:** Record PnL and CLV.

### **5.7 Live Scenario Engine (generate\_scenarios.py)**

* **Daily Task:** Fetch Live Spread \-\> Predict Minutes \-\> Generate Scenarios \-\> Export Limit Orders.

## **6\. Execution Checklist (V1)**

1. **Build Configs:** Run build\_config.py.  
2. **Build DB:** Run setup.py.  
3. **Backtest:** Run backtest.py. **If ROI \< 0% \-\> STOP and iterate.**  
4. **Live:** Run generate\_scenarios.py daily.

## **7\. Future Work (V2 Automation)**

* **Objective:** Real-time injury detection.  
* **Stack:** Apify (Twitter) \-\> LLM Parser \-\> Scenario Matcher \-\> Telegram Alert.

* 