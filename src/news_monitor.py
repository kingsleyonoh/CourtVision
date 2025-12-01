"""
CourtVision News Monitor 🐦
Scrapes Twitter for real-time injury news and parses it into structured data.

Process:
1. Scrape latest tweets from @Underdog__NBA, @ShamsCharania, @wojespn using Apify.
2. Filter for keywords (OUT, INJURY, DOUBTFUL).
3. Use OpenAI (LLM) to parse tweet text into JSON:
   { "player": "Name", "team": "Team", "status": "OUT/DOUBTFUL", "confidence": "HIGH" }
4. Save to data/injury_news.json for scenario generation.
"""

import os
import json
import time
from datetime import datetime, timezone
from apify_client import ApifyClient
from openai import OpenAI
from dotenv import load_dotenv

import asyncio
from src.telegram_bot import CourtVisionBot
from src.telegram_bot import CourtVisionBot
from src.database_persistence import check_alert_sent, save_sent_alert, get_player_team
from src.team_mapping import get_full_team_name

# Load environment variables
load_dotenv()

APIFY_API_KEY = os.getenv('APIFY_API_KEY')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')

# Configuration
TARGET_HANDLES = ["Underdog__NBA", "ShamsCharania", "Rotoworld_BK", "DKLive", "NBAInjuryR3port", "ChrisBHaynes"]
KEYWORDS = ["OUT", "QUESTIONABLE", "DOUBTFUL", "AVAILABLE", "INJURY", "RULED OUT", "EXPECTED TO MISS"]
OUTPUT_FILE = 'data/injury_news.json'
ACTOR_ID = "CJdippxWmn9uRfooo"

class NewsMonitor:
    def __init__(self):
        if not APIFY_API_KEY:
            raise ValueError("APIFY_API_KEY not found in .env")
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not found in .env")
            
        self.apify = ApifyClient(APIFY_API_KEY)
        self.openai = OpenAI(api_key=OPENAI_API_KEY)
        self.bot = CourtVisionBot()
        
    def fetch_tweets(self):
        """Fetch latest tweets from target handles"""
        print(f"📡 Fetching latest tweets from {TARGET_HANDLES}...")
        
        # Input for Apify Actor
        # Using parameters provided by user for CJdippxWmn9uRfooo
        search_queries = [f"from:{handle}" for handle in TARGET_HANDLES]
        
        run_input = {
            "searchTerms": search_queries,
            "maxItems": 20,
            "sort": "Latest",
            "lang": "en",
            "filter:replies": False,
            "filter:nativeretweets": False,
            "include:nativeretweets": False
        }
        
        try:
            # Run Actor
            run = self.apify.actor(ACTOR_ID).call(run_input=run_input)
            
            # Fetch Results
            dataset_items = self.apify.dataset(run["defaultDatasetId"]).list_items().items
            print(f"✅ Retrieved {len(dataset_items)} tweets.")
            return dataset_items
            
        except Exception as e:
            print(f"❌ Error fetching tweets: {e}")
            return []

    def filter_tweets(self, tweets):
        """Filter tweets for injury keywords"""
        relevant_tweets = []
        for t in tweets:
            text = t.get('text', t.get('full_text', '')).upper()
            # Check keywords
            if any(k in text for k in KEYWORDS):
                relevant_tweets.append(t)
                
        print(f"🔍 Filtered down to {len(relevant_tweets)} relevant injury tweets.")
        return relevant_tweets

    def parse_with_llm(self, tweet_text):
        """Use LLM to extract structured injury data"""
        prompt = f"""
        Extract NBA injury information from this tweet. 
        Return ONLY a JSON object with these keys:
        - player: Full Name (string)
        - team: Full Team Name (e.g. Los Angeles Lakers, Boston Celtics) (string)
        - status: One of [OUT, DOUBTFUL, QUESTIONABLE, AVAILABLE] (string)
        - confidence: HIGH or LOW (is it a confirmed report?) (string)
        
        Tweet: "{tweet_text}"
        
        If no specific player injury is mentioned, return {{ "status": "NONE" }}.
        """
        
        try:
            response = self.openai.chat.completions.create(
                model="gpt-4o", # Or gpt-3.5-turbo
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0
            )
            
            content = response.choices[0].message.content
            return json.loads(content)
            
        except Exception as e:
            print(f"⚠️ LLM Parse Error: {e}")
            return {"status": "ERROR"}

    async def process_tweets(self):
        # 1. Fetch
        tweets = self.fetch_tweets()
        if not tweets:
            return
            
        # 2. Filter
        relevant = self.filter_tweets(tweets)
        
        # 3. Parse & Accumulate
        news_buffer = []
        print("🧠 Parsing with LLM...")
        
        # Define max age (24 hours)
        MAX_AGE_HOURS = 24
        now = datetime.now(timezone.utc)
        
        for t in relevant:
            text = t.get('text', t.get('full_text', ''))
            created_at_str = t.get('createdAt', t.get('created_at', ''))
            tweet_id = t.get('id', t.get('id_str', ''))
            
            # Parse date (Twitter API usually returns ISO 8601 or similar)
            try:
                # Try standard Twitter format "Fri Nov 29 22:57:50 +0000 2024"
                try:
                    tweet_date = datetime.strptime(created_at_str, '%a %b %d %H:%M:%S %z %Y')
                except ValueError:
                    # Fallback to ISO format
                    tweet_date = datetime.fromisoformat(created_at_str.replace('Z', '+00:00'))
                
                # Check age
                age_hours = (now - tweet_date).total_seconds() / 3600
                if age_hours > MAX_AGE_HOURS:
                    print(f"  ⏳ Skipping old tweet ({age_hours:.1f}h old): {text[:30]}...")
                    continue
                    
            except Exception as e:
                print(f"  ⚠️ Could not parse date '{created_at_str}': {e}")
                continue
            
            # Check if alert already sent
            if check_alert_sent(tweet_id):
                print(f"  ⏭️ Alert already sent for tweet {tweet_id}. Skipping.")
                continue

            parsed = self.parse_with_llm(text)
            
            if parsed.get('status') in ['OUT', 'DOUBTFUL', 'QUESTIONABLE', 'AVAILABLE']:
                player_name = parsed['player']
                team_name = parsed['team']
                
                # 🧠 Database Lookup for Team Name
                # If LLM returned NONE or we just want to be sure, check DB
                db_team = get_player_team(player_name)
                if db_team:
                    print(f"  ✅ Found team in DB: {player_name} -> {db_team}")
                    team_name = db_team
                elif team_name == 'NONE':
                    print(f"  ⚠️ Team not found in DB or Tweet for {player_name}")
                
                # Convert abbreviation to full team name
                team_full_name = get_full_team_name(team_name)
                
                # 🛡️ Filter: Check if team is playing today
                # We load active_players.json to get the list of teams playing today
                active_teams = set()
                try:
                    if os.path.exists('data/active_players.json'):
                        with open('data/active_players.json', 'r') as f:
                            data = json.load(f)
                            # Extract teams from players dict
                            for p_info in data.get('players', {}).values():
                                if isinstance(p_info, list):
                                    for game in p_info:
                                        active_teams.add(game.get('home_team'))
                                        active_teams.add(game.get('away_team'))
                except Exception as e:
                    print(f"  ⚠️ Could not load active teams: {e}")

                # If we have active teams data, filter by it
                if active_teams:
                    # Fuzzy match or direct match
                    if team_full_name not in active_teams:
                        # Try to see if it matches any active team partially
                        # (Simple check)
                        is_playing = False
                        for at in active_teams:
                            if at and team_full_name and (at in team_full_name or team_full_name in at):
                                is_playing = True
                                team_full_name = at # Normalize to the active team name
                                break
                        
                        if not is_playing:
                            print(f"  🛑 Skipping alert: {team_full_name} is not playing today.")
                            continue
                
                print(f"  👉 Detected: {player_name} ({team_full_name}) is {parsed['status']}")
                
                # Construct Tweet URL
                # Apify usually provides 'url' or 'twitterUrl', but if not, we build it.
                tweet_url = t.get('url', t.get('twitterUrl', f"https://twitter.com/x/status/{tweet_id}"))
                
                news_item = {
                    'date': created_at_str,
                    'raw_text': text,
                    'player': player_name,
                    'team': team_full_name,
                    'status': parsed['status'],
                    'confidence': parsed['confidence'],
                    'url': tweet_url
                }
                news_buffer.append(news_item)
                
                # Send Telegram Alert
                print("  🔔 Sending Telegram Alert...")
                await self.bot.send_alert(news_item)
                
                # Mark as sent
                save_sent_alert(tweet_id)
        
        # 4. Save
        if news_buffer:
            with open(OUTPUT_FILE, 'w') as f:
                json.dump(news_buffer, f, indent=2)
            print(f"💾 Saved {len(news_buffer)} injury reports to {OUTPUT_FILE}")
        else:
            print("No new injury reports found.")

    def run(self):
        asyncio.run(self.process_tweets())

if __name__ == "__main__":
    monitor = NewsMonitor()
    monitor.run()
