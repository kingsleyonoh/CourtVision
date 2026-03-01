
import asyncio
import sys
import os
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

# Add src to path
sys.path.append('src')

from news_monitor import NewsMonitor

async def test_impact_integration():
    print("🧪 Testing News + Prediction Integration...")
    
    # Mock the bot to avoid sending real messages (or we can let it send to verify visual)
    # Let's let it send if configured, but we want to see the impact data in the log.
    
    monitor = NewsMonitor()
    
    # Mock fetch_tweets to return a specific injury
    fake_tweet = {
        'text': "LeBron James (LAL) is OUT tonight vs Pelicans due to foot soreness.",
        'created_at': datetime.now(timezone.utc).strftime('%a %b %d %H:%M:%S +0000 %Y'),
        'id': '123456789',
        'url': 'https://twitter.com/test/status/123456789'
    }
    
    monitor.fetch_tweets = MagicMock(return_value=[fake_tweet])
    
    # Mock Apify client to avoid errors if used elsewhere
    monitor.apify = MagicMock()
    
    # Mock OpenAI to return parsed status
    # We need to mock the response structure
    mock_response = MagicMock()
    mock_response.choices[0].message.content = '{"player": "LeBron James", "team": "Los Angeles Lakers", "status": "OUT", "confidence": "HIGH"}'
    monitor.openai.chat.completions.create = MagicMock(return_value=mock_response)
    
    # Mock ScenarioEngine.analyze_impact return value with DETAILED stats
    # We need to mock the engine instance that NewsMonitor creates
    # Since NewsMonitor creates it internally, we need to patch the class or the instance after creation
    # But wait, NewsMonitor lazy loads it.
    
    # Let's patch the ScenarioEngine class where it is defined
    with patch('src.generate_scenarios.ScenarioEngine') as MockEngine:
        mock_instance = MockEngine.return_value
        mock_instance.analyze_impact.return_value = [
            {
                'player': 'Austin Reaves',
                'pts_base': 15.0, 'pts_inj': 19.2, 'pts_diff': 4.2,
                'reb_base': 4.0, 'reb_inj': 4.5, 'reb_diff': 0.5,
                'ast_base': 5.0, 'ast_inj': 6.5, 'ast_diff': 1.5,
                'total_impact': 6.2,
                'bets': ['OVER 15.5 PTS (Proj: 19.2)', 'OVER 5.5 AST (Proj: 6.5)']
            },
            {
                'player': 'Anthony Davis',
                'pts_base': 25.0, 'pts_inj': 28.1, 'pts_diff': 3.1,
                'reb_base': 12.0, 'reb_inj': 14.0, 'reb_diff': 2.0,
                'ast_base': 3.0, 'ast_inj': 3.2, 'ast_diff': 0.2,
                'total_impact': 5.3,
                'bets': ['OVER 26.5 PTS (Proj: 28.1)']
            }
        ]
        
        # Run process_tweets
        print("  ▶️ Running process_tweets with fake LeBron OUT tweet...")
        await monitor.process_tweets()
    
    print("✅ Test Complete. Check logs for '⚡ Impact Analysis' and Telegram for alert.")

if __name__ == "__main__":
    asyncio.run(test_impact_integration())
