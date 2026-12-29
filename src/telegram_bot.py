"""
CourtVision Telegram Bot 🤖
Handles sending real-time alerts to a Telegram channel or user.
"""

import os
import sys
import asyncio
import argparse
from datetime import datetime, timezone
from telegram import Bot
from telegram.error import TelegramError
from dotenv import load_dotenv
try:
    from src.security_utils import escape_telegram_markdown, sanitize_error, validate_outbound_url
except ImportError:
    from security_utils import escape_telegram_markdown, sanitize_error, validate_outbound_url

# Load environment variables
load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID')

class CourtVisionBot:
    def __init__(self):
        self.chat_id = TELEGRAM_CHAT_ID
        if not TELEGRAM_BOT_TOKEN:
            print("⚠️ TELEGRAM_BOT_TOKEN not found in .env")
            self.bot = None
        else:
            self.bot = Bot(token=TELEGRAM_BOT_TOKEN)

    async def get_chat_id(self):
        """
        Auto-discover Chat ID by checking recent updates.
        Requires the user to have sent a message to the bot.
        """
        if self.chat_id:
            return self.chat_id

        if not self.bot:
            return None

        print("🔍 Attempting to auto-discover Chat ID...")
        try:
            updates = await self.bot.get_updates()
            if updates:
                # Get the chat ID from the most recent message
                last_update = updates[-1]
                chat_id = last_update.effective_chat.id
                print(f"✅ Found Chat ID: {chat_id}")
                self.chat_id = str(chat_id)
                return self.chat_id
            else:
                print("⚠️ No updates found. Please send a message to the bot first.")
                return None
        except Exception as e:
            print(f"❌ Error getting updates: {sanitize_error(e)}")
            return None

    async def send_alert(self, news_item):
        """
        Send a formatted injury alert.
        
        Args:
            news_item: Dict with keys [player, team, status, confidence, raw_text, url, date]
        """
        if not self.bot:
            return False

        # Format the message
        status_emoji = {
            'OUT': '❌',
            'DOUBTFUL': '🤔',
            'QUESTIONABLE': '❓',
            'AVAILABLE': '✅'
        }.get(news_item.get('status', ''), 'ℹ️')

        # Format Date to UTC
        utc_now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')

        player_txt = escape_telegram_markdown(news_item.get('player', 'Unknown'))
        team_txt = escape_telegram_markdown(news_item.get('team', 'Unknown'))
        status_txt = escape_telegram_markdown(news_item.get('status', 'Unknown'))
        confidence_txt = escape_telegram_markdown(news_item.get('confidence', 'LOW'))

        msg = (
            f"{status_emoji} *INJURY ALERT*\n\n"
            f"*Player:* {player_txt}\n"
            f"*Team:* {team_txt}\n"
            f"*Status:* {status_txt}\n"
            f"*Confidence:* {confidence_txt}\n"
            f"*Time:* {utc_now}\n"
        )
        
        # Add Impact Analysis if available
        impact_data = news_item.get('impact_analysis', [])
        if impact_data:
            msg += "\n⚡ *Impact Analysis:*\n"
            for impact in impact_data:
                p_name = escape_telegram_markdown(impact['player'])
                
                # Helper to format change: "15.0 -> 19.2 PTS (+4.2)"
                def fmt_change(base, inj, diff, label):
                    if diff > 0.5:
                        return f"{base:.1f} -> {inj:.1f} {label} (+{diff:.1f})"
                    return None

                changes = []
                c_pts = fmt_change(impact.get('pts_base', 0), impact.get('pts_inj', 0), impact['pts_diff'], "PTS")
                c_reb = fmt_change(impact.get('reb_base', 0), impact.get('reb_inj', 0), impact['reb_diff'], "REB")
                c_ast = fmt_change(impact.get('ast_base', 0), impact.get('ast_inj', 0), impact['ast_diff'], "AST")
                
                if c_pts: changes.append(c_pts)
                if c_reb: changes.append(c_reb)
                if c_ast: changes.append(c_ast)
                
                if changes:
                    # Join with newlines for readability if multiple stats
                    stats_str = ", ".join(changes)
                    msg += f"📈 *{p_name}*: {stats_str}\n"
                
                # Add Betting Recommendations
                bets = impact.get('bets', [])
                for bet in bets:
                    msg += f"   💰 *Bet:* {escape_telegram_markdown(bet)}\n"
        
        raw_url = news_item.get('url', '')
        safe_url = ''
        if raw_url:
            try:
                validated = validate_outbound_url(raw_url, allow_http=True)
                if '(' not in validated and ')' not in validated:
                    safe_url = validated
            except ValueError:
                safe_url = ''
        if safe_url:
            msg += f"\n🔗 [View Tweet]({safe_url})"

        # Use Markdown parsing for links
        return await self.send_message(msg, parse_mode='Markdown')

    async def send_message(self, text, parse_mode=None):
        """Send a generic message"""
        if not self.bot:
            return False

        chat_id = await self.get_chat_id()
        if not chat_id:
            print("❌ Cannot send message: No Chat ID found.")
            return False

        try:
            await self.bot.send_message(chat_id=chat_id, text=text, parse_mode=parse_mode)
            return True
        except TelegramError as e:
            print(f"❌ Telegram Error: {sanitize_error(e)}")
            return False

def run_test():
    """Run a test to verify bot configuration"""
    print("🤖 Starting Telegram Bot Test...")
    
    bot = CourtVisionBot()
    
    if not bot.bot:
        print("❌ Bot not initialized (missing token).")
        return

    async def _test():
        print("1. Checking Chat ID...")
        chat_id = await bot.get_chat_id()
        
        if chat_id:
            print(f"   Chat ID: {chat_id}")
            print("2. Sending Test Message...")
            success = await bot.send_message("🔔 This is a test message from CourtVision!")
            if success:
                print("   ✅ Message sent successfully!")
            else:
                print("   ❌ Failed to send message.")
        else:
            print("   ❌ Could not find Chat ID. Send a message to the bot and try again.")

    asyncio.run(_test())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='CourtVision Telegram Bot')
    parser.add_argument('--test', action='store_true', help='Run connection test')
    args = parser.parse_args()

    if args.test:
        run_test()
    else:
        print("Use --test to verify connection.")
