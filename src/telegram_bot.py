"""
CourtVision Telegram Bot 🤖
Handles sending real-time alerts to a Telegram channel or user.
"""

import os
import sys
import asyncio
import argparse
from datetime import datetime
from telegram import Bot
from telegram.error import TelegramError
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID')

class CourtVisionBot:
    def __init__(self):
        if not TELEGRAM_BOT_TOKEN:
            print("⚠️ TELEGRAM_BOT_TOKEN not found in .env")
            self.bot = None
        else:
            self.bot = Bot(token=TELEGRAM_BOT_TOKEN)
            self.chat_id = TELEGRAM_CHAT_ID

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
            print(f"❌ Error getting updates: {e}")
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
        try:
            raw_date = news_item.get('date', '')
            # Try parsing if it's a string, or use current time if missing
            # Assuming raw_date is the string from Twitter API we saw earlier
            # But let's just use current UTC time for the "Alert Time" to be safe and clear
            utc_now = datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')
        except:
            utc_now = "Unknown Time"

        message = (
            f"{status_emoji} **INJURY ALERT**\n\n"
            f"**Player:** {news_item.get('player')}\n"
            f"**Team:** {news_item.get('team')}\n"
            f"**Status:** {news_item.get('status')}\n"
            f"**Confidence:** {news_item.get('confidence')}\n"
            f"**Time:** {utc_now}\n\n"
            f"🔗 [View Tweet]({news_item.get('url')})"
        )

        # Use Markdown parsing for links
        return await self.send_message(message, parse_mode='Markdown')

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
            print(f"❌ Telegram Error: {e}")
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
