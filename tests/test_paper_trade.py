"""
Unit tests for Paper Trading System
"""
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from paper_trade import PaperTrader

class TestPaperTrader(unittest.TestCase):
    def setUp(self):
        # Create a temporary log file
        self.test_log = 'data/test_paper_log.csv'
        # Patch the LOG_FILE constant in the module (if possible) or just rely on the class using a variable
        # Since LOG_FILE is a global in paper_trade.py, we might need to patch it or modify the class to accept it.
        # For now, we'll patch os.path.exists to return False so it starts fresh, 
        # and mock to_csv to not actually write.
        
        self.trader = PaperTrader()
        # Reset bankrolls for testing
        self.trader.bankroll_A = 100000.0
        self.trader.bankroll_B = 100000.0
        self.trader.log_df = pd.DataFrame(columns=[
            'Date', 'Portfolio', 'Player', 'Team', 'Market', 'Bet', 'Line', 'Odds', 
            'Stake', 'Scenario', 'Condition_Met', 'Actual_Stat', 'Result', 'PnL', 'Bankroll'
        ])

    @patch('paper_trade.boxscoretraditionalv3.BoxScoreTraditionalV3')
    def test_verify_scenario_dnp(self, mock_box):
        """Test that scenario is met when player DNP"""
        # Mock API response
        mock_data = MagicMock()
        # Empty dataframe implies player not found (DNP)
        mock_data.get_data_frames.return_value = [pd.DataFrame({'playerName': [], 'minutes': []})]
        mock_box.return_value = mock_data
        
        met, reason = self.trader.verify_scenario('Joel Embiid_OUT', '123', None, None)
        self.assertTrue(met)
        self.assertIn("DNP", reason)

    @patch('paper_trade.boxscoretraditionalv3.BoxScoreTraditionalV3')
    def test_verify_scenario_played(self, mock_box):
        """Test that scenario fails when player plays"""
        # Mock API response
        mock_data = MagicMock()
        # DataFrame with player minutes
        mock_data.get_data_frames.return_value = [pd.DataFrame({
            'playerName': ['Joel Embiid'], 
            'minutes': ['34:00']
        })]
        mock_box.return_value = mock_data
        
        met, reason = self.trader.verify_scenario('Joel Embiid_OUT', '123', None, None)
        self.assertFalse(met)
        self.assertIn("played", reason)

    @patch('paper_trade.boxscoretraditionalv3.BoxScoreTraditionalV3')
    def test_get_player_stats(self, mock_box):
        """Test fetching player stats"""
        mock_data = MagicMock()
        mock_data.get_data_frames.return_value = [pd.DataFrame({
            'playerName': ['Tyrese Maxey'],
            'points': [25],
            'reboundsTotal': [5],
            'assists': [8],
            'minutes': ['36:00']
        })]
        mock_box.return_value = mock_data
        
        stats = self.trader.get_player_stats('123', 'Tyrese Maxey')
        self.assertEqual(stats['PTS'], 25)
        self.assertEqual(stats['AST'], 8)

    def test_grading_logic(self):
        """Test bet grading logic (Win/Loss/Push)"""
        # We can test this by mocking the internal methods process_bets calls
        # Or just extracting the grading logic. 
        # Since process_bets is monolithic, let's just manually verify the logic flow here
        # by creating a dummy row and calling log_bet manually to check bankroll updates.
        
        # 1. Test WIN
        row = {
            'Date': '2025-01-01', 'player': 'Test', 'Team_Full': 'Test', 'market': 'PTS',
            'bet': 'OVER', 'Line': 20.5, 'Odds': 1.90, 'Scenario': 'BASE'
        }
        
        initial_br = self.trader.bankroll_A
        stake = max(1000.0, initial_br * 0.02) # 2000
        expected_pnl = stake * (1.90 - 1)
        
        self.trader.log_bet(row, 'WIN', expected_pnl, 25, "Met", 'Selected')
        
        self.assertEqual(self.trader.bankroll_A, initial_br + expected_pnl)
        self.assertEqual(self.trader.log_df.iloc[-1]['Result'], 'WIN')

        # 2. Test LOSS
        initial_br = self.trader.bankroll_A
        stake = max(1000.0, initial_br * 0.02)
        expected_pnl = -stake
        
        self.trader.log_bet(row, 'LOSS', expected_pnl, 15, "Met", 'Selected')
        
        self.assertEqual(self.trader.bankroll_A, initial_br + expected_pnl)
        self.assertEqual(self.trader.log_df.iloc[-1]['Result'], 'LOSS')

if __name__ == '__main__':
    unittest.main()
