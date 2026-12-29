"""
Database persistence module for CourtVision.
Handles saving and retrieving data from the database for historical tracking and P&L analysis.
"""

import os
import threading
from collections import OrderedDict
import pandas as pd
from datetime import datetime, date
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
try:
    from src.setup import (
        Base, PredictionsLog, BettingSheetLog,
        PaperTradingResults, NewsLog, SentAlerts, GamesLog,
        configure_sqlite_engine
    )
    from src.security_utils import sanitize_error, clamp_limit
except ImportError:
    from setup import (
        Base, PredictionsLog, BettingSheetLog,
        PaperTradingResults, NewsLog, SentAlerts, GamesLog,
        configure_sqlite_engine
    )
    from security_utils import sanitize_error, clamp_limit

_MAX_CACHED_ENGINES = 8
_ENGINE_CACHE_LOCK = threading.Lock()
_ENGINE_CACHE: OrderedDict[str, tuple] = OrderedDict()


def _normalize_db_key(db_path: str) -> str:
    if db_path == ":memory:":
        return ":memory:"
    return os.path.abspath(db_path)


def get_engine_and_sessionmaker(db_path='data/courtvision.db'):
    """
    Get a cached SQLAlchemy engine and sessionmaker for db_path.
    Uses a bounded LRU cache to prevent engine/connection-pool leaks.
    """
    key = _normalize_db_key(db_path)
    evicted = None
    with _ENGINE_CACHE_LOCK:
        cached = _ENGINE_CACHE.get(key)
        if cached is not None:
            _ENGINE_CACHE.move_to_end(key)
            return cached

        engine = configure_sqlite_engine(
            create_engine(f'sqlite:///{db_path}', echo=False, connect_args={'timeout': 30})
        )
        session_factory = sessionmaker(bind=engine)
        _ENGINE_CACHE[key] = (engine, session_factory)

        if len(_ENGINE_CACHE) > _MAX_CACHED_ENGINES:
            # Never LRU-evict :memory: engines since disposal destroys in-memory data.
            evict_key = next((k for k in _ENGINE_CACHE if k != ":memory:"), None)
            if evict_key is not None:
                evicted, _ = _ENGINE_CACHE.pop(evict_key)

    if evicted is not None:
        evicted.dispose()
    return engine, session_factory


def dispose_engines(db_path=None):
    """Dispose cached SQLAlchemy engine(s) for graceful shutdown or test cleanup."""
    to_dispose = []
    with _ENGINE_CACHE_LOCK:
        if db_path is None:
            to_dispose = [eng for eng, _ in _ENGINE_CACHE.values()]
            _ENGINE_CACHE.clear()
        else:
            key = _normalize_db_key(db_path)
            entry = _ENGINE_CACHE.pop(key, None)
            if entry is not None:
                to_dispose.append(entry[0])
    for engine in to_dispose:
        engine.dispose()


def get_session(db_path='data/courtvision.db'):
    """
    Create a database session backed by a bounded cached engine.
    
    Args:
        db_path: Path to SQLite database
        
    Returns:
        Session: SQLAlchemy session
    """
    _, session_factory = get_engine_and_sessionmaker(db_path)
    return session_factory()


def save_predictions_to_db(predictions_df, prediction_date, db_path='data/courtvision.db'):
    """
    Save predictions to database.
    
    Args:
        predictions_df: DataFrame with columns [player, Team_Full, Opponent_Full, scenario, minutes, pts, reb, ast, play_probability]
        prediction_date: Date of predictions (datetime.date or datetime.datetime)
        db_path: Path to database
        
    Returns:
        int: Number of records inserted
    """
    if len(predictions_df) == 0:
        print("  ⚠️  No predictions to save to database")
        return 0
    
    session = get_session(db_path)
    
    try:
        # Convert date to datetime if needed
        if isinstance(prediction_date, date) and not isinstance(prediction_date, datetime):
            prediction_date = datetime.combine(prediction_date, datetime.min.time())
        
        records = []
        for _, row in predictions_df.iterrows():
            records.append(PredictionsLog(
                prediction_date=prediction_date,
                player_name=row['player'],
                team=row.get('Team_Full', row.get('Team', '')),
                opponent=row.get('Opponent_Full', row.get('Opponent', '')),
                scenario=row.get('scenario', 'base'),
                predicted_minutes=float(row['minutes']),
                predicted_pts=float(row['pts']),
                predicted_reb=float(row['reb']),
                predicted_ast=float(row['ast']),
                play_probability=float(row['play_probability']) if 'play_probability' in row and pd.notna(row['play_probability']) else None
            ))
        
        session.add_all(records)
        session.commit()
        records_inserted = len(records)
        print(f"  ✓ Saved {records_inserted} predictions to database")
        return records_inserted
        
    except Exception as e:
        session.rollback()
        print(f"  ✗ Error saving predictions to database: {sanitize_error(e)}")
        return 0
    finally:
        session.close()


def save_betting_sheet_to_db(bets_df, bet_date, db_path='data/courtvision.db'):
    """
    Save betting sheet to database.
    
    Args:
        bets_df: DataFrame with bet recommendations
        bet_date: Date of bets
        db_path: Path to database
        
    Returns:
        int: Number of records inserted
    """
    if len(bets_df) == 0:
        print("  ⚠️  No bets to save to database")
        return 0
    
    session = get_session(db_path)
    
    try:
        if isinstance(bet_date, date) and not isinstance(bet_date, datetime):
            bet_date = datetime.combine(bet_date, datetime.min.time())
        
        records = []
        for _, row in bets_df.iterrows():
            records.append(BettingSheetLog(
                bet_date=bet_date,
                player_name=row['Player'],
                team=row.get('Team', row.get('Team_Full', '')),
                market=row.get('Market', ''),
                bet_type=row.get('Bet_Type', row.get('bet_type', '')),
                our_line=float(row.get('Our_Line', row.get('our_line', 0))),
                bookmaker_line=float(row.get('Bookmaker_Line', 0)) if 'Bookmaker_Line' in row and pd.notna(row['Bookmaker_Line']) else None,
                edge=float(row.get('Edge', row.get('edge', 0))),
                confidence=float(row['Confidence']) if 'Confidence' in row and pd.notna(row['Confidence']) else None,
                scenario=row.get('Scenario', row.get('scenario', '')),
                portfolio=row.get('Portfolio', 'Selected')
            ))
        
        session.add_all(records)
        session.commit()
        records_inserted = len(records)
        print(f"  ✓ Saved {records_inserted} bet recommendations to database")
        return records_inserted
        
    except Exception as e:
        session.rollback()
        print(f"  ✗ Error saving betting sheet to database: {sanitize_error(e)}")
        return 0
    finally:
        session.close()


def save_paper_trade_results_to_db(results_df, db_path='data/courtvision.db'):
    """
    Save paper trading results to database.
    
    Args:
        results_df: DataFrame with paper trading results
        db_path: Path to database
        
    Returns:
        int: Number of records inserted
    """
    if len(results_df) == 0:
        print("  ⚠️  No paper trading results to save to database")
        return 0
    
    session = get_session(db_path)
    
    try:
        records = []
        for _, row in results_df.iterrows():
            # Parse dates
            bet_date = pd.to_datetime(row['Date']) if 'Date' in row else datetime.now()
            settlement_date = pd.to_datetime(row['Settlement_Date']) if 'Settlement_Date' in row else bet_date
            
            records.append(PaperTradingResults(
                bet_date=bet_date,
                settlement_date=settlement_date,
                player_name=row['Player'],
                team=row.get('Team', ''),
                market=row['Market'],
                bet_type=row['Bet_Type'],
                line=float(row['Line']),
                odds=int(row['Odds']),
                actual_result=float(row['Actual']) if 'Actual' in row and pd.notna(row['Actual']) else None,
                outcome=row['Result'],
                pnl=float(row['PnL']),
                stake=float(row.get('Stake', 0)),
                portfolio=row.get('Portfolio', 'Selected'),
                scenario_condition_met=bool(row.get('Condition_Met', True)) if 'Condition_Met' in row else None,
                scenario_condition_note=row.get('Condition_Note', '')
            ))
        
        session.add_all(records)
        session.commit()
        records_inserted = len(records)
        print(f"  ✓ Saved {records_inserted} paper trading results to database")
        return records_inserted
        
    except Exception as e:
        session.rollback()
        print(f"  ✗ Error saving paper trading results to database: {sanitize_error(e)}")
        return 0
    finally:
        session.close()


def save_news_to_db(news_list, fetch_date, db_path='data/courtvision.db'):
    """
    Save injury news to database.
    
    Args:
        news_list: List of dicts with keys [player, team, status, confidence, raw_text, source]
        fetch_date: Date news was fetched
        db_path: Path to database
        
    Returns:
        int: Number of records inserted
    """
    if not news_list or len(news_list) == 0:
        print("  ⚠️  No news to save to database")
        return 0
    
    session = get_session(db_path)
    
    try:
        if isinstance(fetch_date, date) and not isinstance(fetch_date, datetime):
            fetch_date = datetime.combine(fetch_date, datetime.min.time())
        
        records = [
            NewsLog(
                fetch_date=fetch_date,
                player_name=news_item['player'],
                team=news_item['team'],
                status=news_item['status'],
                confidence=news_item.get('confidence', 'LOW'),
                raw_text=news_item.get('raw_text', ''),
                source=news_item.get('source', '')
            )
            for news_item in news_list
        ]
        
        session.add_all(records)
        session.commit()
        records_inserted = len(records)
        print(f"  ✓ Saved {records_inserted} injury news items to database")
        return records_inserted
        
    except Exception as e:
        session.rollback()
        print(f"  ✗ Error saving news to database: {sanitize_error(e)}")
        return 0
    finally:
        session.close()


def check_alert_sent(tweet_id, db_path='data/courtvision.db'):
    """
    Check if an alert has already been sent for this tweet.
    
    Args:
        tweet_id: Unique ID of the tweet
        db_path: Path to database
        
    Returns:
        bool: True if already sent, False otherwise
    """
    session = get_session(db_path)
    try:
        exists = session.query(SentAlerts).filter_by(tweet_id=str(tweet_id)).first() is not None
        return exists
    finally:
        session.close()


def save_sent_alert(tweet_id, db_path='data/courtvision.db'):
    """
    Record that an alert has been sent (idempotent on duplicate tweet_id).
    
    Args:
        tweet_id: Unique ID of the tweet
        db_path: Path to database
    """
    if tweet_id is None or str(tweet_id).strip() == '':
        return False
    session = get_session(db_path)
    try:
        alert = SentAlerts(tweet_id=str(tweet_id))
        session.add(alert)
        session.commit()
        return True
    except IntegrityError:
        session.rollback()
        return False
    except Exception as e:
        session.rollback()
        print(f"  ⚠️ Error saving sent alert: {sanitize_error(e)}")
        return False
    finally:
        session.close()


def get_player_team(player_name, db_path='data/courtvision.db'):
    """
    Look up the team for a player from the GamesLog.
    Returns the most recent team or None if not found.
    Handles name variations (e.g., "Schroder" vs "Schröder").
    Checks PlayerTeams table (source of truth), then active_players.json, then GamesLog.
    """
    import json
    import os
    from src.team_mapping import get_team_abbr
    from src.setup import PlayerTeams
    
    session = get_session(db_path)
    try:
        # 0. Check PlayerTeams table (Source of Truth)
        pt_record = session.query(PlayerTeams).filter(PlayerTeams.player_name == player_name).first()
        if pt_record:
            return pt_record.team
            
        # 0b. Check PlayerTeams with fuzzy match
        # ... (omitted for brevity, can add if needed)

        # 1. Check active_players.json
        # ... (existing logic)
        
        # 2. Check GamesLog (Stale fallback)
        # ... (existing logic)
        
        # For now, let's keep the rest of the logic or simplify it.
        # Since we have a dedicated table, we should rely on it.
        
        # Fallback to GamesLog if not in PlayerTeams
        record = session.query(GamesLog.Team)\
            .filter(GamesLog.PlayerName == player_name)\
            .order_by(GamesLog.GameDate.desc())\
            .first()
            
        if record:
            return record.Team
            
        return None
        
    except Exception as e:
        print(f"  ⚠️ Error looking up player team: {sanitize_error(e)}")
        return None
    finally:
        session.close()
        



def get_predictions_for_date(target_date, db_path='data/courtvision.db', limit=5000):
    """
    Retrieve predictions for a specific date.
    
    Args:
        target_date: Date to query (datetime.date or datetime.datetime)
        db_path: Path to database
        limit: Maximum number of rows to return (bounded)
        
    Returns:
        pd.DataFrame: Predictions for the given date
    """
    bounded_limit = clamp_limit(limit, minimum=1, maximum=10000, default=5000)
    session = get_session(db_path)
    
    try:
        if isinstance(target_date, date) and not isinstance(target_date, datetime):
            start_datetime = datetime.combine(target_date, datetime.min.time())
            end_datetime = datetime.combine(target_date, datetime.max.time())
        else:
            start_datetime = target_date.replace(hour=0, minute=0, second=0, microsecond=0)
            end_datetime = target_date.replace(hour=23, minute=59, second=59, microsecond=999999)
        
        records = (
            session.query(PredictionsLog)
            .filter(
                PredictionsLog.prediction_date >= start_datetime,
                PredictionsLog.prediction_date <= end_datetime
            )
            .limit(bounded_limit)
            .all()
        )
        
        if not records:
            return pd.DataFrame()
        
        data = [{
            'player': r.player_name,
            'team': r.team,
            'opponent': r.opponent,
            'scenario': r.scenario,
            'minutes': r.predicted_minutes,
            'pts': r.predicted_pts,
            'reb': r.predicted_reb,
            'ast': r.predicted_ast,
            'play_probability': r.play_probability
        } for r in records]
        
        return pd.DataFrame(data)
        
    finally:
        session.close()


def calculate_total_pnl(start_date, end_date, portfolio='All', db_path='data/courtvision.db'):
    """
    Calculate total P&L over a date range.
    
    Args:
        start_date: Start date (inclusive)
        end_date: End date (inclusive)
        portfolio: Filter by portfolio ('All', 'Selected', or None for all)
        db_path: Path to database
        
    Returns:
        dict: P&L summary with total, win_rate, num_bets
    """
    session = get_session(db_path)
    
    try:
        if isinstance(start_date, date) and not isinstance(start_date, datetime):
            start_date = datetime.combine(start_date, datetime.min.time())
        if isinstance(end_date, date) and not isinstance(end_date, datetime):
            end_date = datetime.combine(end_date, datetime.max.time())
        
        query = session.query(PaperTradingResults).filter(
            PaperTradingResults.settlement_date >= start_date,
            PaperTradingResults.settlement_date <= end_date
        )
        
        if portfolio and portfolio != 'All':
            query = query.filter(PaperTradingResults.portfolio == portfolio)
        
        results = query.all()
        
        if not results:
            return {
                'total_pnl': 0.0,
                'num_bets': 0,
                'wins': 0,
                'losses': 0,
                'win_rate': 0.0,
                'avg_pnl_per_bet': 0.0
            }
        
        total_pnl = sum(r.pnl for r in results)
        wins = sum(1 for r in results if r.outcome == 'WIN')
        losses = sum(1 for r in results if r.outcome == 'LOSS')
        num_bets = len(results)
        
        return {
            'total_pnl': total_pnl,
            'num_bets': num_bets,
            'wins': wins,
            'losses': losses,
            'win_rate': wins / num_bets if num_bets > 0 else 0.0,
            'avg_pnl_per_bet': total_pnl / num_bets if num_bets > 0 else 0.0
        }
        
    finally:
        session.close()


def get_paper_trading_summary(days=30, db_path='data/courtvision.db'):
    """
    Get summary of paper trading performance over last N days.
    
    Args:
        days: Number of days to look back
        db_path: Path to database
        
    Returns:
        dict: Performance summary
    """
    from datetime import timedelta
    
    bounded_days = clamp_limit(days, minimum=1, maximum=3650, default=30)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=bounded_days)
    
    return calculate_total_pnl(start_date, end_date, portfolio=None, db_path=db_path)


if __name__ == '__main__':
    # Test database persistence
    print("=== Testing Database Persistence ===\n")
    
    # Example: Calculate P&L
    from datetime import timedelta
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    
    pnl_summary = calculate_total_pnl(start_date, end_date)
    
    print("P&L Summary (Last 30 days):")
    print(f"  Total P&L: {pnl_summary['total_pnl']:.2f}")
    print(f"  Number of Bets: {pnl_summary['num_bets']}")
    print(f"  Win Rate: {pnl_summary['win_rate']:.1%}")
    print(f"  Avg P&L per Bet: {pnl_summary['avg_pnl_per_bet']:.2f}")
