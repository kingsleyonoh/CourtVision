"""
Database setup module for CourtVision.
Initializes SQLite database with SQLAlchemy ORM.
"""

from sqlalchemy import create_engine, event, Column, Integer, String, Float, Boolean, DateTime, JSON, Index
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime, timezone
import os

Base = declarative_base()


def _utc_now():
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def configure_sqlite_engine(engine):
    """Apply safe SQLite PRAGMAs (busy timeout and WAL mode for file DBs)."""
    @event.listens_for(engine, 'connect')
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute('PRAGMA busy_timeout=30000')
            cursor.execute('PRAGMA foreign_keys=ON')
            cursor.execute('PRAGMA journal_mode=WAL')
        except Exception:
            # In-memory or read-only SQLite DBs may reject journal_mode=WAL
            pass
        finally:
            cursor.close()
    return engine

class GamesLog(Base):
    """Player game logs with composite primary key"""
    __tablename__ = 'games_log'
    
    PlayerID = Column(Integer, primary_key=True)
    GameID = Column(String, primary_key=True)
    PlayerName = Column(String, nullable=False)
    Team = Column(String, nullable=False)
    Opponent = Column(String, nullable=False)
    GameDate = Column(DateTime, nullable=False)
    Minutes = Column(Float, nullable=False)
    PTS = Column(Integer, default=0)
    REB = Column(Integer, default=0)
    AST = Column(Integer, default=0)
    FGA = Column(Integer, default=0)
    FTA = Column(Integer, default=0)
    Status = Column(String, default='ACTIVE')  # ACTIVE or INACTIVE
    Is_Home = Column(Boolean, nullable=False)
    Rest_Days = Column(Integer, default=0)
    
    __table_args__ = (
        Index('idx_player_game', 'PlayerID', 'GameID'),
        Index('idx_game_date', 'GameDate'),
    )


class OddsLog(Base):
    """Historical odds data from The Odds API"""
    __tablename__ = 'odds_log'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    GameID = Column(String, nullable=False)
    PlayerID = Column(Integer, nullable=False)
    PlayerName = Column(String, nullable=False)
    Market = Column(String, nullable=False)  # player_points, player_rebounds, player_assists
    Line = Column(Float, nullable=False)
    Odds = Column(Integer, nullable=False)  # American odds format
    Bookmaker = Column(String, nullable=False)
    Timestamp = Column(DateTime, nullable=False)
    
    __table_args__ = (
        Index('idx_odds_lookup', 'GameID', 'PlayerID', 'Market', 'Timestamp'),
    )


class ScenarioCache(Base):
    """Pre-computed injury/rest scenarios"""
    __tablename__ = 'scenario_cache'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    GameDate = Column(DateTime, nullable=False)
    Trigger = Column(String, nullable=False)  # e.g., "Embiid OUT"
    Scenario_Data = Column(JSON, nullable=False)  # {affected_players, missing_usage_*, timestamp}
    Created_At = Column(DateTime, default=_utc_now)
    
    __table_args__ = (
        Index('idx_scenario_date', 'GameDate'),
    )


class BacktestLogs(Base):
    """Backtest results tracking"""
    __tablename__ = 'backtest_logs'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    Date = Column(DateTime, nullable=False)
    Player = Column(String, nullable=False)
    Market = Column(String, nullable=False)
    Scenario = Column(String, nullable=True)
    Bet_Line = Column(Float, nullable=False)
    Bet_Type = Column(String, nullable=False)  # OVER or UNDER
    Odds = Column(Integer, nullable=False)
    Realized_Line = Column(Float, nullable=False)  # Actual performance
    Result = Column(String, nullable=False)  # WIN or LOSS
    PnL = Column(Float, nullable=False)
    CLV_Beat = Column(Float, nullable=True)  # Closing Line Value difference
    Edge = Column(Float, nullable=True)  # Our calculated edge
    
    __table_args__ = (
        Index('idx_backtest_date', 'Date'),
    )


class PredictionsLog(Base):
    """Store all daily predictions for historical tracking"""
    __tablename__ = 'predictions_log'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_date = Column(DateTime, nullable=False)
    player_name = Column(String, nullable=False)
    team = Column(String, nullable=False)
    opponent = Column(String, nullable=False)
    scenario = Column(String, nullable=False)  # 'base' or injury scenario description
    predicted_minutes = Column(Float, nullable=False)
    predicted_pts = Column(Float, nullable=False)
    predicted_reb = Column(Float, nullable=False)
    predicted_ast = Column(Float, nullable=False)
    play_probability = Column(Float, nullable=True)
    created_at = Column(DateTime, default=_utc_now)
    
    __table_args__ = (
        Index('idx_prediction_date', 'prediction_date'),
        Index('idx_prediction_player_date', 'player_name', 'prediction_date'),
    )


class BettingSheetLog(Base):
    """Store generated bet sheets for historical tracking"""
    __tablename__ = 'betting_sheet_log'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    bet_date = Column(DateTime, nullable=False)
    player_name = Column(String, nullable=False)
    team = Column(String, nullable=False)
    market = Column(String, nullable=False)  # player_points, player_rebounds, player_assists
    bet_type = Column(String, nullable=False)  # OVER or UNDER
    our_line = Column(Float, nullable=False)
    bookmaker_line = Column(Float, nullable=True)
    edge = Column(Float, nullable=False)
    confidence = Column(Float, nullable=True)
    scenario = Column(String, nullable=True)
    portfolio = Column(String, nullable=False)  # 'Selected' or 'All'
    created_at = Column(DateTime, default=_utc_now)
    
    __table_args__ = (
        Index('idx_bet_date', 'bet_date'),
        Index('idx_bet_player_date', 'player_name', 'bet_date'),
    )


class PaperTradingResults(Base):
    """Store paper trading outcomes for P&L tracking"""
    __tablename__ = 'paper_trading_results'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    bet_date = Column(DateTime, nullable=False)
    settlement_date = Column(DateTime, nullable=False)
    player_name = Column(String, nullable=False)
    team = Column(String, nullable=False)
    market = Column(String, nullable=False)
    bet_type = Column(String, nullable=False)  # OVER or UNDER
    line = Column(Float, nullable=False)
    odds = Column(Integer, nullable=False)
    actual_result = Column(Float, nullable=True)
    outcome = Column(String, nullable=False)  # WIN, LOSS, PUSH, VOID
    pnl = Column(Float, nullable=False)
    stake = Column(Float, nullable=False)
    portfolio = Column(String, nullable=False)  # 'Selected' or 'All'
    scenario_condition_met = Column(Boolean, nullable=True)
    scenario_condition_note = Column(String, nullable=True)
    created_at = Column(DateTime, default=_utc_now)
    
    __table_args__ = (
        Index('idx_settlement_date', 'settlement_date'),
        Index('idx_paper_trade_player_date', 'player_name', 'bet_date'),
    )


class NewsLog(Base):
    """Store injury news history"""
    __tablename__ = 'news_log'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    fetch_date = Column(DateTime, nullable=False)
    player_name = Column(String, nullable=False)
    team = Column(String, nullable=False)
    status = Column(String, nullable=False)  # OUT, DOUBTFUL, QUESTIONABLE, AVAILABLE
    confidence = Column(String, nullable=False)  # HIGH, LOW
    raw_text = Column(String, nullable=True)
    source = Column(String, nullable=True)  # Tweet author or source
    created_at = Column(DateTime, default=_utc_now)
    
    __table_args__ = (
        Index('idx_news_fetch_date', 'fetch_date'),
        Index('idx_news_player', 'player_name', 'fetch_date'),
    )


class SentAlerts(Base):
    """Track sent alerts to prevent duplicates"""
    __tablename__ = 'sent_alerts'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    tweet_id = Column(String, unique=True, nullable=False)
    created_at = Column(DateTime, default=_utc_now)
    
    __table_args__ = (
        Index('idx_sent_tweet_id', 'tweet_id'),
    )


class PlayerTeams(Base):
    """Current team mapping for players (Source of Truth)"""
    __tablename__ = 'player_teams'
    
    player_name = Column(String, primary_key=True)
    team = Column(String, nullable=False)
    updated_at = Column(DateTime, default=_utc_now)



def init_database(db_path='data/courtvision.db'):
    """
    Initialize the SQLite database with all tables.
    
    Args:
        db_path: Path to SQLite database file
        
    Returns:
        engine, Session: SQLAlchemy engine and session maker
    """
    # Create data directory if it doesn't exist
    parent_dir = os.path.dirname(db_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    
    # Create engine with busy timeout for concurrent access
    engine = configure_sqlite_engine(
        create_engine(f'sqlite:///{db_path}', echo=False, connect_args={'timeout': 30})
    )
    
    # Create all tables
    Base.metadata.create_all(engine)
    
    # Create session maker
    Session = sessionmaker(bind=engine)
    
    print(f"✓ Database initialized at {db_path}")
    print(f"✓ Created tables: {', '.join(Base.metadata.tables.keys())}")
    
    return engine, Session


if __name__ == '__main__':
    # Run standalone to initialize database
    engine, Session = init_database()
    
    # Verify tables
    from sqlalchemy import inspect
    inspector = inspect(engine)
    
    print("\n--- Schema Verification ---")
    for table_name in inspector.get_table_names():
        print(f"\nTable: {table_name}")
        columns = inspector.get_columns(table_name)
        for col in columns:
            print(f"  - {col['name']}: {col['type']}")
        
        # Check indexes
        indexes = inspector.get_indexes(table_name)
        if indexes:
            print(f"  Indexes:")
            for idx in indexes:
                print(f"    - {idx['name']}: {idx['column_names']}")
