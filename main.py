"""
CourtVision Main Entry Point
Unified CLI orchestrator for all pipelines: training, prediction, news monitoring, and paper trading.

Usage:
    python main.py --predict              # Daily prediction pipeline
    python main.py --full                 # Complete daily pipeline (news + predict + paper-trade)
    python main.py --retrain              # Weekly model retraining
    python main.py --paper-trade          # Process paper trading results
    python main.py --news                 # Fetch injury news
    python main.py --date 2025-12-01      # Run for specific date
    python main.py --force --verbose      # Force re-run with verbose logging
"""

import sys
import os
import argparse
import json
from datetime import datetime, date
from pathlib import Path

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.pipeline_config import create_default_config, PipelineConfig
from src.database_persistence import (
    save_predictions_to_db, save_betting_sheet_to_db,
    save_paper_trade_results_to_db, save_news_to_db,
    get_paper_trading_summary, dispose_engines
)
from src.security_utils import sanitize_error, sanitize_csv_dataframe, close_http_session


class PipelineOrchestrator:
    """Orchestrates execution of CourtVision pipelines"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.execution_log = []
        self.start_time = datetime.now()
        
    def log(self, message: str, level: str = 'INFO'):
        """Log a message to console and execution log with secret redaction."""
        safe_message = sanitize_error(message)
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = f"[{timestamp}] [{level}] {safe_message}"
        
        print(log_entry)
        self.execution_log.append(log_entry)
        
        # Also write to file using UTF-8 to avoid Windows cp1252 crashes
        with open(self.config.execution_log, 'a', encoding='utf-8') as f:
            f.write(log_entry + '\n')
    
    def check_skip(self, output_file: str, pipeline_name: str) -> bool:
        """Check if we should skip this pipeline based on existing output"""
        if self.config.force_rerun:
            return False
        
        if os.path.exists(output_file):
            self.log(f"Output already exists: {output_file}", 'INFO')
            self.log(f"Skipping {pipeline_name}. Use --force to re-run.", 'INFO')
            return True
        
        return False
    
    def run_news_pipeline(self) -> dict:
        """Run news monitoring pipeline"""
        self.log("=" * 80, 'INFO')
        self.log("STARTING NEWS PIPELINE", 'INFO')
        self.log("=" * 80, 'INFO')
        
        try:
            # Validate configuration
            is_valid, error_msg = self.config.validate_for_pipeline('news')
            if not is_valid:
                self.log(f"Configuration validation failed: {error_msg}", 'ERROR')
                self.log("Skipping news pipeline", 'WARNING')
                return {'status': 'skipped', 'reason': error_msg}
            
            # Import and run news_monitor
            # Import and run news_monitor
            from src.news_monitor import NewsMonitor
            
            # Update PlayerTeams table if possible (to ensure correct team names in alerts)
            try:
                self.log("Updating PlayerTeams table for news alerts...", 'INFO')
                from src.populate_teams import populate_teams
                populate_teams()
                self.log("PlayerTeams table updated", 'INFO')
            except Exception as e:
                self.log(f"Could not update PlayerTeams: {e}", 'WARNING')
            
            monitor = NewsMonitor()
            monitor.run()
            
            # Load the saved news for database persistence
            if os.path.exists(self.config.injury_news_file):
                with open(self.config.injury_news_file, 'r') as f:
                    news_data = json.load(f)
                
                # Save to database
                fetch_date = self.config.target_date or datetime.now()
                save_news_to_db(news_data, fetch_date, self.config.db_path)
                
                self.log(f"News pipeline completed: {len(news_data)} items", 'INFO')
                return {'status': 'success', 'news_count': len(news_data), 'data': news_data}
            else:
                self.log("No news file generated", 'WARNING')
                return {'status': 'success', 'news_count': 0, 'data': []}
            
        except Exception as e:
            self.log(f"News pipeline failed: {e}", 'ERROR')
            return {'status': 'error', 'error': str(e)}
    
    def run_retrain_pipeline(self) -> dict:
        """Run model retraining pipeline (weekly maintenance)"""
        self.log("=" * 80, 'INFO')
        self.log("STARTING RETRAINING PIPELINE (Weekly Maintenance)", 'INFO')
        self.log("=" * 80, 'INFO')
        
        try:
            # Step 1: Ingest data (full current + last season)
            self.log("Step 1/4: Ingesting NBA data (current + last season)...", 'INFO')
            from src.ingest import fetch_nba_game_logs, ingest_to_database
            from nba_api.stats.library.parameters import SeasonType
            
            # Fetch current season
            current_season_logs = fetch_nba_game_logs(season='2024-25', cache=False)
            self.log(f"  Fetched {len(current_season_logs)} games from 2024-25 season", 'INFO')
            
            # Fetch last season
            last_season_logs = fetch_nba_game_logs(season='2023-24', cache=True)
            self.log(f"  Fetched {len(last_season_logs)} games from 2023-24 season", 'INFO')
            
            # Ingest both to database
            ingest_to_database(current_season_logs, db_path=self.config.db_path)
            ingest_to_database(last_season_logs, db_path=self.config.db_path)
            
            # Step 2: Train minutes models
            self.log("Step 2/4: Training minutes prediction models...", 'INFO')
            from src.train_minutes import (
                prepare_minutes_data, train_will_play_classifier,
                train_minutes_regressor, save_models
            )
            from src.features import build_training_features
            
            features_df = build_training_features()
            X, y_class, y_reg, train_mask = prepare_minutes_data(features_df)
            
            classifier, class_metrics = train_will_play_classifier(X, y_class)
            regressor, reg_metrics = train_minutes_regressor(X, y_reg, train_mask)
            
            save_models(classifier, regressor, self.config.models_dir)
            self.log("  Minutes models trained and saved", 'INFO')
            
            # Step 3: Train stats model
            self.log("Step 3/4: Training stats prediction model...", 'INFO')
            from src.train_stats import (
                prepare_stats_data, train_stats_model, save_stats_model
            )
            
            X_stats, y_stats = prepare_stats_data(features_df)
            stats_model, stats_metrics = train_stats_model(X_stats, y_stats)
            save_stats_model(stats_model, self.config.models_dir)
            self.log("  Stats model trained and saved", 'INFO')
            
            # Step 4: Log metrics
            self.log("Step 4/4: Logging training metrics...", 'INFO')
            metrics_summary = {
                'date': datetime.now().isoformat(),
                'classifier': class_metrics,
                'regressor': reg_metrics,
                'stats': stats_metrics
            }
            
            with open(self.config.training_log, 'a', encoding='utf-8') as f:
                f.write(json.dumps(metrics_summary, indent=2) + '\n')
            
            self.log("Retraining pipeline completed successfully", 'INFO')
            return {'status': 'success', 'metrics': metrics_summary}
            
        except Exception as e:
            self.log(f"Retraining pipeline failed: {e}", 'ERROR')
            import traceback
            self.log(traceback.format_exc(), 'ERROR')
            return {'status': 'error', 'error': str(e)}
    
    def run_predict_pipeline(self) -> dict:
        """Run prediction pipeline (daily operation)"""
        self.log("=" * 80, 'INFO')
        self.log("STARTING PREDICTION PIPELINE (Daily Operation)", 'INFO')
        self.log("=" * 80, 'INFO')
        
        try:
            # Validate configuration
            is_valid, error_msg = self.config.validate_for_pipeline('predict')
            if not is_valid:
                self.log(f"Configuration validation failed: {error_msg}", 'ERROR')
                return {'status': 'error', 'error': error_msg}
            
            # Check if we should skip
            predictions_file = self.config.get_dated_filename('predictions')
            if self.check_skip(predictions_file, 'predict'):
                return {'status': 'skipped', 'reason': 'outputs exist'}
            
            # Step 1: Ingest latest data
            self.log("Step 1/6: Ingesting latest NBA games...", 'INFO')
            from src.ingest import fetch_nba_game_logs, ingest_to_database
            
            recent_logs = fetch_nba_game_logs(season='2024-25', cache=False)
            ingest_to_database(recent_logs, db_path=self.config.db_path)
            self.log(f"  Ingested {len(recent_logs)} recent games", 'INFO')
            
            # Step 2: Fetch active players
            self.log("Step 2/6: Fetching active players from TheOddsAPI...", 'INFO')
            from src.fetch_active_players import get_all_active_players, save_active_players
            
            active_players = get_all_active_players()
            if active_players:
                save_active_players(active_players, self.config.active_players_file)
                self.log(f"  Found {len(active_players)} active players", 'INFO')
                
                # Update PlayerTeams table (Source of Truth)
                self.log("  Updating PlayerTeams table...", 'INFO')
                from src.populate_teams import populate_teams
                populate_teams()
                self.log("  PlayerTeams table updated", 'INFO')
            else:
                self.log("  No active players found", 'WARNING')
            
            # Step 3: Generate scenarios and predictions
            self.log("Step 3/6: Generating predictions and scenarios...", 'INFO')
            from src.generate_scenarios import ScenarioEngine
            
            engine = ScenarioEngine(db_path=self.config.db_path)
            engine.run_live_predictions()
            self.log("  Predictions generated", 'INFO')
            
            # Step 4: Filter to active players
            self.log("Step 4/6: Filtering to active players...", 'INFO')
            from src.filter_predictions import load_active_players, filter_predictions
            import pandas as pd
            
            active_set = load_active_players(self.config.active_players_file)
            predictions_df = filter_predictions(
                predictions_file,
                active_set,
                self.config.get_dated_filename('betting_sheet')
            )
            
            # Step 5: Generate bet sheet
            self.log("Step 5/6: Generating bet sheet with odds comparison...", 'INFO')
            from src.generate_bet_sheet import fetch_player_props, calculate_edges
            
            props_data = fetch_player_props()
            edges_df = calculate_edges(predictions_df, props_data)
            
            # Save bet sheets
            final_bets_file = self.config.get_dated_filename('final_bets')
            all_bets_file = self.config.get_dated_filename('all_bets')
            
            if len(edges_df) > 0:
                # Save top bets as final (with CSV formula-injection neutralization)
                final_bets = edges_df.head(20)
                sanitize_csv_dataframe(final_bets).to_csv(final_bets_file, index=False)
                sanitize_csv_dataframe(edges_df).to_csv(all_bets_file, index=False)
                
                self.log(f"  Generated {len(final_bets)} final bets, {len(edges_df)} total", 'INFO')
            
            # Step 6: Save to database
            self.log("Step 6/6: Saving to database...", 'INFO')
            target_date = self.config.target_date or datetime.now().date()
            
            save_predictions_to_db(predictions_df, target_date, self.config.db_path)
            if len(edges_df) > 0:
                save_betting_sheet_to_db(edges_df, target_date, self.config.db_path)
            
            self.log("Prediction pipeline completed successfully", 'INFO')
            return {
                'status': 'success',
                'predictions_count': len(predictions_df),
                'bets_count': len(edges_df) if len(edges_df) > 0 else 0
            }
            
        except Exception as e:
            self.log(f"Prediction pipeline failed: {e}", 'ERROR')
            import traceback
            self.log(traceback.format_exc(), 'ERROR')
            return {'status': 'error', 'error': str(e)}
    
    def run_paper_trade_pipeline(self) -> dict:
        """Run paper trading pipeline"""
        self.log("=" * 80, 'INFO')
        self.log("STARTING PAPER TRADING PIPELINE", 'INFO')
        self.log("=" * 80, 'INFO')
        
        try:
            # Import and run paper trader
            from src.paper_trade import PaperTrader, LOG_FILE
            import pandas as pd
            
            trader = PaperTrader()
            trader.run()
            
            # Load the paper trading log and save recent results to database
            if os.path.exists(LOG_FILE):
                log_df = pd.read_csv(LOG_FILE)
                
                # Save to database (last 100 entries to avoid duplicates)
                recent_results = log_df.tail(100)
                save_paper_trade_results_to_db(recent_results, self.config.db_path)
                
                self.log(f"Paper trading pipeline completed", 'INFO')
                
                # Show summary
                summary = get_paper_trading_summary(days=30, db_path=self.config.db_path)
                self.log(f"  Last 30 days P&L: {summary['total_pnl']:.2f}", 'INFO')
                self.log(f"  Win Rate: {summary['win_rate']:.1%}", 'INFO')
                
                return {'status': 'success', 'summary': summary}
            else:
                self.log("No paper trading log found", 'WARNING')
                return {'status': 'success', 'summary': {}}
            
        except Exception as e:
            self.log(f"Paper trading pipeline failed: {e}", 'ERROR')
            import traceback
            self.log(traceback.format_exc(), 'ERROR')
            return {'status': 'error', 'error': str(e)}
    
    def run_full_pipeline(self) -> dict:
        """Run complete daily pipeline: news -> predict -> paper-trade"""
        self.log("=" * 80, 'INFO')
        self.log("STARTING FULL DAILY PIPELINE", 'INFO')
        self.log("=" * 80, 'INFO')
        
        results = {}
        
        # 1. News
        results['news'] = self.run_news_pipeline()
        
        # 2. Predict
        results['predict'] = self.run_predict_pipeline()
        
        # 3. Paper Trade
        results['paper_trade'] = self.run_paper_trade_pipeline()
        
        # Summary
        self.log("=" * 80, 'INFO')
        self.log("FULL PIPELINE SUMMARY", 'INFO')
        self.log("=" * 80, 'INFO')
        
        for pipeline, result in results.items():
            status = result.get('status', 'unknown')
            self.log(f"  {pipeline}: {status}", 'INFO')
        
        return results
    
    def print_summary(self):
        """Print execution summary"""
        execution_time = (datetime.now() - self.start_time).total_seconds()
        
        print("\n" + "=" * 80)
        print("EXECUTION SUMMARY")
        print("=" * 80)
        print(f"Start Time: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Duration: {execution_time:.1f}s")
        print(f"Log File: {self.config.execution_log}")
        print("=" * 80 + "\n")


def parse_arguments():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description='CourtVision Pipeline Orchestrator',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
   python main.py --predict              # Daily prediction pipeline
   python main.py --full                 # Complete daily pipeline
   python main.py --retrain              # Weekly model retraining
   python main.py --paper-trade          # Process paper trading results
   python main.py --predict --date 2025-11-30  # Run for specific date
   python main.py --predict --force --verbose  # Force re-run with verbose logging
    """
    )
    
    # Pipeline flags
    parser.add_argument('--retrain', action='store_true',
                        help='Run complete model retraining (weekly maintenance)')
    parser.add_argument('--predict', action='store_true',
                        help='Run prediction pipeline (daily operation)')
    parser.add_argument('--paper-trade', action='store_true',
                        help='Process paper trading results')
    parser.add_argument('--news', action='store_true',
                        help='Fetch and parse injury news')
    parser.add_argument('--full', action='store_true',
                        help='Run complete daily pipeline (news + predict + paper-trade)')
    
    # Options
    parser.add_argument('--date', type=str,
                        help='Target date (YYYY-MM-DD), default: today')
    parser.add_argument('--force', action='store_true',
                        help='Force re-run even if outputs exist')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose logging')
    
    return parser.parse_args()


def main():
    """Main entry point"""
    args = parse_arguments()
    
    # Parse target date
    target_date = None
    if args.date:
        try:
            target_date = datetime.strptime(args.date, '%Y-%m-%d')
        except ValueError:
            print(f"Error: Invalid date format '{args.date}'. Use YYYY-MM-DD")
            sys.exit(2)
    
    # Create configuration
    config = create_default_config(
        target_date=target_date,
        force=args.force,
        verbose=args.verbose
    )
    
    # Create orchestrator
    orchestrator = PipelineOrchestrator(config)
    
    # Determine which pipeline(s) to run
    if not any([args.retrain, args.predict, args.paper_trade, args.news, args.full]):
        print("Error: No pipeline specified. Use --help to see available options.")
        sys.exit(2)
    
    try:
        results = {}
        
        if args.full:
            results = orchestrator.run_full_pipeline()
        else:
            if args.news:
                results['news'] = orchestrator.run_news_pipeline()
            if args.retrain:
                results['retrain'] = orchestrator.run_retrain_pipeline()
            if args.predict:
                results['predict'] = orchestrator.run_predict_pipeline()
            if args.paper_trade:
                results['paper_trade'] = orchestrator.run_paper_trade_pipeline()
        
        # Print summary
        orchestrator.print_summary()
        
        # Determine exit code
        any_errors = any(r.get('status') == 'error' for r in results.values())
        any_success = any(r.get('status') == 'success' for r in results.values())
        
        if any_errors and not any_success:
            sys.exit(2)  # Critical failure
        elif any_errors:
            sys.exit(1)  # Partial failure
        else:
            sys.exit(0)  # Success
            
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\nFatal error: {sanitize_error(e)}")
        import traceback
        print(sanitize_error(traceback.format_exc()), file=sys.stderr)
        sys.exit(2)
    finally:
        # Graceful resource cleanup
        dispose_engines()
        close_http_session()


if __name__ == '__main__':
    main()
