"""
Pipeline configuration module for CourtVision.
Centralized configuration management for all pipelines.
"""

import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv
from datetime import datetime
try:
    from src.security_utils import validate_path_segment, validate_extension, resolve_contained_path
except ImportError:
    from security_utils import validate_path_segment, validate_extension, resolve_contained_path

# Load environment variables
load_dotenv()


@dataclass
class PipelineConfig:
    """Configuration for CourtVision pipelines"""
    
    # Database paths
    db_path: str = 'data/courtvision.db'
    
    # Data directories
    data_dir: str = 'data'
    models_dir: str = 'data/models'
    logs_dir: str = 'logs'
    cache_dir: str = 'data/cache'
    config_dir: str = 'config'
    
    # API Keys
    odds_api_key: Optional[str] = field(default_factory=lambda: os.getenv('ODDS_API_KEY'))
    apify_api_key: Optional[str] = field(default_factory=lambda: os.getenv('APIFY_API_KEY'))
    openai_api_key: Optional[str] = field(default_factory=lambda: os.getenv('OPENAI_API_KEY'))
    
    # File paths
    player_positions_file: str = 'config/player_positions.json'
    overrides_file: str = 'config/overrides.json'
    injury_news_file: str = 'data/injury_news.json'
    active_players_file: str = 'data/active_players.json'
    pipeline_state_file: str = 'data/pipeline_state.json'
    
    # Model paths
    will_play_classifier_path: str = 'data/models/minutes_classifier.pkl'
    minutes_regressor_path: str = 'data/models/minutes_regressor.pkl'
    stats_predictor_path: str = 'data/models/stats_predictor.pkl'
    
    # Logging
    execution_log: str = 'logs/execution.log'
    training_log: str = 'logs/training.log'
    ingestion_log: str = 'logs/ingestion.log'
    
    # Pipeline defaults
    target_date: Optional[datetime] = None  # None = today
    force_rerun: bool = False
    verbose: bool = False
    
    def __post_init__(self):
        """Validate configuration and create directories"""
        # Create necessary directories
        for directory in [self.data_dir, self.models_dir, self.logs_dir, 
                         self.cache_dir, self.config_dir]:
            os.makedirs(directory, exist_ok=True)
        
        # Validate critical API keys based on what's needed
        # (We won't fail here, just warn - let individual pipelines handle missing keys)
        
    def get_dated_filename(self, base_name: str, extension: str = 'csv', 
                          use_date: Optional[datetime] = None) -> str:
        """
        Generate a filename with date suffix contained inside self.data_dir.
        
        Args:
            base_name: Base filename (e.g., 'predictions')
            extension: File extension (default: 'csv')
            use_date: Date to use (default: target_date or today)
            
        Returns:
            str: Filename with date suffix (e.g., 'data/predictions_2025-12-01.csv')
        """
        safe_base = validate_path_segment(base_name, label='base_name')
        safe_ext = validate_extension(extension)
        date_to_use = use_date or self.target_date or datetime.now()
        date_str = date_to_use.strftime('%Y-%m-%d')
        filename = f"{safe_base}_{date_str}.{safe_ext}"
        # Enforce strict directory containment and block symlink escapes
        resolve_contained_path(self.data_dir, filename)
        return f"{self.data_dir}/{filename}"
    
    def check_api_keys(self, required_keys: list) -> tuple[bool, list]:
        """
        Check if required API keys are present.
        
        Args:
            required_keys: List of required key names ('odds_api', 'apify', 'openai')
            
        Returns:
            tuple: (all_present: bool, missing_keys: list)
        """
        missing = []
        
        key_mapping = {
            'odds_api': self.odds_api_key,
            'apify': self.apify_api_key,
            'openai': self.openai_api_key
        }
        
        for key_name in required_keys:
            if key_name in key_mapping and not key_mapping[key_name]:
                missing.append(key_name.upper() + '_API_KEY')
        
        return len(missing) == 0, missing
    
    def validate_for_pipeline(self, pipeline_name: str) -> tuple[bool, str]:
        """
        Validate configuration for a specific pipeline.
        
        Args:
            pipeline_name: Name of pipeline ('retrain', 'predict', 'news', 'paper_trade')
            
        Returns:
            tuple: (is_valid: bool, error_message: str)
        """
        # Check API keys based on pipeline
        if pipeline_name == 'predict':
            has_keys, missing = self.check_api_keys(['odds_api'])
            if not has_keys:
                return False, f"Missing API keys for predict pipeline: {', '.join(missing)}"
        
        elif pipeline_name == 'news':
            has_keys, missing = self.check_api_keys(['apify', 'openai'])
            if not has_keys:
                return False, f"Missing API keys for news pipeline: {', '.join(missing)}"
        
        # Check database exists for paper_trade
        if pipeline_name == 'paper_trade':
            if not os.path.exists(self.db_path):
                return False, f"Database not found: {self.db_path}. Run setup.py first."
        
        # Check models exist for predict
        if pipeline_name in ['predict', 'retrain']:
            # For retrain, we don't need existing models
            if pipeline_name == 'predict':
                required_models = [
                    self.will_play_classifier_path,
                    self.minutes_regressor_path,
                    self.stats_predictor_path
                ]
                missing_models = [m for m in required_models if not os.path.exists(m)]
                if missing_models:
                    return False, f"Missing trained models. Run --retrain first. Missing: {missing_models}"
        
        return True, ""


def create_default_config(target_date: Optional[datetime] = None, 
                         force: bool = False, 
                         verbose: bool = False) -> PipelineConfig:
    """
    Create a default pipeline configuration.
    
    Args:
        target_date: Target date for pipeline (None = today)
        force: Force re-run even if outputs exist
        verbose: Enable verbose logging
        
    Returns:
        PipelineConfig: Configured pipeline config
    """
    return PipelineConfig(
        target_date=target_date,
        force_rerun=force,
        verbose=verbose
    )


if __name__ == '__main__':
    # Test configuration
    print("=== Pipeline Configuration Test ===\n")
    
    config = create_default_config(verbose=True)
    
    print(f"Database path: {config.db_path}")
    print(f"Models directory: {config.models_dir}")
    print(f"Target date: {config.target_date or 'Today'}")
    
    # Test API key validation
    print("\n--- API Key Validation ---")
    for pipeline in ['predict', 'news', 'paper_trade']:
        is_valid, error = config.validate_for_pipeline(pipeline)
        status = "✓" if is_valid else "✗"
        message = "Valid" if is_valid else error
        print(f"{status} {pipeline}: {message}")
    
    # Test dated filename generation
    print("\n--- Dated Filenames ---")
    print(f"Predictions: {config.get_dated_filename('predictions')}")
    print(f"Betting sheet: {config.get_dated_filename('betting_sheet')}")
    print(f"Final bets: {config.get_dated_filename('final_bets')}")
