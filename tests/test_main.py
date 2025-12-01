"""
Unit tests for main.py orchestrator.
Tests CLI argument parsing and pipeline orchestration.
"""

import pytest
from unittest.mock import patch, MagicMock
from datetime import datetime

from main import parse_arguments, PipelineOrchestrator
from src.pipeline_config import create_default_config


def test_parse_arguments_predict():
    """Test parsing --predict flag"""
    with patch('sys.argv', ['main.py', '--predict']):
        args = parse_arguments()
        assert args.predict is True
        assert args.retrain is False
        assert args.full is False


def test_parse_arguments_full():
    """Test parsing --full flag"""
    with patch('sys.argv', ['main.py', '--full']):
        args = parse_arguments()
        assert args.full is True


def test_parse_arguments_retrain():
    """Test parsing --retrain flag"""
    with patch('sys.argv', ['main.py', '--retrain']):
        args = parse_arguments()
        assert args.retrain is True


def test_parse_arguments_date():
    """Test parsing --date flag"""
    with patch('sys.argv', ['main.py', '--predict', '--date', '2025-12-01']):
        args = parse_arguments()
        assert args.date == '2025-12-01'


def test_parse_arguments_force_verbose():
    """Test parsing --force and --verbose flags"""
    with patch('sys.argv', ['main.py', '--predict', '--force', '--verbose']):
        args = parse_arguments()
        assert args.force is True
        assert args.verbose is True


def test_orchestrator_initialization():
    """Test PipelineOrchestrator initialization"""
    config = create_default_config()
    orchestrator = PipelineOrchestrator(config)
    
    assert orchestrator.config == config
    assert isinstance(orchestrator.execution_log, list)
    assert len(orchestrator.execution_log) == 0


def test_orchestrator_logging():
    """Test orchestrator logging functionality"""
    config = create_default_config()
    orchestrator = PipelineOrchestrator(config)
    
    orchestrator.log("Test message", "INFO")
    
    assert len(orchestrator.execution_log) == 1
    assert "Test message" in orchestrator.execution_log[0]
    assert "INFO" in orchestrator.execution_log[0]


def test_check_skip_with_existing_file(tmp_path):
    """Test skip logic when output file exists"""
    config = create_default_config(force=False)
    orchestrator = PipelineOrchestrator(config)
    
    # Create a temporary file
    test_file = tmp_path / "test_output.csv"
    test_file.write_text("dummy content")
    
    should_skip = orchestrator.check_skip(str(test_file), "test_pipeline")
    
    assert should_skip is True


def test_check_skip_with_force(tmp_path):
    """Test skip logic with --force flag"""
    config = create_default_config(force=True)
    orchestrator = PipelineOrchestrator(config)
    
    # Create a temporary file
    test_file = tmp_path / "test_output.csv"
    test_file.write_text("dummy content")
    
    should_skip = orchestrator.check_skip(str(test_file), "test_pipeline")
    
    assert should_skip is False  # Should not skip with force=True


def test_check_skip_with_missing_file():
    """Test skip logic when output file doesn't exist"""
    config = create_default_config(force=False)
    orchestrator = PipelineOrchestrator(config)
    
    should_skip = orchestrator.check_skip("/nonexistent/file.csv", "test_pipeline")
    
    assert should_skip is False


def test_multiple_pipelines():
    """Test running multiple pipelines"""
    with patch('sys.argv', ['main.py', '--predict', '--paper-trade']):
        args = parse_arguments()
        assert args.predict is True
        assert args.paper_trade is True


def test_no_pipeline_specified():
    """Test error when no pipeline is specified"""
    # This would be handled in main(), not in parse_arguments()
    # Just verify that all flags default to False
    with patch('sys.argv', ['main.py']):
        args = parse_arguments()
        assert not any([args.predict, args.retrain, args.full, args.news, args.paper_trade])


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
