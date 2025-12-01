"""
Pytest configuration for CourtVision tests.
Sets up paths and fixtures for all tests.
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
