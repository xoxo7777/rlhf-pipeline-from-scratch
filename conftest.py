"""
Pytest configuration for the RLHF pipeline test suite.

Ensures the project root is on sys.path so that `src.*` imports resolve
correctly regardless of how pytest is invoked.
"""

import sys
from pathlib import Path

# Add the project root to sys.path
project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
