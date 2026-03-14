"""
Main entry point for the CTMC Network Reliability Analysis.
"""

import sys
import os

# Add project root to path for clean imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.analysis import run_all


if __name__ == '__main__':
    run_all()
