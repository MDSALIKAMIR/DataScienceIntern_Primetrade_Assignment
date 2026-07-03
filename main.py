"""
main.py
-------
Single entry point to run the full analysis pipeline end-to-end:
  raw CSVs -> cleaning -> merging -> metrics -> charts -> tables -> ML model

Usage:
    python main.py

Outputs are written to outputs/charts/, outputs/tables/, and printed to console.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from analysis import run_pipeline

if __name__ == "__main__":
    run_pipeline()
