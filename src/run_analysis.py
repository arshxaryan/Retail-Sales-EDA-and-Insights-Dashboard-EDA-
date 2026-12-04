"""
Command-line runner for the retail EDA.

Usage
-----
    python src/run_analysis.py
    python src/run_analysis.py --data "C:/path/to/my_superstore.csv"
    python src/run_analysis.py --no-save

Outputs are written to data/processed/ and outputs/.
"""

from pathlib import Path
import sys

# Allow `python src/run_analysis.py` to import the sibling module directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from retail_pipeline import main

if __name__ == "__main__":
    main()
