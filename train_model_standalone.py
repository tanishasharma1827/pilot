#!/usr/bin/env python3
"""
Standalone script to train the trip cost prediction model.
Run this to generate a fresh model with new synthetic data.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from backend.cost_model.train_model import main

if __name__ == "__main__":
    print("="*60)
    print("TRIP COST PREDICTION MODEL TRAINER")
    print("="*60)
    main()