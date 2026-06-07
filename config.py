"""
Configuration settings for the AI-Powered Financial Analysis Platform

STUDENT TASK:
- Review all configuration settings
- Modify paths if needed for your system
- Add any additional configuration you need
- DO NOT hardcode sensitive information (API keys, passwords)
"""

import os

# ============================================================================
# PROJECT PATHS
# ============================================================================
PROJECT_ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR=os.path.join(PROJECT_ROOT,"data")

STOCK_DATA_DIR=os.path.join(DATA_DIR,"stock_data")
PROCESSED_DATA_DIR=os.path.join(DATA_DIR,"processed")
MODEL_DIR=os.path.join(DATA_DIR,"models")

DEFAULT_TICKERS=[
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "TSLA",

]
DEFAULT_START_DATE="2020-01-01"

MA_WINDOWS=[7,30,90]
RSI_WINDOW=14
VOLATILITY_WINDOW=30

LOOKBACK_DAYS=30
FORECAST_DAYS=7

GBT_MAX_ITER=100
GBT_MAX_DEPTH=5
GBT_LEARNING_RATE=0.1

os.makedirs(STOCK_DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)