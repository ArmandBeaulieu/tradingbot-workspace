"""
Configuration Module for Crypto Trading Bot
Manages all configuration parameters and environment variables
"""

import os
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Main configuration class"""
    
    # Coinbase API
    COINBASE_API_KEY = os.getenv('COINBASE_API_KEY', '')
    COINBASE_API_SECRET = os.getenv('COINBASE_API_SECRET', '')
    
    # Trading Mode
    TRADING_MODE = os.getenv('TRADING_MODE', 'paper')  # 'paper' or 'live'
    SPOT_ENABLED = os.getenv('SPOT_ENABLED', 'true').lower() == 'true'
    FUTURES_ENABLED = os.getenv('FUTURES_ENABLED', 'false').lower() == 'true'
    
    # Database
    DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///trading_bot.db')
    
    # Risk Management
    MAX_POSITION_SIZE = float(os.getenv('MAX_POSITION_SIZE', '0.1'))
    MAX_DAILY_LOSS = float(os.getenv('MAX_DAILY_LOSS', '0.05'))
    STOP_LOSS_PERCENT = float(os.getenv('STOP_LOSS_PERCENT', '0.02'))
    TAKE_PROFIT_PERCENT = float(os.getenv('TAKE_PROFIT_PERCENT', '0.06'))
    
    # Model Configuration
    MODEL_RETRAIN_INTERVAL = int(os.getenv('MODEL_RETRAIN_INTERVAL', '24'))
    PREDICTION_CONFIDENCE_THRESHOLD = float(os.getenv('PREDICTION_CONFIDENCE_THRESHOLD', '0.65'))
    
    # Logging
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FILE = os.getenv('LOG_FILE', 'logs/trading_bot.log')
    
    # Trading Pairs
    CRYPTO_PAIRS = [
        'BTC-USD',
        'ETH-USD',
        'SOL-USD',
        'AVAX-USD',
        'MATIC-USD',
        'LINK-USD',
        'UNI-USD',
        'AAVE-USD',
    ]
    
    # Feature Engineering
    TECHNICAL_INDICATORS = [
        'SMA_10', 'SMA_20', 'SMA_50', 'SMA_200',
        'EMA_12', 'EMA_26',
        'RSI_14',
        'MACD', 'MACD_signal', 'MACD_hist',
        'BB_upper', 'BB_middle', 'BB_lower',
        'ATR_14',
        'ADX_14',
        'OBV',
        'VWAP',
        'Stoch_K', 'Stoch_D',
    ]
    
    # LSTM Model Parameters
    LSTM_LOOKBACK = 60  # 60 candles lookback
    LSTM_UNITS = [128, 64, 32]
    LSTM_DROPOUT = 0.2
    LSTM_EPOCHS = 100
    LSTM_BATCH_SIZE = 32
    
    # CNN Model Parameters
    CNN_LOOKBACK = 50
    CNN_FILTERS = [64, 128, 64]
    CNN_KERNEL_SIZE = 3
    
    # Reinforcement Learning Parameters
    RL_ALGORITHM = 'PPO'  # PPO, A2C, or DDPG
    RL_LEARNING_RATE = 0.0003
    RL_GAMMA = 0.99
    RL_TRAINING_TIMESTEPS = 100000
    
    # Data Parameters
    CANDLE_INTERVAL = '1h'  # 1m, 5m, 15m, 1h, 4h, 1d
    HISTORICAL_DAYS = 365
    
    # Backtesting
    BACKTEST_START_DATE = '2023-01-01'
    BACKTEST_END_DATE = '2024-01-01'
    INITIAL_CAPITAL = 10000.0
    
    @classmethod
    def validate(cls):
        """Validate configuration"""
        if not cls.COINBASE_API_KEY or not cls.COINBASE_API_SECRET:
            raise ValueError("Coinbase API credentials not set")
        
        if cls.TRADING_MODE not in ['paper', 'live']:
            raise ValueError("TRADING_MODE must be 'paper' or 'live'")
        
        return True


# Spot Trading Specific Config
class SpotConfig:
    """Configuration for Spot Trading"""
    MIN_ORDER_SIZE = {
        'BTC-USD': 0.001,
        'ETH-USD': 0.01,
        'SOL-USD': 0.1,
    }
    
    TRADING_FEE = 0.006  # 0.6% fee
    SLIPPAGE = 0.001  # 0.1% slippage estimate


# Futures Trading Specific Config
class FuturesConfig:
    """Configuration for Futures Trading"""
    MAX_LEVERAGE = 3
    DEFAULT_LEVERAGE = 2
    MARGIN_RATIO = 0.02  # 2% maintenance margin
    
    TRADING_FEE_MAKER = 0.0002  # 0.02%
    TRADING_FEE_TAKER = 0.0005  # 0.05%
    
    FUNDING_RATE_INTERVAL = 8  # hours


# Model Paths
class ModelPaths:
    """Model file paths"""
    BASE_DIR = 'models'
    
    LSTM_MODEL = f'{BASE_DIR}/lstm_price_predictor.h5'
    CNN_MODEL = f'{BASE_DIR}/cnn_pattern_detector.h5'
    RL_MODEL = f'{BASE_DIR}/rl_trading_agent.zip'
    
    SCALER = f'{BASE_DIR}/feature_scaler.pkl'
    LABEL_ENCODER = f'{BASE_DIR}/label_encoder.pkl'
    
    @classmethod
    def ensure_directories(cls):
        """Create model directories if they don't exist"""
        os.makedirs(cls.BASE_DIR, exist_ok=True)
