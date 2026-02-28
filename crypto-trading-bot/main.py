"""
Main Entry Point for Crypto Trading Bot
Elite algorithmic trading system for cryptocurrencies
"""

import argparse
import sys
from loguru import logger
from datetime import datetime

from config import Config, ModelPaths
from spot_trading_bot import SpotTradingBot
from futures_trading_bot import FuturesTradingBot


def setup_logging():
    """Configure logging"""
    logger.remove()  # Remove default handler
    
    # Console logging
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level=Config.LOG_LEVEL
    )
    
    # File logging
    logger.add(
        Config.LOG_FILE,
        rotation="1 day",
        retention="30 days",
        level=Config.LOG_LEVEL,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}"
    )
    
    logger.info("Logging configured")


def train_models():
    """Train all ML models"""
    logger.info("Starting model training...")
    
    from data_fetcher import CoinbaseDataFetcher
    from feature_engineering import FeatureEngineer
    from models_lstm import LSTMPricePredictor, LSTMClassifier
    from models_cnn import CNNPatternDetector
    from models_rl import RLTradingAgent
    from datetime import timedelta
    
    # Create model directories
    ModelPaths.ensure_directories()
    
    # Fetch training data
    fetcher = CoinbaseDataFetcher()
    engineer = FeatureEngineer()
    
    product_id = 'BTC-USD'  # Train on BTC
    end = datetime.utcnow()
    start = end - timedelta(days=365)  # 1 year of data
    
    logger.info(f"Fetching training data for {product_id}...")

    # Local CSV fallback (useful if API fetch fails)
    import os
    local_path = os.path.join('data', f"{product_id.replace('/','-')}_1h.csv")

    if os.path.exists(local_path):
        logger.info(f"Found local data file {local_path}, loading instead of API fetch")
        df = __import__('pandas').read_csv(local_path, parse_dates=['timestamp'], index_col='timestamp')

        # Normalize column names to expected OHLCV casing
        col_map = {}
        for c in df.columns:
            lc = c.lower()
            if lc == 'open':
                col_map[c] = 'Open'
            elif lc == 'high':
                col_map[c] = 'High'
            elif lc == 'low':
                col_map[c] = 'Low'
            elif lc == 'close':
                col_map[c] = 'Close'
            elif lc == 'volume':
                col_map[c] = 'Volume'
        if col_map:
            df = df.rename(columns=col_map)
    else:
        df = fetcher.get_historical_candles(product_id, start, end, 3600)
    
    if df.empty:
        logger.error("Failed to fetch training data")
        return False
    
    # Engineer features
    logger.info("Engineering features...")
    df_features = engineer.engineer_all_features(df, include_labels=True)
    feature_cols = engineer.get_feature_importance_names()
    
    # Split data
    split_idx = int(len(df_features) * 0.8)
    train_df = df_features.iloc[:split_idx]
    val_df = df_features.iloc[split_idx:]
    
    # Train LSTM Predictor
    logger.info("Training LSTM Price Predictor...")
    lstm_pred = LSTMPricePredictor()
    lstm_pred.train(train_df, feature_cols[:30])
    lstm_pred.save()
    
    # Train LSTM Classifier
    logger.info("Training LSTM Classifier...")
    lstm_clf = LSTMClassifier()
    lstm_clf.train(train_df, feature_cols[:30])
    lstm_clf.save()
    
    # Train CNN
    logger.info("Training CNN Pattern Detector...")
    cnn = CNNPatternDetector()
    cnn.train(train_df, feature_cols[:25])
    cnn.save()
    
    # Train RL Agent
    logger.info("Training RL Agent...")
    rl_agent = RLTradingAgent()
    rl_agent.train(train_df, val_df, total_timesteps=100000)
    rl_agent.save()
    
    logger.success("All models trained successfully!")
    return True


def run_spot_bot(mode: str, interval: int):
    """Run spot trading bot"""
    logger.info(f"Starting SPOT trading bot in {mode} mode...")
    
    bot = SpotTradingBot(mode=mode)
    bot.run(interval_hours=interval)


def run_futures_bot(mode: str, interval: int, leverage: int):
    """Run futures trading bot"""
    logger.info(f"Starting FUTURES trading bot in {mode} mode with {leverage}x leverage...")
    
    bot = FuturesTradingBot(mode=mode, leverage=leverage)
    bot.run(interval_hours=interval)


def backtest():
    """Run backtesting"""
    logger.info("Starting backtest...")
    
    from data_fetcher import CoinbaseDataFetcher
    from feature_engineering import FeatureEngineer
    from models_rl import RLTradingAgent
    from datetime import timedelta
    
    # Fetch test data
    fetcher = CoinbaseDataFetcher()
    engineer = FeatureEngineer()
    
    product_id = 'BTC-USD'
    end = datetime.utcnow()
    start = end - timedelta(days=180)
    # Prefer local CSV (use full hourly history if available)
    import os
    local_path = os.path.join('data', f"{product_id.replace('/','-')}_1h.csv")
    if os.path.exists(local_path):
        logger.info(f"Loading local data file {local_path} for backtest")
        import pandas as pd
        df = pd.read_csv(local_path, parse_dates=['timestamp'])
        df.set_index('timestamp', inplace=True)
        # Normalize columns
        col_map = {}
        for c in df.columns:
            lc = c.lower()
            if lc == 'open':
                col_map[c] = 'Open'
            elif lc == 'high':
                col_map[c] = 'High'
            elif lc == 'low':
                col_map[c] = 'Low'
            elif lc == 'close':
                col_map[c] = 'Close'
            elif lc == 'volume':
                col_map[c] = 'Volume'
        if col_map:
            df = df.rename(columns=col_map)
        # Trim to requested window
        df = df.loc[start:end]
    else:
        df = fetcher.get_historical_candles(product_id, start, end, 3600)
    df_features = engineer.engineer_all_features(df, include_labels=False)
    
    # Load and test RL agent
    agent = RLTradingAgent()
    agent.load()
    
    results = agent.backtest(df_features, initial_balance=10000)
    
    logger.info("Backtest Results:")
    logger.info(f"  Total Return: {results['total_return']:.2f}%")
    logger.info(f"  Total Profit: ${results['total_profit']:.2f}")
    logger.info(f"  Number of Trades: {results['num_trades']}")
    logger.info(f"  Final Balance: ${results['final_balance']:.2f}")
    
    return results


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Elite Crypto Trading Bot - ML-Powered Algorithmic Trading System"
    )
    
    parser.add_argument(
        'command',
        choices=['train', 'spot', 'futures', 'backtest', 'both'],
        help='Command to execute'
    )
    
    parser.add_argument(
        '--mode',
        choices=['paper', 'live'],
        default='paper',
        help='Trading mode (default: paper)'
    )
    
    parser.add_argument(
        '--interval',
        type=int,
        default=1,
        help='Trading interval in hours (default: 1)'
    )
    
    parser.add_argument(
        '--leverage',
        type=int,
        default=2,
        help='Leverage for futures trading (default: 2)'
    )
    
    args = parser.parse_args()
    
    # Setup
    setup_logging()
    
    logger.info("=" * 80)
    logger.info("ELITE CRYPTO TRADING BOT")
    logger.info("ML-Powered Algorithmic Trading System")
    logger.info("=" * 80)
    
    # Validate config
    try:
        Config.validate()
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        logger.error("Please set COINBASE_API_KEY and COINBASE_API_SECRET in .env file")
        sys.exit(1)
    
    # Execute command
    try:
        if args.command == 'train':
            success = train_models()
            sys.exit(0 if success else 1)
        
        elif args.command == 'spot':
            if not Config.SPOT_ENABLED:
                logger.error("SPOT trading is disabled in config")
                sys.exit(1)
            run_spot_bot(args.mode, args.interval)
        
        elif args.command == 'futures':
            if not Config.FUTURES_ENABLED:
                logger.error("FUTURES trading is disabled in config")
                sys.exit(1)
            run_futures_bot(args.mode, args.interval, args.leverage)
        
        elif args.command == 'both':
            logger.info("Running both SPOT and FUTURES bots...")
            # In production, you'd run these in separate processes/threads
            logger.error("Running both simultaneously not implemented. Please run in separate terminals.")
            sys.exit(1)
        
        elif args.command == 'backtest':
            backtest()
    
    except KeyboardInterrupt:
        logger.info("\nShutdown requested by user")
        sys.exit(0)
    
    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
