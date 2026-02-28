"""
Training Script - Train All ML Models
Standalone script to train LSTM, CNN, and RL models
"""

import sys
from datetime import datetime, timedelta
from loguru import logger

from config import Config, ModelPaths
from data_fetcher import CoinbaseDataFetcher
from feature_engineering import FeatureEngineer
from models_lstm import LSTMPricePredictor, LSTMClassifier
from models_cnn import CNNPatternDetector
from models_rl import RLTradingAgent


def main():
    """Train all models"""
    # Setup logging
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    
    logger.info("=" * 60)
    logger.info("ML MODEL TRAINING")
    logger.info("=" * 60)
    
    # Create directories
    ModelPaths.ensure_directories()
    
    # Initialize components
    fetcher = CoinbaseDataFetcher()
    engineer = FeatureEngineer()
    
    # Fetch data
    product_id = 'BTC-USD'
    end = datetime.utcnow()
    start = end - timedelta(days=365)
    # Prefer local CSV (full historical) if available
    import os
    local_path = os.path.join('data', f"{product_id.replace('/','-')}_1h.csv")
    if os.path.exists(local_path):
        logger.info(f"Loading local data file {local_path} for training (full range)")
        import pandas as pd
        df = pd.read_csv(local_path, parse_dates=['timestamp'])
        df.set_index('timestamp', inplace=True)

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
        logger.info(f"Fetching {product_id} data from {start.date()} to {end.date()}...")
        df = fetcher.get_historical_candles(product_id, start, end, 3600)
    
    if df.empty:
        logger.error("No data fetched. Exiting.")
        sys.exit(1)
    
    logger.success(f"Fetched {len(df)} candles")
    
    # Engineer features
    logger.info("Engineering features...")
    df_features = engineer.engineer_all_features(df, include_labels=True)
    feature_cols = engineer.get_feature_importance_names()
    
    logger.success(f"Created {len(df_features.columns)} features")
    
    # Split data
    split_idx = int(len(df_features) * 0.8)
    train_df = df_features.iloc[:split_idx]
    val_df = df_features.iloc[split_idx:]
    
    logger.info(f"Train: {len(train_df)}, Validation: {len(val_df)}")
    
    # Train LSTM Predictor
    logger.info("\n" + "=" * 60)
    logger.info("Training LSTM Price Predictor")
    logger.info("=" * 60)
    
    lstm_pred = LSTMPricePredictor()
    lstm_pred.train(train_df, feature_cols[:30], validation_split=0.2)
    lstm_pred.save()
    
    # Train LSTM Classifier
    logger.info("\n" + "=" * 60)
    logger.info("Training LSTM Classifier")
    logger.info("=" * 60)
    
    lstm_clf = LSTMClassifier()
    lstm_clf.train(train_df, feature_cols[:30], target_col='Signal', validation_split=0.2)
    lstm_clf.save(ModelPaths.LSTM_MODEL.replace('.h5', '_classifier.h5'))
    
    # Train CNN
    logger.info("\n" + "=" * 60)
    logger.info("Training CNN Pattern Detector")
    logger.info("=" * 60)
    
    cnn = CNNPatternDetector()
    cnn.train(train_df, feature_cols[:25], validation_split=0.2)
    cnn.save()
    
    # Train RL Agent
    logger.info("\n" + "=" * 60)
    logger.info("Training RL Agent (this may take a while...)")
    logger.info("=" * 60)
    
    rl_agent = RLTradingAgent(algorithm='PPO')
    rl_agent.train(train_df, val_df, total_timesteps=100000)
    rl_agent.save()
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.success("ALL MODELS TRAINED SUCCESSFULLY!")
    logger.info("=" * 60)
    logger.info(f"Models saved to: {ModelPaths.BASE_DIR}/")
    logger.info("\nYou can now run the trading bot:")
    logger.info("  python main.py spot --mode paper")
    logger.info("  python main.py futures --mode paper")


if __name__ == "__main__":
    main()
