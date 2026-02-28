"""
Feature Engineering Module
Creates technical indicators and features for ML models
"""

import pandas as pd
import numpy as np
from typing import Dict, List
import ta
from loguru import logger


class FeatureEngineer:
    """Generate technical indicators and features for trading models"""
    
    def __init__(self):
        logger.info("FeatureEngineer initialized")
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add comprehensive technical indicators to OHLCV data
        
        Args:
            df: DataFrame with OHLCV columns
        
        Returns:
            DataFrame with added technical indicators
        """
        df = df.copy()
        
        # Moving Averages
        df['SMA_10'] = ta.trend.sma_indicator(df['Close'], window=10)
        df['SMA_20'] = ta.trend.sma_indicator(df['Close'], window=20)
        df['SMA_50'] = ta.trend.sma_indicator(df['Close'], window=50)
        df['SMA_200'] = ta.trend.sma_indicator(df['Close'], window=200)
        
        df['EMA_12'] = ta.trend.ema_indicator(df['Close'], window=12)
        df['EMA_26'] = ta.trend.ema_indicator(df['Close'], window=26)
        
        # MACD
        macd = ta.trend.MACD(df['Close'])
        df['MACD'] = macd.macd()
        df['MACD_signal'] = macd.macd_signal()
        df['MACD_hist'] = macd.macd_diff()
        
        # RSI
        df['RSI_14'] = ta.momentum.rsi(df['Close'], window=14)
        
        # Bollinger Bands
        bollinger = ta.volatility.BollingerBands(df['Close'])
        df['BB_upper'] = bollinger.bollinger_hband()
        df['BB_middle'] = bollinger.bollinger_mavg()
        df['BB_lower'] = bollinger.bollinger_lband()
        df['BB_width'] = bollinger.bollinger_wband()
        
        # ATR (Average True Range)
        df['ATR_14'] = ta.volatility.average_true_range(
            df['High'], df['Low'], df['Close'], window=14
        )
        
        # ADX (Average Directional Index)
        df['ADX_14'] = ta.trend.adx(df['High'], df['Low'], df['Close'], window=14)
        
        # Stochastic Oscillator
        stoch = ta.momentum.StochasticOscillator(
            df['High'], df['Low'], df['Close']
        )
        df['Stoch_K'] = stoch.stoch()
        df['Stoch_D'] = stoch.stoch_signal()
        
        # OBV (On-Balance Volume)
        df['OBV'] = ta.volume.on_balance_volume(df['Close'], df['Volume'])
        
        # VWAP (Volume Weighted Average Price)
        df['VWAP'] = ta.volume.volume_weighted_average_price(
            df['High'], df['Low'], df['Close'], df['Volume']
        )
        
        # Money Flow Index
        df['MFI_14'] = ta.volume.money_flow_index(
            df['High'], df['Low'], df['Close'], df['Volume'], window=14
        )
        
        # Commodity Channel Index
        df['CCI_20'] = ta.trend.cci(df['High'], df['Low'], df['Close'], window=20)
        
        # Williams %R
        df['Williams_R'] = ta.momentum.williams_r(
            df['High'], df['Low'], df['Close'], lbp=14
        )
        
        logger.info(f"Added {len([c for c in df.columns if c not in ['Open', 'High', 'Low', 'Close', 'Volume']])} technical indicators")
        
        return df
    
    def add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add price-based features"""
        df = df.copy()
        
        # Returns
        df['Returns'] = df['Close'].pct_change()
        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # Price changes
        df['Price_Change'] = df['Close'] - df['Open']
        df['Price_Range'] = df['High'] - df['Low']
        df['Upper_Shadow'] = df['High'] - df[['Open', 'Close']].max(axis=1)
        df['Lower_Shadow'] = df[['Open', 'Close']].min(axis=1) - df['Low']
        
        # Volatility
        df['Volatility_20'] = df['Returns'].rolling(window=20).std()
        df['Volatility_50'] = df['Returns'].rolling(window=50).std()
        
        # High-Low ratio
        df['HL_Ratio'] = df['High'] / df['Low']
        
        # Close-Open ratio
        df['CO_Ratio'] = df['Close'] / df['Open']
        
        return df
    
    def add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based features"""
        df = df.copy()
        
        # Volume metrics
        df['Volume_SMA_20'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA_20']
        
        # Volume change
        df['Volume_Change'] = df['Volume'].pct_change()
        
        # Price-Volume trend
        df['PV_Trend'] = df['Returns'] * df['Volume']
        
        return df
    
    def add_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add momentum-based features"""
        df = df.copy()
        
        # Rate of Change
        df['ROC_10'] = ta.momentum.roc(df['Close'], window=10)
        df['ROC_20'] = ta.momentum.roc(df['Close'], window=20)
        
        # Momentum
        df['Momentum_10'] = df['Close'] - df['Close'].shift(10)
        df['Momentum_20'] = df['Close'] - df['Close'].shift(20)
        
        return df
    
    def add_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add trend identification features"""
        df = df.copy()
        
        # Trend signals
        df['SMA_Cross'] = np.where(df['SMA_10'] > df['SMA_20'], 1, -1)
        df['EMA_Cross'] = np.where(df['EMA_12'] > df['EMA_26'], 1, -1)
        
        # Price position relative to moving averages
        df['Price_vs_SMA20'] = (df['Close'] - df['SMA_20']) / df['SMA_20']
        df['Price_vs_SMA50'] = (df['Close'] - df['SMA_50']) / df['SMA_50']
        
        return df
    
    def add_pattern_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add candlestick pattern features"""
        df = df.copy()
        
        # Doji pattern
        body = abs(df['Close'] - df['Open'])
        range_val = df['High'] - df['Low']
        df['Is_Doji'] = (body / range_val < 0.1).astype(int)
        
        # Hammer pattern
        df['Is_Hammer'] = (
            (df['Lower_Shadow'] > 2 * body) & 
            (df['Upper_Shadow'] < body)
        ).astype(int)
        
        # Shooting Star
        df['Is_Shooting_Star'] = (
            (df['Upper_Shadow'] > 2 * body) & 
            (df['Lower_Shadow'] < body)
        ).astype(int)
        
        # Engulfing patterns
        prev_body = abs(df['Close'].shift(1) - df['Open'].shift(1))
        df['Bullish_Engulfing'] = (
            (df['Close'] > df['Open']) &
            (df['Close'].shift(1) < df['Open'].shift(1)) &
            (body > prev_body)
        ).astype(int)
        
        df['Bearish_Engulfing'] = (
            (df['Close'] < df['Open']) &
            (df['Close'].shift(1) > df['Open'].shift(1)) &
            (body > prev_body)
        ).astype(int)
        
        return df
    
    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features"""
        df = df.copy()
        
        # Extract time components
        df['Hour'] = df.index.hour
        df['DayOfWeek'] = df.index.dayofweek
        df['DayOfMonth'] = df.index.day
        df['Month'] = df.index.month
        
        # Cyclical encoding for time features
        df['Hour_sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
        df['Hour_cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
        
        df['DayOfWeek_sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
        df['DayOfWeek_cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7)
        
        df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
        df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
        
        return df
    
    def create_labels(self, df: pd.DataFrame, forward_periods: int = 1) -> pd.DataFrame:
        """
        Create target labels for supervised learning
        
        Args:
            df: DataFrame with price data
            forward_periods: Number of periods to look forward
        
        Returns:
            DataFrame with labels added
        """
        df = df.copy()
        
        # Future returns
        df['Future_Return'] = df['Close'].shift(-forward_periods) / df['Close'] - 1
        
        # Classification labels (Buy=1, Hold=0, Sell=-1)
        threshold_buy = 0.02  # 2% gain
        threshold_sell = -0.02  # 2% loss
        
        df['Signal'] = 0
        df.loc[df['Future_Return'] > threshold_buy, 'Signal'] = 1
        df.loc[df['Future_Return'] < threshold_sell, 'Signal'] = -1
        
        # Binary classification (Up=1, Down=0)
        df['Direction'] = (df['Future_Return'] > 0).astype(int)
        
        return df
    
    def engineer_all_features(
        self,
        df: pd.DataFrame,
        include_labels: bool = True
    ) -> pd.DataFrame:
        """
        Apply all feature engineering steps
        
        Args:
            df: Raw OHLCV DataFrame
            include_labels: Whether to create target labels
        
        Returns:
            DataFrame with all features
        """
        logger.info("Starting comprehensive feature engineering...")
        
        df = self.add_technical_indicators(df)
        df = self.add_price_features(df)
        df = self.add_volume_features(df)
        df = self.add_momentum_features(df)
        df = self.add_trend_features(df)
        df = self.add_pattern_features(df)
        df = self.add_time_features(df)
        
        if include_labels:
            df = self.create_labels(df)
        
        # Drop NaN values
        initial_len = len(df)
        df = df.dropna()
        dropped = initial_len - len(df)
        
        logger.success(f"Feature engineering complete. {len(df.columns)} features created. Dropped {dropped} rows with NaN")
        
        return df
    
    def get_feature_importance_names(self) -> List[str]:
        """Get list of feature names for model training"""
        # Exclude OHLCV and target columns
        exclude = ['Open', 'High', 'Low', 'Close', 'Volume', 
                   'Future_Return', 'Signal', 'Direction']
        
        return [col for col in self.get_all_feature_names() if col not in exclude]
    
    def get_all_feature_names(self) -> List[str]:
        """Get all possible feature names"""
        # This would be populated after running engineer_all_features
        # For now, return common features
        return [
            'SMA_10', 'SMA_20', 'SMA_50', 'SMA_200',
            'EMA_12', 'EMA_26',
            'MACD', 'MACD_signal', 'MACD_hist',
            'RSI_14', 'BB_upper', 'BB_middle', 'BB_lower',
            'ATR_14', 'ADX_14', 'Stoch_K', 'Stoch_D',
            'OBV', 'VWAP', 'MFI_14', 'CCI_20', 'Williams_R',
            'Returns', 'Log_Returns', 'Volatility_20', 'Volatility_50',
            'Volume_Ratio', 'ROC_10', 'ROC_20'
        ]


if __name__ == "__main__":
    # Test feature engineering
    from data_fetcher import CoinbaseDataFetcher
    from datetime import datetime, timedelta
    
    fetcher = CoinbaseDataFetcher()
    end = datetime.utcnow()
    start = end - timedelta(days=90)
    
    df = fetcher.get_historical_candles('BTC-USD', start, end, '3600')
    
    engineer = FeatureEngineer()
    df_features = engineer.engineer_all_features(df)
    
    print(f"Original shape: {df.shape}")
    print(f"Engineered shape: {df_features.shape}")
    print(f"\nFeatures: {df_features.columns.tolist()}")
    print(f"\nSample data:\n{df_features.tail()}")
