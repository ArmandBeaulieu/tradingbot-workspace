"""
Signal Generator - Ensemble of ML Models
Combines LSTM, CNN, and RL predictions for robust trading signals
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
from loguru import logger
from datetime import datetime

from models_lstm import LSTMPricePredictor, LSTMClassifier
from models_cnn import CNNPatternDetector
from models_rl import RLTradingAgent
from feature_engineering import FeatureEngineer
from config import Config


class SignalGenerator:
    """Ensemble signal generator combining multiple ML models"""
    
    def __init__(self):
        """Initialize signal generator with all models"""
        self.lstm_predictor = None
        self.lstm_classifier = None
        self.cnn_detector = None
        self.rl_agent = None
        self.feature_engineer = FeatureEngineer()
        
        logger.info("SignalGenerator initialized")
    
    def load_models(self):
        """Load all trained models"""
        try:
            # LSTM Price Predictor
            self.lstm_predictor = LSTMPricePredictor()
            self.lstm_predictor.load()
            logger.success("LSTM Predictor loaded")
        except Exception as e:
            logger.warning(f"LSTM Predictor not loaded: {e}")
        
        try:
            # LSTM Classifier
            self.lstm_classifier = LSTMClassifier()
            self.lstm_classifier.load()
            logger.success("LSTM Classifier loaded")
        except Exception as e:
            logger.warning(f"LSTM Classifier not loaded: {e}")
        
        try:
            # CNN Pattern Detector
            self.cnn_detector = CNNPatternDetector()
            self.cnn_detector.load()
            logger.success("CNN Pattern Detector loaded")
        except Exception as e:
            logger.warning(f"CNN Pattern Detector not loaded: {e}")
        
        try:
            # RL Agent
            self.rl_agent = RLTradingAgent()
            self.rl_agent.load()
            logger.success("RL Agent loaded")
        except Exception as e:
            logger.warning(f"RL Agent not loaded: {e}")
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Prepare features from raw OHLCV data
        
        Args:
            df: Raw OHLCV DataFrame
        
        Returns:
            Engineered DataFrame and feature column names
        """
        df_features = self.feature_engineer.engineer_all_features(df, include_labels=False)
        feature_cols = self.feature_engineer.get_feature_importance_names()
        
        return df_features, feature_cols
    
    def get_lstm_signal(
        self,
        df: pd.DataFrame,
        feature_cols: List[str]
    ) -> Dict:
        """Get signal from LSTM models"""
        signal_data = {
            'price_prediction': None,
            'direction_signal': 0,
            'confidence': 0.0
        }
        
        if self.lstm_predictor:
            try:
                predictions = self.lstm_predictor.predict(df, feature_cols[:30])
                if len(predictions) > 0:
                    signal_data['price_prediction'] = predictions[-1]
            except Exception as e:
                logger.error(f"LSTM Predictor error: {e}")
        
        if self.lstm_classifier:
            try:
                # Get classification signal
                features = df[feature_cols[:30]].values
                features_scaled = self.lstm_classifier.feature_scaler.transform(features)
                
                X = []
                for i in range(self.lstm_classifier.lookback, len(features_scaled)):
                    X.append(features_scaled[i - self.lstm_classifier.lookback:i])
                
                if len(X) > 0:
                    X = np.array(X)
                    probabilities = self.lstm_classifier.model.predict(X[-1:], verbose=0)
                    signal = np.argmax(probabilities[0]) - 1  # -1, 0, 1
                    confidence = np.max(probabilities[0])
                    
                    signal_data['direction_signal'] = signal
                    signal_data['confidence'] = confidence
            except Exception as e:
                logger.error(f"LSTM Classifier error: {e}")
        
        return signal_data
    
    def get_cnn_signal(
        self,
        df: pd.DataFrame,
        feature_cols: List[str]
    ) -> Dict:
        """Get signal from CNN pattern detector"""
        signal_data = {
            'pattern_signal': 0,
            'confidence': 0.0
        }
        
        if self.cnn_detector:
            try:
                signal, confidence = self.cnn_detector.predict_signal(
                    df, feature_cols[:25]
                )
                signal_data['pattern_signal'] = signal
                signal_data['confidence'] = confidence
            except Exception as e:
                logger.error(f"CNN Detector error: {e}")
        
        return signal_data
    
    def get_rl_signal(self, df: pd.DataFrame) -> Dict:
        """Get signal from RL agent"""
        signal_data = {
            'rl_action': None,
            'rl_signal': 0
        }
        
        if self.rl_agent and self.rl_agent.model:
            try:
                # Create temporary environment to get observation
                env = self.rl_agent.create_environment(df)
                obs = env.reset()
                
                # Get action
                action, _ = self.rl_agent.predict_action(obs)
                
                # Interpret action
                action_type = int(action[0])
                signal = 0
                if action_type == 1:  # Buy
                    signal = 1
                elif action_type == 2:  # Sell
                    signal = -1
                
                signal_data['rl_action'] = action
                signal_data['rl_signal'] = signal
            except Exception as e:
                logger.error(f"RL Agent error: {e}")
        
        return signal_data
    
    def generate_signal(
        self,
        df: pd.DataFrame,
        weights: Dict[str, float] = None
    ) -> Dict:
        """
        Generate ensemble trading signal
        
        Args:
            df: Historical OHLCV data
            weights: Model weights for ensemble
        
        Returns:
            Signal dictionary with recommendation
        """
        # Default weights
        if weights is None:
            weights = {
                'lstm': 0.25,
                'cnn': 0.35,
                'rl': 0.40
            }
        
        # Prepare features
        df_features, feature_cols = self.prepare_features(df)
        
        if len(df_features) < 100:
            logger.warning("Insufficient data for signal generation")
            return {
                'signal': 0,
                'confidence': 0.0,
                'action': 'HOLD',
                'timestamp': datetime.utcnow()
            }
        
        # Get signals from all models
        lstm_data = self.get_lstm_signal(df_features, feature_cols)
        cnn_data = self.get_cnn_signal(df_features, feature_cols)
        rl_data = self.get_rl_signal(df_features)
        
        # Ensemble voting
        signals = []
        confidences = []
        
        if lstm_data['direction_signal'] is not None:
            signals.append(lstm_data['direction_signal'] * weights['lstm'])
            confidences.append(lstm_data['confidence'] * weights['lstm'])
        
        if cnn_data['pattern_signal'] is not None:
            signals.append(cnn_data['pattern_signal'] * weights['cnn'])
            confidences.append(cnn_data['confidence'] * weights['cnn'])
        
        if rl_data['rl_signal'] is not None:
            signals.append(rl_data['rl_signal'] * weights['rl'])
            confidences.append(0.7 * weights['rl'])  # Fixed confidence for RL
        
        # Calculate final signal
        if len(signals) == 0:
            final_signal = 0
            final_confidence = 0.0
        else:
            weighted_signal = np.sum(signals)
            final_signal = int(np.sign(weighted_signal))
            final_confidence = np.mean(confidences)
        
        # Determine action
        action = 'HOLD'
        if final_signal > 0 and final_confidence >= Config.PREDICTION_CONFIDENCE_THRESHOLD:
            action = 'BUY'
        elif final_signal < 0 and final_confidence >= Config.PREDICTION_CONFIDENCE_THRESHOLD:
            action = 'SELL'
        
        result = {
            'signal': final_signal,
            'confidence': final_confidence,
            'action': action,
            'timestamp': datetime.utcnow(),
            'current_price': df.iloc[-1]['Close'] if not df.empty else 0,
            'models': {
                'lstm': lstm_data,
                'cnn': cnn_data,
                'rl': rl_data
            }
        }
        
        logger.info(f"Signal: {action} (signal={final_signal}, confidence={final_confidence:.3f})")
        
        return result
    
    def generate_signals_batch(
        self,
        product_ids: List[str],
        data_dict: Dict[str, pd.DataFrame]
    ) -> Dict[str, Dict]:
        """
        Generate signals for multiple products
        
        Args:
            product_ids: List of trading pairs
            data_dict: Dictionary of product_id -> DataFrame
        
        Returns:
            Dictionary of product_id -> signal
        """
        signals = {}
        
        for product_id in product_ids:
            if product_id in data_dict:
                logger.info(f"Generating signal for {product_id}...")
                signal = self.generate_signal(data_dict[product_id])
                signals[product_id] = signal
            else:
                logger.warning(f"No data for {product_id}")
        
        return signals
    
    def get_technical_analysis(self, df: pd.DataFrame) -> Dict:
        """
        Get technical analysis summary
        
        Args:
            df: OHLCV DataFrame with indicators
        
        Returns:
            Technical analysis summary
        """
        if df.empty or len(df) < 50:
            return {}
        
        latest = df.iloc[-1]
        
        analysis = {
            'rsi': latest.get('RSI_14', 50),
            'macd_signal': 'bullish' if latest.get('MACD', 0) > latest.get('MACD_signal', 0) else 'bearish',
            'trend': 'uptrend' if latest['Close'] > latest.get('SMA_50', latest['Close']) else 'downtrend',
            'volatility': latest.get('Volatility_20', 0),
            'volume_trend': 'high' if latest.get('Volume_Ratio', 1) > 1.5 else 'normal'
        }
        
        return analysis


if __name__ == "__main__":
    # Test signal generator
    from data_fetcher import CoinbaseDataFetcher
    from datetime import timedelta
    
    # Fetch data
    fetcher = CoinbaseDataFetcher()
    end = datetime.utcnow()
    start = end - timedelta(days=90)
    df = fetcher.get_historical_candles('BTC-USD', start, end, '3600')
    
    # Generate signal
    generator = SignalGenerator()
    generator.load_models()
    
    signal = generator.generate_signal(df)
    print(f"\nGenerated Signal: {signal}")
    
    tech_analysis = generator.get_technical_analysis(df)
    print(f"\nTechnical Analysis: {tech_analysis}")
