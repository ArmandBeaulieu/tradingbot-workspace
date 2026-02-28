"""
LSTM Price Prediction Model
Deep learning model for cryptocurrency price forecasting using LSTM networks
"""

import numpy as np
import pandas as pd
from typing import Tuple, List
import joblib
from loguru import logger

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler

from config import Config, ModelPaths


class LSTMPricePredictor:
    """LSTM-based price prediction model"""
    
    def __init__(self, lookback: int = None):
        """
        Initialize LSTM predictor
        
        Args:
            lookback: Number of time steps to look back
        """
        self.lookback = lookback or Config.LSTM_LOOKBACK
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        
        logger.info(f"LSTMPricePredictor initialized with lookback={self.lookback}")
    
    def build_model(self, input_shape: Tuple[int, int]) -> Sequential:
        """
        Build LSTM neural network architecture
        
        Args:
            input_shape: (timesteps, features)
        
        Returns:
            Compiled Keras model
        """
        model = Sequential([
            LSTM(
                Config.LSTM_UNITS[0],
                return_sequences=True,
                input_shape=input_shape
            ),
            Dropout(Config.LSTM_DROPOUT),
            BatchNormalization(),
            
            LSTM(Config.LSTM_UNITS[1], return_sequences=True),
            Dropout(Config.LSTM_DROPOUT),
            BatchNormalization(),
            
            LSTM(Config.LSTM_UNITS[2], return_sequences=False),
            Dropout(Config.LSTM_DROPOUT),
            BatchNormalization(),
            
            Dense(32, activation='relu'),
            Dropout(0.1),
            
            Dense(1, activation='linear')  # Price prediction
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        logger.info(f"LSTM model built with input shape: {input_shape}")
        model.summary(print_fn=logger.info)
        
        return model
    
    def prepare_sequences(
        self,
        data: np.ndarray,
        target: np.ndarray = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training
        
        Args:
            data: Feature data (scaled)
            target: Target values (prices)
        
        Returns:
            X, y arrays for training
        """
        X, y = [], []
        
        for i in range(self.lookback, len(data)):
            X.append(data[i - self.lookback:i])
            if target is not None:
                y.append(target[i])
        
        X = np.array(X)
        y = np.array(y) if target is not None else None
        
        logger.info(f"Created sequences: X shape={X.shape}, y shape={y.shape if y is not None else None}")
        
        return X, y
    
    def train(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = 'Close',
        validation_split: float = 0.2
    ):
        """
        Train the LSTM model
        
        Args:
            df: DataFrame with features and target
            feature_cols: List of feature column names
            target_col: Name of target column (price)
            validation_split: Fraction of data for validation
        """
        logger.info("Starting LSTM model training...")
        
        # Extract features and target
        features = df[feature_cols].values
        target = df[target_col].values.reshape(-1, 1)
        
        # Scale data
        features_scaled = self.feature_scaler.fit_transform(features)
        target_scaled = self.scaler.fit_transform(target)
        
        # Create sequences
        X, y = self.prepare_sequences(features_scaled, target_scaled.flatten())
        
        # Split data
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        logger.info(f"Training data: {X_train.shape}, Validation data: {X_val.shape}")
        
        # Build model
        self.model = self.build_model(input_shape=(X_train.shape[1], X_train.shape[2]))
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                ModelPaths.LSTM_MODEL,
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=Config.LSTM_EPOCHS,
            batch_size=Config.LSTM_BATCH_SIZE,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        train_loss, train_mae, train_mape = self.model.evaluate(X_train, y_train, verbose=0)
        val_loss, val_mae, val_mape = self.model.evaluate(X_val, y_val, verbose=0)
        
        logger.success(f"Training complete!")
        logger.info(f"Train - Loss: {train_loss:.6f}, MAE: {train_mae:.6f}, MAPE: {train_mape:.2f}%")
        logger.info(f"Val - Loss: {val_loss:.6f}, MAE: {val_mae:.6f}, MAPE: {val_mape:.2f}%")
        
        # Save scaler
        joblib.dump(self.scaler, ModelPaths.SCALER)
        joblib.dump(self.feature_scaler, ModelPaths.SCALER.replace('.pkl', '_features.pkl'))
        
        return history
    
    def predict(
        self,
        df: pd.DataFrame,
        feature_cols: List[str]
    ) -> np.ndarray:
        """
        Make predictions on new data
        
        Args:
            df: DataFrame with features
            feature_cols: List of feature column names
        
        Returns:
            Predicted prices
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        # Extract and scale features
        features = df[feature_cols].values
        features_scaled = self.feature_scaler.transform(features)
        
        # Create sequences
        X, _ = self.prepare_sequences(features_scaled)
        
        # Predict
        predictions_scaled = self.model.predict(X, verbose=0)
        predictions = self.scaler.inverse_transform(predictions_scaled)
        
        return predictions.flatten()
    
    def predict_next(
        self,
        recent_data: pd.DataFrame,
        feature_cols: List[str],
        steps_ahead: int = 1
    ) -> List[float]:
        """
        Predict next N steps
        
        Args:
            recent_data: Recent historical data (at least lookback periods)
            feature_cols: Feature column names
            steps_ahead: Number of steps to predict
        
        Returns:
            List of predicted prices
        """
        if len(recent_data) < self.lookback:
            raise ValueError(f"Need at least {self.lookback} data points")
        
        predictions = []
        current_data = recent_data.copy()
        
        for _ in range(steps_ahead):
            # Get last lookback periods
            last_sequence = current_data.tail(self.lookback)
            
            # Predict next value
            pred = self.predict(last_sequence, feature_cols)
            if len(pred) > 0:
                next_price = pred[-1]
                predictions.append(next_price)
                
                # For multi-step, we'd need to update features (simplified here)
                # In practice, you'd recalculate features with the new predicted price
        
        logger.info(f"Predicted next {steps_ahead} prices: {predictions}")
        return predictions
    
    def save(self, path: str = None):
        """Save model to disk"""
        path = path or ModelPaths.LSTM_MODEL
        if self.model:
            self.model.save(path)
            logger.success(f"Model saved to {path}")
    
    def load(self, path: str = None):
        """Load model from disk"""
        path = path or ModelPaths.LSTM_MODEL
        try:
            self.model = load_model(path)
            self.scaler = joblib.load(ModelPaths.SCALER)
            self.feature_scaler = joblib.load(ModelPaths.SCALER.replace('.pkl', '_features.pkl'))
            logger.success(f"Model loaded from {path}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise


class LSTMClassifier(LSTMPricePredictor):
    """LSTM model for price direction classification"""
    
    def build_model(self, input_shape: Tuple[int, int]) -> Sequential:
        """Build classification model"""
        model = Sequential([
            LSTM(128, return_sequences=True, input_shape=input_shape),
            Dropout(0.3),
            BatchNormalization(),
            
            LSTM(64, return_sequences=True),
            Dropout(0.3),
            BatchNormalization(),
            
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            
            Dense(16, activation='relu'),
            Dropout(0.2),
            
            Dense(3, activation='softmax')  # Buy, Hold, Sell
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info("LSTM classifier built")
        return model
    
    def train(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = 'Signal',
        validation_split: float = 0.2
    ):
        """Train classification model"""
        logger.info("Training LSTM classifier...")
        
        # Map signals: -1 -> 0 (Sell), 0 -> 1 (Hold), 1 -> 2 (Buy)
        target = df[target_col].values + 1
        
        features = df[feature_cols].values
        features_scaled = self.feature_scaler.fit_transform(features)
        
        X, y = self.prepare_sequences(features_scaled, target)
        
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        self.model = self.build_model(input_shape=(X_train.shape[1], X_train.shape[2]))
        
        callbacks = [
            EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True),
            ModelCheckpoint(ModelPaths.LSTM_MODEL.replace('.h5', '_classifier.h5'),
                          save_best_only=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=Config.LSTM_EPOCHS,
            batch_size=Config.LSTM_BATCH_SIZE,
            callbacks=callbacks,
            verbose=1
        )
        
        train_acc = self.model.evaluate(X_train, y_train, verbose=0)[1]
        val_acc = self.model.evaluate(X_val, y_val, verbose=0)[1]
        
        logger.success(f"Classification training complete! Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
        
        return history


if __name__ == "__main__":
    # Test LSTM model
    from data_fetcher import CoinbaseDataFetcher
    from feature_engineering import FeatureEngineer
    from datetime import datetime, timedelta
    
    ModelPaths.ensure_directories()
    
    # Fetch data
    fetcher = CoinbaseDataFetcher()
    end = datetime.utcnow()
    start = end - timedelta(days=180)
    df = fetcher.get_historical_candles('BTC-USD', start, end, '3600')
    
    # Engineer features
    engineer = FeatureEngineer()
    df_features = engineer.engineer_all_features(df, include_labels=True)
    
    # Train predictor
    predictor = LSTMPricePredictor()
    feature_cols = engineer.get_feature_importance_names()
    
    history = predictor.train(df_features, feature_cols[:30])  # Use first 30 features
    
    # Test prediction
    recent = df_features.tail(100)
    predictions = predictor.predict(recent, feature_cols[:30])
    print(f"Predictions: {predictions[:5]}")
