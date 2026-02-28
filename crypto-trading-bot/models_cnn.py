"""
CNN Pattern Detection Model
Convolutional Neural Network for detecting price patterns and trends
"""

import numpy as np
import pandas as pd
from typing import Tuple, List
from loguru import logger

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, Flatten, Dense, Dropout, 
    BatchNormalization, GlobalAveragePooling1D
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.preprocessing import StandardScaler
import joblib

from config import Config, ModelPaths


class CNNPatternDetector:
    """CNN model for detecting price patterns"""
    
    def __init__(self, lookback: int = None):
        """
        Initialize CNN pattern detector
        
        Args:
            lookback: Number of time steps for pattern window
        """
        self.lookback = lookback or Config.CNN_LOOKBACK
        self.model = None
        self.scaler = StandardScaler()
        
        logger.info(f"CNNPatternDetector initialized with lookback={self.lookback}")
    
    def build_model(self, input_shape: Tuple[int, int]) -> Sequential:
        """
        Build CNN architecture
        
        Args:
            input_shape: (timesteps, features)
        
        Returns:
            Compiled Keras model
        """
        model = Sequential([
            # First Conv Block
            Conv1D(
                filters=Config.CNN_FILTERS[0],
                kernel_size=Config.CNN_KERNEL_SIZE,
                activation='relu',
                input_shape=input_shape,
                padding='same'
            ),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.2),
            
            # Second Conv Block
            Conv1D(
                filters=Config.CNN_FILTERS[1],
                kernel_size=Config.CNN_KERNEL_SIZE,
                activation='relu',
                padding='same'
            ),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.2),
            
            # Third Conv Block
            Conv1D(
                filters=Config.CNN_FILTERS[2],
                kernel_size=Config.CNN_KERNEL_SIZE,
                activation='relu',
                padding='same'
            ),
            BatchNormalization(),
            GlobalAveragePooling1D(),
            Dropout(0.3),
            
            # Dense Layers
            Dense(64, activation='relu'),
            Dropout(0.3),
            
            Dense(32, activation='relu'),
            Dropout(0.2),
            
            # Output layer for 3-class classification (Sell, Hold, Buy)
            Dense(3, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=[keras.metrics.SparseCategoricalAccuracy(name='accuracy')]
        )
        
        logger.info(f"CNN model built with input shape: {input_shape}")
        model.summary(print_fn=logger.info)
        
        return model
    
    def prepare_data(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = 'Signal'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for CNN training
        
        Args:
            df: DataFrame with features and target
            feature_cols: Feature column names
            target_col: Target column name
        
        Returns:
            X, y arrays
        """
        features = df[feature_cols].values
        features_scaled = self.scaler.fit_transform(features)
        
        # Map signals: -1 -> 0 (Sell), 0 -> 1 (Hold), 1 -> 2 (Buy)
        target = (df[target_col].values + 1).astype(int)
        
        X, y = [], []
        
        for i in range(self.lookback, len(features_scaled)):
            X.append(features_scaled[i - self.lookback:i])
            y.append(target[i])
        
        X = np.array(X)
        y = np.array(y)
        
        logger.info(f"Prepared data: X shape={X.shape}, y shape={y.shape}")
        logger.info(f"Class distribution: {np.bincount(y)}")
        
        return X, y
    
    def train(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = 'Signal',
        validation_split: float = 0.2
    ):
        """
        Train the CNN model
        
        Args:
            df: DataFrame with features and target
            feature_cols: Feature column names
            target_col: Target column name
            validation_split: Validation data fraction
        """
        logger.info("Starting CNN pattern detector training...")
        
        X, y = self.prepare_data(df, feature_cols, target_col)
        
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
                monitor='val_accuracy',
                patience=20,
                restore_best_weights=True,
                mode='max',
                verbose=1
            ),
            ModelCheckpoint(
                ModelPaths.CNN_MODEL,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=7,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Handle class imbalance
        class_weights = self._compute_class_weights(y_train)
        
        # Train
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=Config.LSTM_EPOCHS,  # Reuse config
            batch_size=Config.LSTM_BATCH_SIZE,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        
        # Evaluate
        train_metrics = self.model.evaluate(X_train, y_train, verbose=0)
        val_metrics = self.model.evaluate(X_val, y_val, verbose=0)

        # train_metrics and val_metrics contain [loss, accuracy] (and possibly more)
        logger.success(f"Training complete!")
        try:
            train_loss = train_metrics[0]
            train_acc = train_metrics[1] if len(train_metrics) > 1 else None
            val_loss = val_metrics[0]
            val_acc = val_metrics[1] if len(val_metrics) > 1 else None

            if train_acc is not None:
                logger.info(f"Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
                logger.info(f"Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
            else:
                logger.info(f"Train - Loss: {train_loss:.4f}")
                logger.info(f"Val   - Loss: {val_loss:.4f}")
        except Exception:
            logger.info(f"Train metrics: {train_metrics}")
            logger.info(f"Val metrics: {val_metrics}")
        
        # Save scaler
        scaler_path = ModelPaths.SCALER.replace('.pkl', '_cnn.pkl')
        joblib.dump(self.scaler, scaler_path)
        logger.info(f"Scaler saved to {scaler_path}")
        
        return history
    
    def _compute_class_weights(self, y: np.ndarray) -> dict:
        """Compute class weights for imbalanced data"""
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.unique(y)
        weights = compute_class_weight('balanced', classes=classes, y=y)
        class_weights = dict(zip(classes, weights))
        
        logger.info(f"Class weights: {class_weights}")
        return class_weights
    
    def predict(
        self,
        df: pd.DataFrame,
        feature_cols: List[str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions
        
        Args:
            df: DataFrame with features
            feature_cols: Feature column names
        
        Returns:
            Predicted classes and probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        features = df[feature_cols].values
        features_scaled = self.scaler.transform(features)
        
        X = []
        for i in range(self.lookback, len(features_scaled)):
            X.append(features_scaled[i - self.lookback:i])
        
        if len(X) == 0:
            return np.array([]), np.array([])
        
        X = np.array(X)
        
        # Get probabilities
        probabilities = self.model.predict(X, verbose=0)
        
        # Get class predictions
        predictions = np.argmax(probabilities, axis=1)
        
        # Map back: 0 -> -1 (Sell), 1 -> 0 (Hold), 2 -> 1 (Buy)
        predictions = predictions - 1
        
        return predictions, probabilities
    
    def predict_signal(
        self,
        recent_data: pd.DataFrame,
        feature_cols: List[str],
        confidence_threshold: float = None
    ) -> Tuple[int, float]:
        """
        Predict trading signal with confidence
        
        Args:
            recent_data: Recent data (at least lookback periods)
            feature_cols: Feature column names
            confidence_threshold: Minimum confidence for signal
        
        Returns:
            Signal (-1, 0, 1) and confidence
        """
        threshold = confidence_threshold or Config.PREDICTION_CONFIDENCE_THRESHOLD
        
        if len(recent_data) < self.lookback:
            return 0, 0.0
        
        predictions, probabilities = self.predict(recent_data, feature_cols)
        
        if len(predictions) == 0:
            return 0, 0.0
        
        # Get latest prediction
        latest_signal = predictions[-1]
        latest_probs = probabilities[-1]
        confidence = np.max(latest_probs)
        
        # Only return signal if confidence is high enough
        if confidence < threshold:
            latest_signal = 0  # Hold if not confident
        
        logger.info(f"Signal: {latest_signal}, Confidence: {confidence:.4f}, Probs: {latest_probs}")
        
        return int(latest_signal), float(confidence)
    
    def save(self, path: str = None):
        """Save model to disk"""
        path = path or ModelPaths.CNN_MODEL
        if self.model:
            self.model.save(path)
            logger.success(f"CNN model saved to {path}")
    
    def load(self, path: str = None):
        """Load model from disk"""
        path = path or ModelPaths.CNN_MODEL
        scaler_path = ModelPaths.SCALER.replace('.pkl', '_cnn.pkl')
        
        try:
            self.model = load_model(path)
            self.scaler = joblib.load(scaler_path)
            logger.success(f"CNN model loaded from {path}")
        except Exception as e:
            logger.error(f"Error loading CNN model: {e}")
            raise


class CNNMultiTimeframe:
    """CNN model processing multiple timeframes"""
    
    def __init__(self):
        self.models = {}
        self.timeframes = ['1h', '4h', '1d']
        
        for tf in self.timeframes:
            self.models[tf] = CNNPatternDetector()
    
    def train_all(
        self,
        data_dict: dict,
        feature_cols: List[str]
    ):
        """Train models for all timeframes"""
        for tf, df in data_dict.items():
            if tf in self.models:
                logger.info(f"Training CNN for {tf} timeframe...")
                self.models[tf].train(df, feature_cols)
    
    def predict_combined(
        self,
        data_dict: dict,
        feature_cols: List[str]
    ) -> Tuple[int, float]:
        """
        Get combined signal from multiple timeframes
        
        Weighted voting based on timeframe importance
        """
        weights = {'1h': 0.3, '4h': 0.4, '1d': 0.3}
        
        signals = []
        confidences = []
        
        for tf, df in data_dict.items():
            if tf in self.models and tf in weights:
                signal, confidence = self.models[tf].predict_signal(df, feature_cols)
                signals.append(signal * weights[tf])
                confidences.append(confidence * weights[tf])
        
        # Aggregate
        final_signal = int(np.sign(np.sum(signals)))
        final_confidence = np.mean(confidences)
        
        logger.info(f"Multi-timeframe signal: {final_signal}, confidence: {final_confidence:.4f}")
        
        return final_signal, final_confidence


if __name__ == "__main__":
    # Test CNN model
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
    
    # Train CNN
    cnn = CNNPatternDetector()
    feature_cols = engineer.get_feature_importance_names()[:25]
    
    history = cnn.train(df_features, feature_cols)
    
    # Test prediction
    recent = df_features.tail(100)
    signal, confidence = cnn.predict_signal(recent, feature_cols)
    print(f"Signal: {signal}, Confidence: {confidence:.4f}")
