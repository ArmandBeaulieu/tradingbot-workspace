# Elite Crypto Trading Bot

🤖 **ML-Powered Algorithmic Trading System for Cryptocurrencies**

An elite algorithmic trading bot built with advanced machine learning techniques including LSTM, CNN, and Reinforcement Learning for automated cryptocurrency trading on Coinbase Advanced Exchange.

## 🌟 Features

### Machine Learning Models
- **LSTM Price Predictor**: Deep learning time series forecasting
- **LSTM Classifier**: Direction prediction (Buy/Hold/Sell)
- **CNN Pattern Detector**: Candlestick pattern recognition
- **RL Trading Agent**: Policy-based trading using PPO/A2C/DDPG
- **Ensemble Signals**: Combined predictions from all models

### Trading Modes
- **SPOT Trading**: Traditional buy/sell cryptocurrency trading
- **FUTURES Trading**: Leveraged long/short positions (coming with Coinbase Futures API)

### Risk Management
- Position sizing based on confidence and risk parameters
- Stop-loss and take-profit automation
- Daily loss limits
- Portfolio management

### Technical Features
- 25+ technical indicators (RSI, MACD, Bollinger Bands, etc.)
- Multi-timeframe analysis
- Real-time data fetching from Coinbase
- Paper trading mode for testing
- Comprehensive logging and monitoring

## 📁 Project Structure

```
crypto-trading-bot/
├── main.py                      # Main entry point
├── config.py                    # Configuration management
├── requirements.txt             # Python dependencies
│
├── Data & Features/
│   ├── data_fetcher.py         # Coinbase API integration
│   └── feature_engineering.py  # Technical indicators
│
├── ML Models/
│   ├── models_lstm.py          # LSTM networks
│   ├── models_cnn.py           # CNN networks
│   ├── models_rl.py            # RL agents
│   └── signal_generator.py     # Ensemble predictions
│
├── Trading Bots/
│   ├── spot_trading_bot.py     # Spot trading bot
│   ├── futures_trading_bot.py  # Futures trading bot
│   └── risk_manager.py         # Risk management
│
└── models/                      # Saved ML models (created on first run)
```

## 🚀 Quick Start

### 1. Installation

```bash
cd crypto-trading-bot
pip install -r requirements.txt
```

### 2. Configuration

Copy the example environment file and add your Coinbase API credentials:

```bash
cp .env.example .env
```

Edit `.env`:
```env
COINBASE_API_KEY=your_api_key_here
COINBASE_API_SECRET=your_api_secret_here
TRADING_MODE=paper
```

### 3. Train Models

Train the ML models on historical data:

```bash
python main.py train
```

This will:
- Download 1 year of BTC-USD historical data
- Engineer 50+ features
- Train LSTM, CNN, and RL models
- Save models to `models/` directory

**Training time**: ~30-60 minutes on GPU, 2-3 hours on CPU

### 4. Run Trading Bot

#### Paper Trading (Recommended for Testing)
```bash
# SPOT trading
python main.py spot --mode paper --interval 1

# FUTURES trading
python main.py futures --mode paper --interval 1 --leverage 2
```

#### Live Trading (Real Money - Use with Caution!)
```bash
# Enable live trading in .env
TRADING_MODE=live

# Run with live mode
python main.py spot --mode live --interval 1
```

### 5. Backtest

Test the RL agent on historical data:

```bash
python main.py backtest
```

## 📊 How It Works

### Signal Generation Process

1. **Data Collection**: Fetch OHLCV data from Coinbase
2. **Feature Engineering**: Calculate 50+ technical indicators
3. **ML Predictions**:
   - LSTM predicts future prices
   - CNN detects price patterns
   - RL agent recommends actions
4. **Ensemble Voting**: Combine predictions with weighted voting
5. **Risk Assessment**: Validate against risk parameters
6. **Trade Execution**: Execute trades via Coinbase API

### Trading Logic

```python
# Ensemble weights
LSTM: 25%
CNN:  35%
RL:   40%

# Signal thresholds
Confidence >= 65% → Execute trade
Confidence < 65%  → Hold position

# Risk management
Stop Loss:   2%
Take Profit: 6%
Max Daily Loss: 5%
Max Position Size: 10% of portfolio
```

## ⚙️ Configuration

Edit `config.py` or `.env` for customization:

### Trading Parameters
```python
MAX_POSITION_SIZE = 0.1        # 10% of portfolio per trade
MAX_DAILY_LOSS = 0.05          # 5% max daily loss
STOP_LOSS_PERCENT = 0.02       # 2% stop loss
TAKE_PROFIT_PERCENT = 0.06     # 6% take profit
```

### Model Parameters
```python
LSTM_LOOKBACK = 60             # 60 candles history
LSTM_UNITS = [128, 64, 32]     # Network architecture
CNN_FILTERS = [64, 128, 64]    # CNN filters
RL_ALGORITHM = 'PPO'           # PPO, A2C, or DDPG
```

### Trading Pairs
```python
CRYPTO_PAIRS = [
    'BTC-USD',
    'ETH-USD',
    'SOL-USD',
    # Add more pairs...
]
```

## 📈 Performance Monitoring

Logs are saved to `logs/trading_bot.log` with:
- Trade executions
- Signal generation details
- Model predictions
- Risk alerts
- Performance metrics

Example log output:
```
2026-02-03 10:15:23 | INFO | Signal: BUY (signal=1, confidence=0.724)
2026-02-03 10:15:24 | SUCCESS | [PAPER] BUY 0.0125 BTC-USD @ $45,231.50
2026-02-03 10:15:25 | INFO | Position size for BTC-USD: $565.39
```

## 🛡️ Risk Disclaimer

**⚠️ IMPORTANT**: 
- This bot trades with real money in live mode
- Cryptocurrency trading is highly risky
- Past performance does not guarantee future results
- Start with paper trading mode
- Only risk capital you can afford to lose
- The developers are not responsible for any financial losses

## 🔧 Advanced Usage

### Custom Model Training

```python
from models_lstm import LSTMPricePredictor
from feature_engineering import FeatureEngineer

# Your custom training logic
predictor = LSTMPricePredictor(lookback=100)
predictor.train(your_data, your_features)
predictor.save('custom_model.h5')
```

### Multi-Timeframe Analysis

```python
from signal_generator import SignalGenerator

generator = SignalGenerator()
data_dict = fetcher.fetch_multi_timeframe_data('BTC-USD')
signal = generator.generate_signal(data_dict)
```

## 📚 ML Techniques Used

Based on research from the awesome-deep-trading repository:

1. **LSTM Networks**: Time series prediction with memory cells
2. **CNN**: Pattern recognition in price charts
3. **Reinforcement Learning**: Learning optimal trading policies
4. **Ensemble Methods**: Combining multiple models for robust signals
5. **Technical Analysis**: 25+ indicators as features
6. **Risk Management**: Position sizing and portfolio optimization

## 🤝 Contributing

This project was generated based on ML trading research. To improve it:

1. Add more technical indicators
2. Implement additional ML models (Transformers, GAN, etc.)
3. Enhance risk management strategies
4. Add more exchanges (Binance, Kraken, etc.)
5. Implement portfolio optimization

## 📝 License

MIT License - See LICENSE file

## 🙏 Acknowledgments

- Research papers from awesome-deep-trading repository
- Coinbase Advanced API
- TensorFlow, PyTorch, Stable-Baselines3 communities

## 📞 Support

For issues or questions:
1. Check the logs in `logs/trading_bot.log`
2. Review configuration in `config.py`
3. Test in paper mode first
4. Start with small position sizes

---

**Happy Trading! 🚀📈**

Remember: Trade responsibly and never invest more than you can afford to lose.
