# Deployment Guide - Elite Crypto Trading Bot

## 📋 Table of Contents
1. [System Requirements](#system-requirements)
2. [Initial Setup](#initial-setup)
3. [Coinbase API Setup](#coinbase-api-setup)
4. [Installation Steps](#installation-steps)
5. [Training Models](#training-models)
6. [Running the Bot](#running-the-bot)
7. [Production Deployment](#production-deployment)
8. [Monitoring & Maintenance](#monitoring--maintenance)
9. [Troubleshooting](#troubleshooting)

## 🖥️ System Requirements

### Minimum Requirements
- **OS**: Windows 10/11, Linux, or macOS
- **Python**: 3.8 or higher
- **RAM**: 8GB (16GB recommended for training)
- **Storage**: 5GB free space
- **Internet**: Stable connection for API calls

### Recommended for ML Training
- **GPU**: NVIDIA GPU with CUDA support (10x faster training)
- **RAM**: 16GB+
- **CPU**: Multi-core processor (8+ cores)

## 🚀 Initial Setup

### 1. Clone or Extract the Bot

```bash
cd c:\mftm\crypto-trading-bot
```

### 2. Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note**: If you encounter errors, install packages individually:
```bash
pip install numpy pandas scikit-learn
pip install tensorflow keras
pip install torch
pip install stable-baselines3
pip install coinbase-advanced-py
```

## 🔑 Coinbase API Setup

### Step 1: Create Coinbase Account
1. Go to [Coinbase Advanced](https://www.coinbase.com/advanced-trade)
2. Complete KYC verification

### Step 2: Generate API Keys

#### For SPOT Trading:
1. Navigate to Settings → API
2. Click "New API Key"
3. Permissions needed:
   - ✅ View account details
   - ✅ View trading history
   - ✅ Trade on your behalf
   - ❌ Transfer funds (NOT needed)
4. Save API Key and Secret securely
5. Whitelist IP address (optional but recommended)

#### For FUTURES Trading (when available):
- Same process, but enable futures permissions
- Currently Coinbase futures API may be in beta

### Step 3: Configure Environment Variables

1. Copy the example file:
```bash
copy .env.example .env
```

2. Edit `.env` file:
```env
# Coinbase API - REPLACE WITH YOUR CREDENTIALS
COINBASE_API_KEY=your_actual_api_key_here
COINBASE_API_SECRET=your_actual_api_secret_here

# Trading Mode
TRADING_MODE=paper  # Start with 'paper', change to 'live' later

# Enable/Disable Trading Types
SPOT_ENABLED=true
FUTURES_ENABLED=false  # Set to true when you have futures API

# Risk Management
MAX_POSITION_SIZE=0.05      # Start with 5% per trade
MAX_DAILY_LOSS=0.03         # 3% max daily loss
STOP_LOSS_PERCENT=0.02      # 2% stop loss
TAKE_PROFIT_PERCENT=0.06    # 6% take profit

# Model Configuration
PREDICTION_CONFIDENCE_THRESHOLD=0.70  # 70% confidence required
```

**⚠️ SECURITY WARNING**: 
- Never commit `.env` to version control
- Store API keys securely
- Use read-only API keys initially for testing

## 📦 Installation Steps

### Quick Start with Interactive Menu

```bash
python start.py
```

This will:
- Check your environment
- Guide you through setup
- Provide menu-driven options

### Manual Installation Steps

1. **Install Python packages**:
```bash
pip install -r requirements.txt
```

2. **Create necessary directories**:
```bash
mkdir models
mkdir logs
```

3. **Configure environment**:
```bash
copy .env.example .env
# Edit .env with your API credentials
```

4. **Verify installation**:
```bash
python -c "import tensorflow; import torch; print('Success!')"
```

## 🎓 Training Models

### Option 1: Use Training Script (Recommended)

```bash
python train_models.py
```

This will:
- Download 1 year of BTC-USD data from Coinbase
- Engineer 50+ technical features
- Train all models (LSTM, CNN, RL)
- Save models to `models/` directory

**Training Time Estimates**:
- With GPU: 30-60 minutes
- With CPU: 2-3 hours

### Option 2: Use Main Command

```bash
python main.py train
```

### What Gets Trained

1. **LSTM Price Predictor** (`models/lstm_price_predictor.h5`)
   - Predicts future prices
   - Uses 60-candle lookback window
   - 3-layer architecture

2. **LSTM Classifier** (`models/lstm_price_predictor_classifier.h5`)
   - Classifies signals (Buy/Hold/Sell)
   - Same architecture as predictor

3. **CNN Pattern Detector** (`models/cnn_pattern_detector.h5`)
   - Detects price patterns
   - 3 convolutional layers
   - 50-candle window

4. **RL Trading Agent** (`models/rl_trading_agent.zip`)
   - PPO algorithm
   - Learns optimal trading policy
   - 100k training timesteps

### Verify Training

After training, check:
```bash
# Windows
dir models

# Linux/Mac
ls -lh models/
```

You should see:
- `lstm_price_predictor.h5`
- `lstm_price_predictor_classifier.h5`
- `cnn_pattern_detector.h5`
- `rl_trading_agent.zip`
- `feature_scaler.pkl`
- `feature_scaler_cnn.pkl`
- `feature_scaler_features.pkl`

## 🤖 Running the Bot

### Paper Trading (Recommended First!)

Paper trading simulates real trading without using real money.

#### SPOT Trading:
```bash
python main.py spot --mode paper --interval 1
```

#### FUTURES Trading:
```bash
python main.py futures --mode paper --interval 1 --leverage 2
```

### What Happens

The bot will:
1. Load trained ML models
2. Fetch account balances
3. Download recent market data every hour
4. Generate trading signals
5. Execute simulated trades
6. Monitor positions
7. Check stop-loss/take-profit
8. Log all activities

### Understanding the Output

```
2026-02-03 10:15:23 | INFO | Trading Cycle - 2026-02-03 10:15:23
2026-02-03 10:15:24 | INFO | BTC-USD: Action=BUY, Confidence=0.724, Price=$45,231.50
2026-02-03 10:15:25 | INFO | [PAPER] BUY 0.0125 BTC-USD @ $45,231.50
2026-02-03 10:15:26 | INFO | Positions: 1
```

### Backtesting

Before live trading, backtest your strategy:

```bash
python backtest.py
```

Or:
```bash
python main.py backtest
```

This tests the strategy on 6 months of historical data and shows:
- Total return %
- Number of trades
- Win rate
- Profit/Loss

## 🌐 Production Deployment

### ⚠️ Before Going Live

**Critical Checklist**:
- ✅ Backtested extensively (6+ months)
- ✅ Paper traded for at least 2 weeks
- ✅ Reviewed all logs for errors
- ✅ Understood risk parameters
- ✅ Set appropriate position sizes
- ✅ Have stop-loss configured
- ✅ Limited API permissions
- ✅ Only risk capital you can afford to lose

### Switch to Live Trading

1. **Update .env**:
```env
TRADING_MODE=live
```

2. **Start with Small Capital**:
```env
MAX_POSITION_SIZE=0.02  # Only 2% per trade
```

3. **Run Live Bot**:
```bash
# SPOT
python main.py spot --mode live --interval 1

# FUTURES (more risky!)
python main.py futures --mode live --interval 1 --leverage 2
```

### Running as Background Service

#### Windows (using Task Scheduler):
1. Open Task Scheduler
2. Create Basic Task
3. Set trigger (e.g., "At startup")
4. Set action: `C:\path\to\python.exe C:\mftm\crypto-trading-bot\main.py spot --mode live`

#### Linux (using systemd):

Create `/etc/systemd/system/crypto-bot.service`:
```ini
[Unit]
Description=Crypto Trading Bot
After=network.target

[Service]
Type=simple
User=your-user
WorkingDirectory=/path/to/crypto-trading-bot
ExecStart=/path/to/python main.py spot --mode live --interval 1
Restart=always

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl enable crypto-bot
sudo systemctl start crypto-bot
sudo systemctl status crypto-bot
```

#### Using Docker (Advanced):

Create `Dockerfile`:
```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["python", "main.py", "spot", "--mode", "live", "--interval", "1"]
```

Build and run:
```bash
docker build -t crypto-bot .
docker run -d --name crypto-bot --restart unless-stopped crypto-bot
```

## 📊 Monitoring & Maintenance

### Log Monitoring

Logs are saved to `logs/trading_bot.log`:

```bash
# View live logs
tail -f logs/trading_bot.log

# Windows
Get-Content logs\trading_bot.log -Wait
```

### Key Metrics to Monitor

1. **Daily PnL**: Track profit/loss
2. **Win Rate**: Percentage of profitable trades
3. **Number of Trades**: Ensure not overtrading
4. **Model Confidence**: Check signal quality
5. **API Errors**: Monitor connection issues

### Regular Maintenance

**Weekly**:
- Review trading performance
- Check logs for errors
- Verify account balances
- Monitor position sizes

**Monthly**:
- Retrain models with new data
- Adjust risk parameters if needed
- Review and optimize strategy
- Backup trading logs

### Retraining Models

```bash
# Retrain all models
python train_models.py

# Or update specific models
python -c "from train_models import *; train_lstm()"
```

**When to Retrain**:
- Monthly (recommended)
- After market regime changes
- When performance degrades
- After adding new features

## 🔧 Troubleshooting

### Common Issues

#### 1. API Connection Errors

**Error**: `ConnectionError: Failed to connect to Coinbase`

**Solutions**:
- Check internet connection
- Verify API keys in `.env`
- Check Coinbase API status
- Whitelist your IP address

#### 2. Import Errors

**Error**: `ModuleNotFoundError: No module named 'tensorflow'`

**Solutions**:
```bash
pip install tensorflow
# or
pip install -r requirements.txt
```

#### 3. Model Loading Errors

**Error**: `Model file not found`

**Solutions**:
- Run `python train_models.py` first
- Check `models/` directory exists
- Verify model files are present

#### 4. Insufficient Data

**Error**: `Insufficient data for signal generation`

**Solutions**:
- Wait for more historical data
- Lower the lookback period in `config.py`
- Check data fetching is working

#### 5. Out of Memory (Training)

**Error**: `MemoryError` or `ResourceExhausted`

**Solutions**:
- Reduce batch size in `config.py`
- Use fewer features
- Close other applications
- Reduce LSTM units
- Train on a machine with more RAM

#### 6. Paper Trading Shows No Balance

**Solution**: Paper trading uses simulated balances from `Config.INITIAL_CAPITAL`

### Debug Mode

Enable detailed logging:

```python
# In config.py
LOG_LEVEL = 'DEBUG'
```

### Getting Help

1. Check logs: `logs/trading_bot.log`
2. Review configuration: `config.py`
3. Test components individually
4. Verify API credentials

## 📈 Performance Optimization

### For Faster Training

1. **Use GPU**:
```bash
pip install tensorflow-gpu
```

2. **Reduce Training Data**:
```python
# In config.py
HISTORICAL_DAYS = 180  # Instead of 365
```

3. **Fewer Epochs**:
```python
LSTM_EPOCHS = 50  # Instead of 100
```

### For Better Trading Results

1. **Increase Confidence Threshold**:
```env
PREDICTION_CONFIDENCE_THRESHOLD=0.75
```

2. **Tighter Stop Loss**:
```env
STOP_LOSS_PERCENT=0.015  # 1.5%
```

3. **Smaller Position Sizes**:
```env
MAX_POSITION_SIZE=0.05  # 5%
```

4. **Trade Fewer Pairs**:
```python
# In config.py
CRYPTO_PAIRS = ['BTC-USD', 'ETH-USD']  # Focus on major pairs
```

## 🔐 Security Best Practices

1. **API Keys**:
   - Use separate API keys for different bots
   - Limit permissions to what's needed
   - Rotate keys periodically
   - Never share or commit keys

2. **Environment**:
   - Run on dedicated machine/VPS
   - Use firewall rules
   - Keep system updated
   - Monitor for unauthorized access

3. **Risk Management**:
   - Start with small capital
   - Use stop-losses always
   - Don't trade more than you can lose
   - Monitor daily

---

## 🎯 Next Steps

1. ✅ Complete setup following this guide
2. ✅ Train models with `python train_models.py`
3. ✅ Run backtest with `python backtest.py`
4. ✅ Paper trade for 1-2 weeks
5. ✅ Analyze results and optimize
6. ✅ Start live with minimal capital
7. ✅ Monitor and adjust

**Good luck and trade responsibly! 🚀**
