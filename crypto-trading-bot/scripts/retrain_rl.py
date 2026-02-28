import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
from datetime import datetime, timedelta
from feature_engineering import FeatureEngineer
from models_rl import RLTradingAgent
from config import Config, ModelPaths
import argparse

# Prepare
ModelPaths.ensure_directories()
print('Loading data/BTC-USD_1h.csv')
local_path = os.path.join('data','BTC-USD_1h.csv')
df = pd.read_csv(local_path, parse_dates=['timestamp'])
df.set_index('timestamp', inplace=True)

# normalize column names
col_map = {}
for c in df.columns:
    lc = c.lower()
    if lc == 'open': col_map[c] = 'Open'
    if lc == 'high': col_map[c] = 'High'
    if lc == 'low': col_map[c] = 'Low'
    if lc == 'close': col_map[c] = 'Close'
    if lc == 'volume': col_map[c] = 'Volume'
if col_map:
    df = df.rename(columns=col_map)

# Engineer features
fe = FeatureEngineer()
# Use last 2 years
end = df.index.max()
start = end - timedelta(days=365*2)
df_range = df.loc[start:end]
print(f'Using data from {df_range.index.min()} to {df_range.index.max()} ({len(df_range)} rows)')
df_features = fe.engineer_all_features(df_range, include_labels=False)

# Split 80/20
split_idx = int(len(df_features) * 0.8)
train_df = df_features.iloc[:split_idx]
val_df = df_features.iloc[split_idx:]

print('Train rows:', len(train_df), 'Val rows:', len(val_df))

agent = RLTradingAgent(algorithm='PPO')
parser = argparse.ArgumentParser()
parser.add_argument('--timesteps', type=int, default=200000, help='Total timesteps to train')
parser.add_argument('--ent_coef', type=float, default=0.0005, help='Entropy coefficient for PPO')
args = parser.parse_args()

print(f"Training for {args.timesteps} timesteps with ent_coef={args.ent_coef}")
agent.train(train_df, val_df=val_df, total_timesteps=args.timesteps, ent_coef=args.ent_coef, eval_freq=5000)

# After training, run deterministic backtest on validation data
results = agent.backtest(val_df)
print('Deterministic backtest results:', results)

print('Saved model at', ModelPaths.RL_MODEL)
print('Validation action log: logs/rl_validation_actions.csv')
