import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
from feature_engineering import FeatureEngineer
from models_rl import RLTradingAgent
from config import ModelPaths

ModelPaths.ensure_directories()
print('Loading data/BTC-USD_1h.csv')
local_path = os.path.join('data','BTC-USD_1h.csv')
df = pd.read_csv(local_path, parse_dates=['timestamp'])
df.set_index('timestamp', inplace=True)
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

fe = FeatureEngineer()
# Use last 1 year for backtest visualization
end = df.index.max()
start = end - pd.Timedelta(days=365)
df_range = df.loc[start:end]
df_features = fe.engineer_all_features(df_range, include_labels=False)

agent = RLTradingAgent(algorithm='PPO')
agent.load()

results = agent.backtest(df_features, deterministic=True)
print('Deterministic backtest results:', results)

# Save trades
import json
os.makedirs('logs', exist_ok=True)
with open('logs/deterministic_trades.json', 'w') as f:
    json.dump(results.get('trades', []), f, indent=2)
print('Saved deterministic trades to logs/deterministic_trades.json')
