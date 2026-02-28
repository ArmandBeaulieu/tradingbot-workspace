import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
from feature_engineering import FeatureEngineer
from models_rl import RLTradingAgent
from datetime import datetime

# Load data
product_id = 'BTC-USD'
local_path = "data/{}_1h.csv".format(product_id.replace('/','-'))
print('Loading', local_path)
df = pd.read_csv(local_path, parse_dates=['timestamp'])
df.set_index('timestamp', inplace=True)
# Normalize columns to expected OHLCV casing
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

# Engineer features
fe = FeatureEngineer()
df_features = fe.engineer_all_features(df, include_labels=False)

# Load RL agent
agent = RLTradingAgent(algorithm='PPO')
agent.load()  # loads default path

# Create env
env = agent.create_environment(df_features)
obs = env.reset()

rows = []
step = 0
print('Running backtest steps (max 200)')
while step < 200:
    # Use stochastic sampling to reveal policy variance (not deterministic)
    action, _ = agent.predict_action(obs, deterministic=False)
    # action may be an array; flatten
    act = action.tolist() if hasattr(action, 'tolist') else action
    obs, reward, done, info = env.step(action)
    rows.append({
        'step': step,
        'action': act,
        'reward': float(reward),
        'portfolio_value': float(info.get('portfolio_value', 0)),
        'balance': float(env.balance),
        'position': float(env.position)
    })
    step += 1
    if done:
        break

# Save and print first rows
out = 'logs/backtest_steps.csv'
import os
os.makedirs(os.path.dirname(out), exist_ok=True)
import csv
with open(out, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['step','action','reward','portfolio_value','balance','position'])
    writer.writeheader()
    writer.writerows(rows)

print(f'Saved {len(rows)} steps to {out}')
for r in rows[:50]:
    print(r)
