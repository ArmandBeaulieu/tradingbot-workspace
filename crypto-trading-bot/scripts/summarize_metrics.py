import csv
import json
from statistics import mean

LOG_DIR = 'logs'

# rl_validation_actions.csv
val_path = f'{LOG_DIR}/rl_validation_actions.csv'
actions = []
rewards = []
with open(val_path, 'r', newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for r in reader:
        a = float(r['action'])
        rew = float(r['reward'])
        actions.append(a)
        rewards.append(rew)

# rl_action_stats.csv
stats_path = f'{LOG_DIR}/rl_action_stats.csv'
stats = []
with open(stats_path, 'r', newline='', encoding='utf-8') as f:
    # skip possible code fence lines
    text = f.read().strip()
    text = text.replace('```csv', '').replace('```', '')
    lines = [l for l in text.splitlines() if l.strip()]
    for line in lines:
        if line.startswith('timesteps'):
            continue
        parts = line.split(',')
        try:
            ts = int(parts[0])
            m = float(parts[1])
            s = float(parts[2])
            stats.append((ts,m,s))
        except:
            pass

# deterministic_trades.json
det_path = f'{LOG_DIR}/deterministic_trades.json'
with open(det_path, 'r', encoding='utf-8') as f:
    det = json.load(f)

# backtest_steps.csv (first/last rows)
back_path = f'{LOG_DIR}/backtest_steps.csv'
first_back = None
last_back = None
with open(back_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()
    if len(lines) > 1:
        first_back = lines[1].strip()
        last_back = lines[-1].strip()

# Summaries
print('VALIDATION ROLLOUT')
print('steps:', len(actions))
print('total_reward:', sum(rewards))
print('mean_reward:', mean(rewards) if rewards else 0)
print('mean_action:', mean(actions) if actions else 0)
print('min_action:', min(actions) if actions else 0)
print('max_action:', max(actions) if actions else 0)
print('positive_reward_steps:', sum(1 for r in rewards if r>0))
print('negative_reward_steps:', sum(1 for r in rewards if r<0))

print('\nACTION STATS DURING TRAINING (sampled rows)')
if stats:
    for ts,m,s in stats[-5:]:
        print(f'timesteps={ts}, mean={m:.4f}, std={s:.4f}')
    last_ts, last_m, last_s = stats[-1]
    print(f'FINAL: timesteps={last_ts}, mean={last_m:.4f}, std={last_s:.4f}')
else:
    print('no stats found')

print('\nDETERMINISTIC BACKTEST TRADES')
print('deterministic trades count:', len(det))
if det:
    buys = sum(1 for t in det if t.get('type')=='buy')
    sells = sum(1 for t in det if t.get('type')=='sell')
    total_cost = sum(t.get('cost',0) for t in det)
    print('buys:', buys, 'sells:', sells, 'total_cost:', total_cost)

print('\nBACKTEST SNAPSHOT')
if first_back:
    print('first_step:', first_back)
if last_back:
    print('last_step:', last_back)

# Small suggestion line for next steps
print('\nSUGGESTED_NEXT: full_retrain (200000-500000 timesteps), then deterministic backtest and metrics/plotting')
