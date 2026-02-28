"""
Fetch BTC historical OHLCV via ccxt (CoinbasePro) and save to data/ as CSV.
Usage:
  pip install ccxt
  python scripts/fetch_ccxt_btc.py --days 365 --timeframe 1h
"""
import os
import argparse
from datetime import datetime, timedelta
import pandas as pd

import ccxt


def fetch_btc(days=365, timeframe='1h', limit=1000, outfile=None):
    # Prefer coinbasepro if available, otherwise fall back to coinbase
    exch_cls = getattr(ccxt, 'coinbasepro', None) or getattr(ccxt, 'coinbase', None) or getattr(ccxt, 'binance', None)
    if exch_cls is None:
        raise RuntimeError('No supported exchange class found in ccxt')

    exchange = exch_cls({
        'enableRateLimit': True,
    })

    symbol = 'BTC/USD'
    now = exchange.milliseconds()
    since = now - int(days * 24 * 60 * 60 * 1000)

    all_ohlcv = []
    while True:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        # last timestamp
        last = ohlcv[-1][0]
        if last >= now - 1000:
            break
        since = last + 1

    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=False)

    if outfile:
        os.makedirs(os.path.dirname(outfile), exist_ok=True)
        df.to_csv(outfile, index=False)
        print(f"Saved {len(df)} rows to {outfile}")
    else:
        print(df.head())

    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--days', type=int, default=365)
    parser.add_argument('--timeframe', type=str, default='1h')
    parser.add_argument('--out', type=str, default='data/BTC-USD_1h.csv')
    args = parser.parse_args()

    fetch_btc(days=args.days, timeframe=args.timeframe, outfile=args.out)
