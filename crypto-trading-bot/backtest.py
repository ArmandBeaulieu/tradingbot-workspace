"""
Backtesting Script
Test trading strategies on historical data
"""

import sys
import pandas as pd
from datetime import datetime, timedelta
from loguru import logger

from data_fetcher import CoinbaseDataFetcher
from feature_engineering import FeatureEngineer
from signal_generator import SignalGenerator
from config import Config


def backtest_strategy(
    product_id: str,
    start_date: datetime,
    end_date: datetime,
    initial_capital: float = 10000
):
    """
    Backtest trading strategy
    
    Args:
        product_id: Trading pair
        start_date: Backtest start date
        end_date: Backtest end date
        initial_capital: Starting capital
    
    Returns:
        Backtest results dictionary
    """
    logger.info(f"Backtesting {product_id} from {start_date.date()} to {end_date.date()}")
    
    # Fetch data
    fetcher = CoinbaseDataFetcher()
    df = fetcher.get_historical_candles(product_id, start_date, end_date, '3600')
    
    if df.empty:
        logger.error("No data available")
        return None
    
    # Initialize
    generator = SignalGenerator()
    generator.load_models()
    
    engineer = FeatureEngineer()
    
    # Backtest loop
    capital = initial_capital
    position = 0
    trades = []
    
    lookback_days = 90
    
    for i in range(lookback_days * 24, len(df)):  # Start after lookback period
        # Get historical window
        historical_df = df.iloc[i - (lookback_days * 24):i]
        
        # Generate signal
        signal = generator.generate_signal(historical_df)
        
        current_price = df.iloc[i]['Close']
        action = signal['action']
        confidence = signal['confidence']
        
        # Execute trades
        if action == 'BUY' and position == 0 and capital > 0:
            # Buy
            position = capital / current_price
            capital = 0
            trades.append({
                'timestamp': df.index[i],
                'action': 'BUY',
                'price': current_price,
                'position': position,
                'confidence': confidence
            })
            logger.info(f"BUY @ ${current_price:.2f}, Confidence: {confidence:.3f}")
        
        elif action == 'SELL' and position > 0:
            # Sell
            capital = position * current_price
            trades.append({
                'timestamp': df.index[i],
                'action': 'SELL',
                'price': current_price,
                'position': position,
                'confidence': confidence,
                'pnl': capital - initial_capital
            })
            logger.info(f"SELL @ ${current_price:.2f}, PnL: ${capital - initial_capital:.2f}")
            position = 0
    
    # Calculate final value
    final_price = df.iloc[-1]['Close']
    final_value = capital + (position * final_price)
    
    # Results
    total_return = ((final_value - initial_capital) / initial_capital) * 100
    num_trades = len(trades)
    
    winning_trades = [t for t in trades if t.get('pnl', 0) > 0]
    losing_trades = [t for t in trades if t.get('pnl', 0) < 0]
    
    win_rate = (len(winning_trades) / (len(winning_trades) + len(losing_trades)) * 100) if (len(winning_trades) + len(losing_trades)) > 0 else 0
    
    results = {
        'product_id': product_id,
        'start_date': start_date,
        'end_date': end_date,
        'initial_capital': initial_capital,
        'final_value': final_value,
        'total_return': total_return,
        'total_profit': final_value - initial_capital,
        'num_trades': num_trades,
        'winning_trades': len(winning_trades),
        'losing_trades': len(losing_trades),
        'win_rate': win_rate,
        'trades': trades
    }
    
    return results


def print_results(results: dict):
    """Print backtest results"""
    logger.info("\n" + "=" * 60)
    logger.info("BACKTEST RESULTS")
    logger.info("=" * 60)
    logger.info(f"Product: {results['product_id']}")
    logger.info(f"Period: {results['start_date'].date()} to {results['end_date'].date()}")
    logger.info(f"Initial Capital: ${results['initial_capital']:,.2f}")
    logger.info(f"Final Value: ${results['final_value']:,.2f}")
    logger.info(f"Total Profit: ${results['total_profit']:,.2f}")
    logger.info(f"Total Return: {results['total_return']:.2f}%")
    logger.info(f"Number of Trades: {results['num_trades']}")
    logger.info(f"Winning Trades: {results['winning_trades']}")
    logger.info(f"Losing Trades: {results['losing_trades']}")
    logger.info(f"Win Rate: {results['win_rate']:.2f}%")
    logger.info("=" * 60)


def main():
    """Main backtest function"""
    # Setup logging
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    
    # Backtest parameters
    product_id = 'BTC-USD'
    end = datetime.utcnow()
    start = end - timedelta(days=180)  # 6 months
    initial_capital = 10000
    
    # Run backtest
    results = backtest_strategy(product_id, start, end, initial_capital)
    
    if results:
        print_results(results)
        
        # Save results
        trades_df = pd.DataFrame(results['trades'])
        trades_df.to_csv('backtest_trades.csv', index=False)
        logger.info("\nTrades saved to backtest_trades.csv")
    else:
        logger.error("Backtest failed")


if __name__ == "__main__":
    main()
