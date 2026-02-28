"""
Spot Trading Bot
Automated cryptocurrency spot trading bot for Coinbase Advanced
"""

import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import pandas as pd
from loguru import logger
from coinbase.rest import RESTClient

from config import Config, SpotConfig
from data_fetcher import CoinbaseDataFetcher
from signal_generator import SignalGenerator
from risk_manager import RiskManager


class SpotTradingBot:
    """Automated spot trading bot"""
    
    def __init__(
        self,
        api_key: str = None,
        api_secret: str = None,
        mode: str = None
    ):
        """
        Initialize spot trading bot
        
        Args:
            api_key: Coinbase API key
            api_secret: Coinbase API secret
            mode: 'paper' or 'live'
        """
        self.api_key = api_key or Config.COINBASE_API_KEY
        self.api_secret = api_secret or Config.COINBASE_API_SECRET
        self.mode = mode or Config.TRADING_MODE
        
        # Initialize components
        self.client = RESTClient(api_key=self.api_key, api_secret=self.api_secret)
        self.data_fetcher = CoinbaseDataFetcher(self.api_key, self.api_secret)
        self.signal_generator = SignalGenerator()
        self.risk_manager = RiskManager()
        
        # State
        self.positions = {}
        self.orders = []
        self.is_running = False
        self.balances = {}
        
        logger.info(f"SpotTradingBot initialized in {self.mode} mode")
    
    def start(self):
        """Start the trading bot"""
        logger.info("Starting Spot Trading Bot...")
        
        # Load ML models
        self.signal_generator.load_models()
        
        # Get initial balances
        self.update_balances()
        
        self.is_running = True
        logger.success("Spot Trading Bot started!")
    
    def stop(self):
        """Stop the trading bot"""
        logger.info("Stopping Spot Trading Bot...")
        self.is_running = False
        
        # Close all positions if needed
        if self.mode == 'live':
            self.close_all_positions()
        
        logger.success("Spot Trading Bot stopped")
    
    def update_balances(self):
        """Update account balances"""
        self.balances = self.data_fetcher.get_account_balance()
        logger.info(f"Balances updated: {self.balances}")
    
    def get_position_size(
        self,
        product_id: str,
        signal_confidence: float
    ) -> float:
        """
        Calculate position size based on risk management
        
        Args:
            product_id: Trading pair
            signal_confidence: Confidence of signal (0-1)
        
        Returns:
            Position size in USD
        """
        # Get available balance
        usd_balance = self.balances.get('USD', 0)
        
        # Base position size
        base_size = usd_balance * Config.MAX_POSITION_SIZE
        
        # Adjust by confidence
        adjusted_size = base_size * signal_confidence
        
        # Check daily loss limit
        daily_pnl = self.risk_manager.get_daily_pnl()
        max_loss = usd_balance * Config.MAX_DAILY_LOSS
        
        if daily_pnl < -max_loss:
            logger.warning("Daily loss limit reached. No new positions.")
            return 0
        
        logger.info(f"Position size for {product_id}: ${adjusted_size:.2f}")
        return adjusted_size
    
    def execute_buy_order(
        self,
        product_id: str,
        size_usd: float,
        current_price: float
    ) -> Optional[Dict]:
        """
        Execute buy order
        
        Args:
            product_id: Trading pair
            size_usd: Size in USD
            current_price: Current market price
        
        Returns:
            Order details or None
        """
        if size_usd < 10:  # Minimum order size
            logger.warning(f"Order size too small: ${size_usd:.2f}")
            return None
        
        # Calculate coin amount
        coin_amount = size_usd / current_price
        
        # Round to appropriate precision
        coin_amount = round(coin_amount, 8)
        
        if self.mode == 'paper':
            # Paper trading
            order = {
                'id': f'paper_{int(time.time())}',
                'product_id': product_id,
                'side': 'buy',
                'size': coin_amount,
                'price': current_price,
                'total': size_usd,
                'status': 'filled',
                'timestamp': datetime.utcnow()
            }
            logger.info(f"[PAPER] BUY {coin_amount} {product_id} @ ${current_price:.2f}")
        else:
            # Live trading
            try:
                order_response = self.client.market_order_buy(
                    product_id=product_id,
                    quote_size=str(size_usd)
                )
                
                order = {
                    'id': order_response.get('order_id'),
                    'product_id': product_id,
                    'side': 'buy',
                    'size': coin_amount,
                    'price': current_price,
                    'total': size_usd,
                    'status': order_response.get('status'),
                    'timestamp': datetime.utcnow()
                }
                logger.success(f"[LIVE] BUY {coin_amount} {product_id} @ ${current_price:.2f}")
            except Exception as e:
                logger.error(f"Error executing buy order: {e}")
                return None
        
        # Update position
        if product_id not in self.positions:
            self.positions[product_id] = {
                'size': 0,
                'avg_price': 0,
                'unrealized_pnl': 0
            }
        
        # Update average price
        current_pos = self.positions[product_id]
        total_size = current_pos['size'] + coin_amount
        total_cost = (current_pos['size'] * current_pos['avg_price']) + size_usd
        
        self.positions[product_id] = {
            'size': total_size,
            'avg_price': total_cost / total_size if total_size > 0 else 0,
            'unrealized_pnl': 0,
            'entry_time': datetime.utcnow()
        }
        
        # Record order
        self.orders.append(order)
        self.risk_manager.record_trade(order)
        
        return order
    
    def execute_sell_order(
        self,
        product_id: str,
        size: float,
        current_price: float
    ) -> Optional[Dict]:
        """
        Execute sell order
        
        Args:
            product_id: Trading pair
            size: Amount to sell
            current_price: Current market price
        
        Returns:
            Order details or None
        """
        if size <= 0:
            logger.warning("Invalid sell size")
            return None
        
        if self.mode == 'paper':
            # Paper trading
            order = {
                'id': f'paper_{int(time.time())}',
                'product_id': product_id,
                'side': 'sell',
                'size': size,
                'price': current_price,
                'total': size * current_price,
                'status': 'filled',
                'timestamp': datetime.utcnow()
            }
            logger.info(f"[PAPER] SELL {size} {product_id} @ ${current_price:.2f}")
        else:
            # Live trading
            try:
                order_response = self.client.market_order_sell(
                    product_id=product_id,
                    base_size=str(size)
                )
                
                order = {
                    'id': order_response.get('order_id'),
                    'product_id': product_id,
                    'side': 'sell',
                    'size': size,
                    'price': current_price,
                    'total': size * current_price,
                    'status': order_response.get('status'),
                    'timestamp': datetime.utcnow()
                }
                logger.success(f"[LIVE] SELL {size} {product_id} @ ${current_price:.2f}")
            except Exception as e:
                logger.error(f"Error executing sell order: {e}")
                return None
        
        # Update position
        if product_id in self.positions:
            pos = self.positions[product_id]
            pnl = (current_price - pos['avg_price']) * size
            
            pos['size'] -= size
            if pos['size'] <= 0:
                del self.positions[product_id]
            
            logger.info(f"Realized PnL: ${pnl:.2f}")
        
        # Record order
        self.orders.append(order)
        self.risk_manager.record_trade(order)
        
        return order
    
    def process_signal(
        self,
        product_id: str,
        signal: Dict
    ):
        """
        Process trading signal and execute trades
        
        Args:
            product_id: Trading pair
            signal: Signal from generator
        """
        action = signal['action']
        confidence = signal['confidence']
        current_price = signal['current_price']
        
        logger.info(f"{product_id}: Action={action}, Confidence={confidence:.3f}, Price=${current_price:.2f}")
        
        if action == 'BUY':
            # Check if we already have a position
            if product_id in self.positions:
                logger.info(f"Already have position in {product_id}")
                return
            
            # Calculate position size
            size_usd = self.get_position_size(product_id, confidence)
            
            if size_usd > 0:
                self.execute_buy_order(product_id, size_usd, current_price)
        
        elif action == 'SELL':
            # Check if we have a position
            if product_id not in self.positions:
                logger.info(f"No position in {product_id} to sell")
                return
            
            # Sell entire position
            position_size = self.positions[product_id]['size']
            self.execute_sell_order(product_id, position_size, current_price)
    
    def check_stop_loss_take_profit(self):
        """Check stop loss and take profit for all positions"""
        for product_id, position in list(self.positions.items()):
            current_price = self.data_fetcher.get_realtime_price(product_id)
            
            if current_price is None:
                continue
            
            entry_price = position['avg_price']
            pnl_pct = (current_price - entry_price) / entry_price
            
            # Stop loss
            if pnl_pct <= -Config.STOP_LOSS_PERCENT:
                logger.warning(f"Stop loss triggered for {product_id}: {pnl_pct:.2%}")
                self.execute_sell_order(product_id, position['size'], current_price)
            
            # Take profit
            elif pnl_pct >= Config.TAKE_PROFIT_PERCENT:
                logger.success(f"Take profit triggered for {product_id}: {pnl_pct:.2%}")
                self.execute_sell_order(product_id, position['size'], current_price)
    
    def close_all_positions(self):
        """Close all open positions"""
        logger.info("Closing all positions...")
        
        for product_id, position in list(self.positions.items()):
            current_price = self.data_fetcher.get_realtime_price(product_id)
            if current_price:
                self.execute_sell_order(product_id, position['size'], current_price)
    
    def run_trading_cycle(self):
        """Execute one trading cycle"""
        logger.info("=" * 60)
        logger.info(f"Trading Cycle - {datetime.utcnow()}")
        
        # Update balances
        self.update_balances()
        
        # Check stop loss / take profit
        self.check_stop_loss_take_profit()
        
        # Get data for all pairs
        data_dict = {}
        for product_id in Config.CRYPTO_PAIRS:
            end = datetime.utcnow()
            start = end - timedelta(days=90)
            df = self.data_fetcher.get_historical_candles(
                product_id, start, end, '3600'
            )
            if not df.empty:
                data_dict[product_id] = df
            time.sleep(0.3)  # Rate limiting
        
        # Generate signals
        signals = self.signal_generator.generate_signals_batch(
            Config.CRYPTO_PAIRS,
            data_dict
        )
        
        # Process signals
        for product_id, signal in signals.items():
            self.process_signal(product_id, signal)
        
        # Print status
        logger.info(f"Positions: {len(self.positions)}")
        logger.info(f"Total Orders: {len(self.orders)}")
        logger.info("=" * 60)
    
    def run(self, interval_hours: int = 1):
        """
        Run trading bot continuously
        
        Args:
            interval_hours: Hours between trading cycles
        """
        self.start()
        
        try:
            while self.is_running:
                self.run_trading_cycle()
                
                # Sleep until next cycle
                logger.info(f"Sleeping for {interval_hours} hour(s)...")
                time.sleep(interval_hours * 3600)
        
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received")
        
        finally:
            self.stop()


if __name__ == "__main__":
    # Run spot trading bot
    bot = SpotTradingBot(mode='paper')
    bot.run(interval_hours=1)
