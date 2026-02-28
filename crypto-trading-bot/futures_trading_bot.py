"""
Futures Trading Bot
Automated cryptocurrency futures trading bot for Coinbase Advanced
"""

import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import pandas as pd
from loguru import logger
from coinbase.rest import RESTClient

from config import Config, FuturesConfig
from data_fetcher import CoinbaseFuturesDataFetcher
from signal_generator import SignalGenerator
from risk_manager import RiskManager


class FuturesTradingBot:
    """Automated futures trading bot"""
    
    def __init__(
        self,
        api_key: str = None,
        api_secret: str = None,
        mode: str = None,
        leverage: int = None
    ):
        """
        Initialize futures trading bot
        
        Args:
            api_key: Coinbase API key
            api_secret: Coinbase API secret
            mode: 'paper' or 'live'
            leverage: Leverage multiplier
        """
        self.api_key = api_key or Config.COINBASE_API_KEY
        self.api_secret = api_secret or Config.COINBASE_API_SECRET
        self.mode = mode or Config.TRADING_MODE
        self.leverage = leverage or FuturesConfig.DEFAULT_LEVERAGE
        
        # Initialize components
        self.client = RESTClient(api_key=self.api_key, api_secret=self.api_secret)
        self.data_fetcher = CoinbaseFuturesDataFetcher(self.api_key, self.api_secret)
        self.signal_generator = SignalGenerator()
        self.risk_manager = RiskManager()
        
        # State
        self.positions = {}
        self.orders = []
        self.is_running = False
        self.balances = {}
        
        logger.info(f"FuturesTradingBot initialized in {self.mode} mode with {self.leverage}x leverage")
    
    def start(self):
        """Start the trading bot"""
        logger.info("Starting Futures Trading Bot...")
        
        # Load ML models
        self.signal_generator.load_models()
        
        # Get initial balances
        self.update_balances()
        
        # Get existing positions
        self.update_positions()
        
        self.is_running = True
        logger.success("Futures Trading Bot started!")
    
    def stop(self):
        """Stop the trading bot"""
        logger.info("Stopping Futures Trading Bot...")
        self.is_running = False
        
        # Close all positions if needed
        if self.mode == 'live':
            self.close_all_positions()
        
        logger.success("Futures Trading Bot stopped")
    
    def update_balances(self):
        """Update account balances"""
        self.balances = self.data_fetcher.get_account_balance()
        logger.info(f"Balances updated: {self.balances}")
    
    def update_positions(self):
        """Update futures positions"""
        if self.mode == 'live':
            positions = self.data_fetcher.get_futures_positions()
            for pos in positions:
                product_id = pos.get('product_id')
                self.positions[product_id] = {
                    'size': float(pos.get('size', 0)),
                    'side': pos.get('side'),
                    'entry_price': float(pos.get('entry_price', 0)),
                    'leverage': float(pos.get('leverage', 1)),
                    'unrealized_pnl': float(pos.get('unrealized_pnl', 0)),
                    'liquidation_price': float(pos.get('liquidation_price', 0))
                }
    
    def get_position_size(
        self,
        product_id: str,
        signal_confidence: float
    ) -> float:
        """
        Calculate position size for futures
        
        Args:
            product_id: Trading pair
            signal_confidence: Signal confidence
        
        Returns:
            Position size in USD (notional value)
        """
        # Get available margin
        margin_balance = self.balances.get('USD', 0)
        
        # Calculate max position with leverage
        max_position = margin_balance * self.leverage
        
        # Base position size
        base_size = max_position * Config.MAX_POSITION_SIZE
        
        # Adjust by confidence
        adjusted_size = base_size * signal_confidence
        
        # Check daily loss limit
        daily_pnl = self.risk_manager.get_daily_pnl()
        max_loss = margin_balance * Config.MAX_DAILY_LOSS
        
        if daily_pnl < -max_loss:
            logger.warning("Daily loss limit reached. No new positions.")
            return 0
        
        logger.info(f"Position size for {product_id}: ${adjusted_size:.2f} ({self.leverage}x leverage)")
        return adjusted_size
    
    def execute_long_position(
        self,
        product_id: str,
        size_usd: float,
        current_price: float
    ) -> Optional[Dict]:
        """
        Open long position
        
        Args:
            product_id: Trading pair
            size_usd: Notional size in USD
            current_price: Current market price
        
        Returns:
            Position details
        """
        if size_usd < 10:
            logger.warning(f"Position size too small: ${size_usd:.2f}")
            return None
        
        # Calculate contract size
        contract_size = size_usd / current_price
        contract_size = round(contract_size, 8)
        
        if self.mode == 'paper':
            # Paper trading
            position = {
                'id': f'paper_long_{int(time.time())}',
                'product_id': product_id,
                'side': 'long',
                'size': contract_size,
                'entry_price': current_price,
                'leverage': self.leverage,
                'notional': size_usd,
                'margin_used': size_usd / self.leverage,
                'status': 'open',
                'timestamp': datetime.utcnow()
            }
            logger.info(f"[PAPER] LONG {contract_size} {product_id} @ ${current_price:.2f} ({self.leverage}x)")
        else:
            # Live trading
            try:
                # Set leverage
                self.client.set_futures_leverage(
                    product_id=product_id,
                    leverage=self.leverage
                )
                
                # Open long position
                order_response = self.client.futures_market_order_buy(
                    product_id=product_id,
                    size=str(contract_size)
                )
                
                position = {
                    'id': order_response.get('order_id'),
                    'product_id': product_id,
                    'side': 'long',
                    'size': contract_size,
                    'entry_price': current_price,
                    'leverage': self.leverage,
                    'notional': size_usd,
                    'status': order_response.get('status'),
                    'timestamp': datetime.utcnow()
                }
                logger.success(f"[LIVE] LONG {contract_size} {product_id} @ ${current_price:.2f} ({self.leverage}x)")
            except Exception as e:
                logger.error(f"Error opening long position: {e}")
                return None
        
        # Update positions
        self.positions[product_id] = position
        self.orders.append(position)
        self.risk_manager.record_trade(position)
        
        return position
    
    def execute_short_position(
        self,
        product_id: str,
        size_usd: float,
        current_price: float
    ) -> Optional[Dict]:
        """
        Open short position
        
        Args:
            product_id: Trading pair
            size_usd: Notional size in USD
            current_price: Current market price
        
        Returns:
            Position details
        """
        if size_usd < 10:
            logger.warning(f"Position size too small: ${size_usd:.2f}")
            return None
        
        # Calculate contract size
        contract_size = size_usd / current_price
        contract_size = round(contract_size, 8)
        
        if self.mode == 'paper':
            # Paper trading
            position = {
                'id': f'paper_short_{int(time.time())}',
                'product_id': product_id,
                'side': 'short',
                'size': contract_size,
                'entry_price': current_price,
                'leverage': self.leverage,
                'notional': size_usd,
                'margin_used': size_usd / self.leverage,
                'status': 'open',
                'timestamp': datetime.utcnow()
            }
            logger.info(f"[PAPER] SHORT {contract_size} {product_id} @ ${current_price:.2f} ({self.leverage}x)")
        else:
            # Live trading
            try:
                # Set leverage
                self.client.set_futures_leverage(
                    product_id=product_id,
                    leverage=self.leverage
                )
                
                # Open short position
                order_response = self.client.futures_market_order_sell(
                    product_id=product_id,
                    size=str(contract_size)
                )
                
                position = {
                    'id': order_response.get('order_id'),
                    'product_id': product_id,
                    'side': 'short',
                    'size': contract_size,
                    'entry_price': current_price,
                    'leverage': self.leverage,
                    'notional': size_usd,
                    'status': order_response.get('status'),
                    'timestamp': datetime.utcnow()
                }
                logger.success(f"[LIVE] SHORT {contract_size} {product_id} @ ${current_price:.2f} ({self.leverage}x)")
            except Exception as e:
                logger.error(f"Error opening short position: {e}")
                return None
        
        # Update positions
        self.positions[product_id] = position
        self.orders.append(position)
        self.risk_manager.record_trade(position)
        
        return position
    
    def close_position(
        self,
        product_id: str,
        current_price: float
    ) -> Optional[Dict]:
        """
        Close futures position
        
        Args:
            product_id: Trading pair
            current_price: Current market price
        
        Returns:
            Close order details
        """
        if product_id not in self.positions:
            logger.warning(f"No position to close for {product_id}")
            return None
        
        position = self.positions[product_id]
        
        # Calculate PnL
        entry_price = position['entry_price']
        size = position['size']
        side = position['side']
        
        if side == 'long':
            pnl = (current_price - entry_price) * size * self.leverage
        else:  # short
            pnl = (entry_price - current_price) * size * self.leverage
        
        if self.mode == 'paper':
            logger.info(f"[PAPER] CLOSE {side.upper()} {size} {product_id} @ ${current_price:.2f}, PnL: ${pnl:.2f}")
        else:
            try:
                # Close position via opposite order
                if side == 'long':
                    self.client.futures_market_order_sell(
                        product_id=product_id,
                        size=str(size)
                    )
                else:
                    self.client.futures_market_order_buy(
                        product_id=product_id,
                        size=str(size)
                    )
                logger.success(f"[LIVE] CLOSE {side.upper()} {size} {product_id} @ ${current_price:.2f}, PnL: ${pnl:.2f}")
            except Exception as e:
                logger.error(f"Error closing position: {e}")
                return None
        
        # Remove position
        del self.positions[product_id]
        
        return {'pnl': pnl, 'product_id': product_id}
    
    def process_signal(
        self,
        product_id: str,
        signal: Dict
    ):
        """
        Process trading signal
        
        Args:
            product_id: Trading pair
            signal: Signal from generator
        """
        action = signal['action']
        confidence = signal['confidence']
        current_price = signal['current_price']
        
        logger.info(f"{product_id}: Action={action}, Confidence={confidence:.3f}, Price=${current_price:.2f}")
        
        # Check if we have a position
        has_position = product_id in self.positions
        
        if action == 'BUY':
            if has_position and self.positions[product_id]['side'] == 'short':
                # Close short position
                self.close_position(product_id, current_price)
            
            if not has_position:
                # Open long position
                size_usd = self.get_position_size(product_id, confidence)
                if size_usd > 0:
                    self.execute_long_position(product_id, size_usd, current_price)
        
        elif action == 'SELL':
            if has_position and self.positions[product_id]['side'] == 'long':
                # Close long position
                self.close_position(product_id, current_price)
            
            if not has_position:
                # Open short position
                size_usd = self.get_position_size(product_id, confidence)
                if size_usd > 0:
                    self.execute_short_position(product_id, size_usd, current_price)
    
    def check_stop_loss_take_profit(self):
        """Check stop loss and take profit"""
        for product_id, position in list(self.positions.items()):
            current_price = self.data_fetcher.get_realtime_price(product_id)
            
            if current_price is None:
                continue
            
            entry_price = position['entry_price']
            side = position['side']
            
            if side == 'long':
                pnl_pct = (current_price - entry_price) / entry_price
            else:
                pnl_pct = (entry_price - current_price) / entry_price
            
            # Multiply by leverage
            pnl_pct *= self.leverage
            
            # Stop loss
            if pnl_pct <= -Config.STOP_LOSS_PERCENT:
                logger.warning(f"Stop loss triggered for {product_id}: {pnl_pct:.2%}")
                self.close_position(product_id, current_price)
            
            # Take profit
            elif pnl_pct >= Config.TAKE_PROFIT_PERCENT:
                logger.success(f"Take profit triggered for {product_id}: {pnl_pct:.2%}")
                self.close_position(product_id, current_price)
    
    def close_all_positions(self):
        """Close all open positions"""
        logger.info("Closing all futures positions...")
        
        for product_id in list(self.positions.keys()):
            current_price = self.data_fetcher.get_realtime_price(product_id)
            if current_price:
                self.close_position(product_id, current_price)
    
    def run_trading_cycle(self):
        """Execute one trading cycle"""
        logger.info("=" * 60)
        logger.info(f"Futures Trading Cycle - {datetime.utcnow()}")
        
        # Update balances and positions
        self.update_balances()
        self.update_positions()
        
        # Check stop loss / take profit
        self.check_stop_loss_take_profit()
        
        # Get data for all pairs
        data_dict = {}
        for product_id in Config.CRYPTO_PAIRS:
            # Convert spot pairs to futures pairs (e.g., BTC-USD to BTC-PERP)
            futures_pair = product_id.replace('-USD', '-PERP')
            
            end = datetime.utcnow()
            start = end - timedelta(days=90)
            df = self.data_fetcher.get_historical_candles(
                futures_pair, start, end, '3600'
            )
            if not df.empty:
                data_dict[futures_pair] = df
            time.sleep(0.3)
        
        # Generate signals
        signals = self.signal_generator.generate_signals_batch(
            list(data_dict.keys()),
            data_dict
        )
        
        # Process signals
        for product_id, signal in signals.items():
            self.process_signal(product_id, signal)
        
        # Print status
        logger.info(f"Open Positions: {len(self.positions)}")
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
    # Run futures trading bot
    bot = FuturesTradingBot(mode='paper', leverage=2)
    bot.run(interval_hours=1)
