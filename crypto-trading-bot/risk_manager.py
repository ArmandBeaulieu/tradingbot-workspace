"""
Risk Manager
Manages risk, position sizing, and trading limits
"""

from datetime import datetime, timedelta
from typing import Dict, List
import pandas as pd
from loguru import logger

from config import Config


class RiskManager:
    """Risk management system"""
    
    def __init__(self):
        """Initialize risk manager"""
        self.trades = []
        self.daily_pnl = {}
        
        logger.info("RiskManager initialized")
    
    def record_trade(self, trade: Dict):
        """
        Record a trade
        
        Args:
            trade: Trade details dictionary
        """
        self.trades.append(trade)
        
        # Update daily PnL
        today = datetime.utcnow().date()
        if today not in self.daily_pnl:
            self.daily_pnl[today] = 0
    
    def calculate_pnl(
        self,
        entry_price: float,
        current_price: float,
        size: float,
        side: str
    ) -> float:
        """
        Calculate PnL for a position
        
        Args:
            entry_price: Entry price
            current_price: Current price
            size: Position size
            side: 'buy' or 'sell'
        
        Returns:
            PnL in USD
        """
        if side == 'buy':
            pnl = (current_price - entry_price) * size
        else:
            pnl = (entry_price - current_price) * size
        
        return pnl
    
    def get_daily_pnl(self) -> float:
        """Get today's total PnL"""
        today = datetime.utcnow().date()
        return self.daily_pnl.get(today, 0)
    
    def check_daily_loss_limit(self, current_pnl: float) -> bool:
        """
        Check if daily loss limit is exceeded
        
        Args:
            current_pnl: Current PnL
        
        Returns:
            True if within limits, False if exceeded
        """
        max_loss = Config.MAX_DAILY_LOSS
        
        if current_pnl < -max_loss:
            logger.error(f"Daily loss limit exceeded: {current_pnl:.2%}")
            return False
        
        return True
    
    def calculate_position_size(
        self,
        capital: float,
        risk_per_trade: float,
        stop_loss_pct: float
    ) -> float:
        """
        Calculate position size based on risk
        
        Args:
            capital: Available capital
            risk_per_trade: Risk percentage per trade
            stop_loss_pct: Stop loss percentage
        
        Returns:
            Position size in USD
        """
        risk_amount = capital * risk_per_trade
        position_size = risk_amount / stop_loss_pct
        
        # Cap at max position size
        max_size = capital * Config.MAX_POSITION_SIZE
        position_size = min(position_size, max_size)
        
        return position_size
    
    def get_trade_statistics(self) -> Dict:
        """Get trading statistics"""
        if not self.trades:
            return {}
        
        df = pd.DataFrame(self.trades)
        
        total_trades = len(df)
        buy_trades = len(df[df['side'] == 'buy'])
        sell_trades = len(df[df['side'] == 'sell'])
        
        stats = {
            'total_trades': total_trades,
            'buy_trades': buy_trades,
            'sell_trades': sell_trades,
            'recent_trades': self.trades[-10:] if len(self.trades) >= 10 else self.trades
        }
        
        return stats
