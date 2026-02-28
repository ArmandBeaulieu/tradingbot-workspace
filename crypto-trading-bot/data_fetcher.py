"""
Coinbase Data Fetcher Module
Handles all interactions with Coinbase Advanced API for data retrieval
"""

import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import pandas as pd
import numpy as np
from loguru import logger
from coinbase.rest import RESTClient

from config import Config


class CoinbaseDataFetcher:
    """Fetch market data from Coinbase Advanced API"""
    
    def __init__(self, api_key: str = None, api_secret: str = None):
        """Initialize Coinbase client"""
        self.api_key = api_key or Config.COINBASE_API_KEY
        self.api_secret = api_secret or Config.COINBASE_API_SECRET
        
        self.client = RESTClient(
            api_key=self.api_key,
            api_secret=self.api_secret
        )
        
        logger.info("CoinbaseDataFetcher initialized")
    
    def get_historical_candles(
        self,
        product_id: str,
        start: datetime,
        end: datetime,
        granularity: int = 3600
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV candle data
        
        Args:
            product_id: Trading pair (e.g., 'BTC-USD')
            start: Start datetime
            end: End datetime
            granularity: Candle size in seconds (60, 300, 900, 3600, 21600, 86400)
        
        Returns:
            DataFrame with OHLCV data
        """
        try:
            logger.info(f"Fetching candles for {product_id} from {start} to {end}")
            
            # Accept either numeric seconds or common timeframe labels.
            # Coinbase Advanced expects timeframe tokens like '1m','5m','15m','1h','4h','1d'.
            sec_to_label = {
                60: '1m',
                300: '5m',
                900: '15m',
                3600: '1h',
                14400: '4h',
                86400: '1d'
            }

            if isinstance(granularity, int):
                gran_param = sec_to_label.get(granularity, str(granularity))
            else:
                # try cast to int first, otherwise assume label string
                try:
                    gint = int(granularity)
                    gran_param = sec_to_label.get(gint, str(granularity))
                except Exception:
                    gran_param = str(granularity)

            # Try public candles endpoint (works for historical public market data)
            try:
                candles = self.client.get_public_candles(
                    product_id=product_id,
                    start=int(start.timestamp()),
                    end=int(end.timestamp()),
                    granularity=gran_param
                )
            except Exception:
                # Fallback to authenticated candles endpoint
                candles = self.client.get_candles(
                    product_id=product_id,
                    start=int(start.timestamp()),
                    end=int(end.timestamp()),
                    granularity=gran_param
                )
            
            # Convert to DataFrame
            df = pd.DataFrame(candles['candles'])
            
            if df.empty:
                logger.warning(f"No candle data received for {product_id}")
                return pd.DataFrame()
            
            # Convert timestamp to datetime
            df['timestamp'] = pd.to_datetime(df['start'], unit='s')
            df = df.rename(columns={
                'open': 'Open',
                'high': 'High',
                'low': 'Low',
                'close': 'Close',
                'volume': 'Volume'
            })
            
            # Convert to numeric
            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            df = df.sort_values('timestamp').reset_index(drop=True)
            df.set_index('timestamp', inplace=True)
            
            logger.success(f"Fetched {len(df)} candles for {product_id}")
            return df[['Open', 'High', 'Low', 'Close', 'Volume']]
            
        except Exception as e:
            logger.error(f"Error fetching candles for {product_id}: {e}")
            return pd.DataFrame()
    
    def get_realtime_price(self, product_id: str) -> Optional[float]:
        """Get current market price"""
        try:
            ticker = self.client.get_product(product_id=product_id)
            price = float(ticker['price'])
            logger.debug(f"{product_id} current price: ${price:,.2f}")
            return price
        except Exception as e:
            logger.error(f"Error fetching price for {product_id}: {e}")
            return None
    
    def get_order_book(self, product_id: str, level: int = 2) -> Dict:
        """
        Get order book data
        
        Args:
            product_id: Trading pair
            level: 1 (best bid/ask), 2 (top 50), 3 (full)
        """
        try:
            book = self.client.get_product_book(
                product_id=product_id,
                level=level
            )
            return book
        except Exception as e:
            logger.error(f"Error fetching order book for {product_id}: {e}")
            return {}
    
    def get_24h_stats(self, product_id: str) -> Dict:
        """Get 24-hour statistics"""
        try:
            stats = self.client.get_product_stats(product_id=product_id)
            return {
                'open': float(stats.get('open', 0)),
                'high': float(stats.get('high', 0)),
                'low': float(stats.get('low', 0)),
                'volume': float(stats.get('volume', 0)),
                'volume_30day': float(stats.get('volume_30day', 0))
            }
        except Exception as e:
            logger.error(f"Error fetching 24h stats for {product_id}: {e}")
            return {}
    
    def get_all_products(self) -> List[Dict]:
        """Get all available trading products"""
        try:
            products = self.client.get_products()
            return products.get('products', [])
        except Exception as e:
            logger.error(f"Error fetching products: {e}")
            return []
    
    def fetch_multi_timeframe_data(
        self,
        product_id: str,
        days_back: int = 365
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch data across multiple timeframes
        
        Returns:
            Dictionary with timeframe keys and DataFrame values
        """
        end = datetime.utcnow()
        start = end - timedelta(days=days_back)
        
        # Use integer granularities (seconds)
        timeframes = {
            '1h': 3600,
            '4h': 14400,
            '1d': 86400
        }
        
        data = {}
        for tf_name, granularity in timeframes.items():
            df = self.get_historical_candles(
                product_id=product_id,
                start=start,
                end=end,
                granularity=granularity
            )
            if not df.empty:
                data[tf_name] = df
                logger.info(f"Fetched {len(df)} candles for {product_id} @ {tf_name}")
            time.sleep(0.5)  # Rate limiting
        
        return data
    
    def get_account_balance(self) -> Dict[str, float]:
        """Get account balances"""
        try:
            accounts = self.client.get_accounts()
            balances = {}
            
            for account in accounts.get('accounts', []):
                currency = account.get('currency')
                available = float(account.get('available_balance', {}).get('value', 0))
                
                if available > 0:
                    balances[currency] = available
            
            logger.info(f"Account balances: {balances}")
            return balances
            
        except Exception as e:
            logger.error(f"Error fetching account balance: {e}")
            return {}
    
    def validate_trading_pair(self, product_id: str) -> bool:
        """Validate if trading pair exists and is tradable"""
        try:
            product = self.client.get_product(product_id=product_id)
            
            is_trading = product.get('trading_disabled') == False
            is_active = product.get('status') == 'online'
            
            if is_trading and is_active:
                logger.success(f"{product_id} is valid and tradable")
                return True
            else:
                logger.warning(f"{product_id} is not tradable")
                return False
                
        except Exception as e:
            logger.error(f"Error validating {product_id}: {e}")
            return False


class CoinbaseFuturesDataFetcher(CoinbaseDataFetcher):
    """Extended fetcher for Coinbase Futures data"""
    
    def __init__(self, api_key: str = None, api_secret: str = None):
        super().__init__(api_key, api_secret)
        logger.info("CoinbaseFuturesDataFetcher initialized")
    
    def get_futures_positions(self) -> List[Dict]:
        """Get current futures positions"""
        try:
            # Note: Coinbase Advanced API endpoint for futures
            positions = self.client.get_futures_positions()
            return positions.get('positions', [])
        except Exception as e:
            logger.error(f"Error fetching futures positions: {e}")
            return []
    
    def get_funding_rate(self, product_id: str) -> Optional[float]:
        """Get current funding rate for perpetual futures"""
        try:
            # Fetch funding rate info
            funding = self.client.get_perpetual_funding_rate(product_id=product_id)
            rate = float(funding.get('rate', 0))
            logger.info(f"{product_id} funding rate: {rate:.6f}")
            return rate
        except Exception as e:
            logger.error(f"Error fetching funding rate for {product_id}: {e}")
            return None
    
    def get_leverage_info(self, product_id: str) -> Dict:
        """Get leverage information for product"""
        try:
            product = self.client.get_product(product_id=product_id)
            return {
                'max_leverage': product.get('max_leverage', 1),
                'margin_type': product.get('margin_type', 'cross')
            }
        except Exception as e:
            logger.error(f"Error fetching leverage info: {e}")
            return {'max_leverage': 1, 'margin_type': 'cross'}


if __name__ == "__main__":
    # Test the data fetcher
    fetcher = CoinbaseDataFetcher()
    
    # Test fetching BTC data
    end = datetime.utcnow()
    start = end - timedelta(days=7)
    
    df = fetcher.get_historical_candles(
        product_id='BTC-USD',
        start=start,
        end=end,
        granularity=3600
    )
    
    print(f"Fetched {len(df)} candles")
    print(df.head())
    print(df.tail())
