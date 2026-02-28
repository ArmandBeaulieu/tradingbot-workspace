import inspect
from coinbase.rest import market_data
print('market_data file:', market_data.__file__)
print('\n--- source for get_candles ---\n')
print(inspect.getsource(market_data.get_candles))
print('\n--- source for get_public_candles ---\n')
print(inspect.getsource(market_data.get_public_candles))
