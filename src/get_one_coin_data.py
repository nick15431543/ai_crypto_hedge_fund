import ccxt
import pandas as pd
import time

def get_coin_ohlcv(coin, timeframe, start, dest):
    exchange = ccxt.binance()
    tf_ms = exchange.parse_timeframe(timeframe) * 1000
    limit = 10000
    since = exchange.parse8601(start)

    all_ohlcv = []
    while True:
        batch = exchange.fetch_ohlcv(coin, timeframe, since, limit)
        if not batch:
            break
        all_ohlcv.extend(batch)
        since = batch[-1][0] + tf_ms
        time.sleep(exchange.rateLimit / 1000)

    cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
    data = pd.DataFrame(all_ohlcv, columns=cols)
    data.to_csv(data.to_csv(dest, index=None))