import ccxt
import pandas as pd
import time
from datetime import datetime, timezone

# --- CONFIGURATION ---
SYMBOL = 'BTC/USDT'
TIMEFRAME = '1m'
EXCHANGE = ccxt.binance() 
# If Binance is blocked in your network/region, try: ccxt.bybit()

def fetch_ohlcv(symbol, timeframe, start_date_str):
    """
    Fetches historical OHLCV data with pagination.
    """
    # Convert start date to timestamp (milliseconds)
    since = EXCHANGE.parse8601(start_date_str)
    
    all_candles = []
    print(f"Fetching {symbol} data starting from {start_date_str}...")

    while True:
        try:
            # Fetch 1000 candles (limit varies by exchange)
            candles = EXCHANGE.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
            
            if not candles:
                break
            
            # Append to list
            all_candles.extend(candles)
            
            # Update 'since' to the last timestamp + 1 minute (to get next batch)
            last_timestamp = candles[-1][0]
            since = last_timestamp + 60000  # 60000ms = 1 minute
            
            # Progress print
            current_date = datetime.fromtimestamp(last_timestamp / 1000, timezone.utc)
            print(f"Fetched up to: {current_date}")
            
            # Stop if we reached the current time
            if last_timestamp >= EXCHANGE.milliseconds() - 60000:
                break
                
            # Sleep to respect rate limits (politeness)
            time.sleep(0.5)
            
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(5) # Wait longer if error occurs

    return all_candles

def save_data(candles):
    """
    Cleans and saves data to CSV.
    """
    df = pd.DataFrame(candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    
    # 1. Convert timestamp to readable UTC date
    df['date'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    
    # 2. Drop duplicates
    df = df.drop_duplicates(subset=['timestamp'])
    
    # 3. Set index
    df.set_index('date', inplace=True)
    
    # 4. Save
    filename = 'btc_1m_data.csv'
    df.to_csv(filename)
    print(f"Success! Saved {len(df)} rows to {filename}")

if __name__ == "__main__":
    # Start date: Year-Month-Day (Fetch last 3 months for training)
    start_date = "2024-10-01T00:00:00Z" 
    
    data = fetch_ohlcv(SYMBOL, TIMEFRAME, start_date)
    save_data(data)