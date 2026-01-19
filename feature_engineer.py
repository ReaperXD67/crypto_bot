import pandas as pd
import pandas_ta as ta

# --- CONFIGURATION ---
INPUT_FILE = 'btc_1m_data.csv'
OUTPUT_FILE = 'btc_features.csv'

PREDICTION_HORIZON = 5    # Predict 5 minutes into the future
TARGET_PROFIT = 0.002     # Target: 0.2% profit

def add_features(df):
    """
    Generates technical indicators with robust column handling.
    """
    print("Generating technical features...")
    
    # 1. Trend Indicators
    df['EMA_9'] = ta.ema(df['close'], length=9)
    df['EMA_20'] = ta.ema(df['close'], length=20)
    df['RSI'] = ta.rsi(df['close'], length=14)
    
    # 2. Volatility Indicators
    df['ATR'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    
    # Bollinger Bands (Robust Fix)
    bb = ta.bbands(df['close'], length=20, std=2)
    
    # Find the column names dynamically (Fixes the KeyError)
    # BBANDS returns columns like: BBL_20_2.0, BBM_20_2.0, BBU_20_2.0
    # We search for the one starting with 'BBU' (Upper) and 'BBL' (Lower)
    bbu_col = [col for col in bb.columns if col.startswith('BBU')][0]
    bbl_col = [col for col in bb.columns if col.startswith('BBL')][0]
    
    df['BB_UPPER'] = bb[bbu_col]
    df['BB_LOWER'] = bb[bbl_col]
    
    # 3. Volume Indicators
    df['OBV'] = ta.obv(df['close'], df['volume'])
    
    # 4. Custom Features
    df['dist_to_ema20'] = (df['close'] - df['EMA_20']) / df['EMA_20']
    
    return df

def create_target(df):
    """
    Creates the 'Target' column (1 = Price went up, 0 = Price didn't).
    """
    print("Creating prediction targets...")
    
    indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=PREDICTION_HORIZON)
    df['future_high'] = df['high'].rolling(window=indexer).max()
    
    df['required_price'] = df['close'] * (1 + TARGET_PROFIT)
    df['target'] = (df['future_high'] > df['required_price']).astype(int)
    
    df.drop(columns=['future_high', 'required_price'], inplace=True)
    df.dropna(inplace=True)
    
    return df

if __name__ == "__main__":
    print(f"Loading {INPUT_FILE}...")
    try:
        df = pd.read_csv(INPUT_FILE, index_col=0, parse_dates=True)
    except FileNotFoundError:
        print(f"Error: {INPUT_FILE} not found. Please run data_loader.py first.")
        exit()
    
    # Run the fixed functions
    try:
        df = add_features(df)
        df = create_target(df)
        
        # Stats
        positive_signals = df['target'].sum()
        total_signals = len(df)
        win_rate = positive_signals / total_signals
        
        print(f"\n--- SUCCESS ---")
        print(f"Baseline Win Rate: {win_rate:.2%}")
        print(f"Data Points Ready: {total_signals}")
        
        df.to_csv(OUTPUT_FILE)
        print(f"Saved to {OUTPUT_FILE}")
        
    except Exception as e:
        print(f"\nError: {e}")