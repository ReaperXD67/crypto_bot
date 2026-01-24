import pandas as pd
import pandas_ta as ta
import numpy as np
from statsforecast import StatsForecast
from statsforecast.models import SeasonalNaive, WindowAverage

# --- CONFIGURATION ---
INPUT_FILE = 'btc_1m_data.csv'
OUTPUT_FILE = 'btc_hybrid_features.csv'
TIMEFRAME = '1h'
PREDICTION_HORIZON = 4
TARGET_PROFIT = 0.015

def resample_data(df):
    print(f"Resampling data to {TIMEFRAME}...")
    logic = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
    df_resampled = df.resample(TIMEFRAME).agg(logic).dropna()
    df_resampled['unique_id'] = 'BTC'
    df_resampled['ds'] = df_resampled.index
    df_resampled['y'] = df_resampled['close']
    return df_resampled

def add_nixtla_fast_forecast(df):
    print("Asking Nixtla for patterns (Fast Mode)...")
    
    # We use SeasonalNaive (Patterns) and WindowAverage (Trends)
    # These are INSTANT compared to ARIMA
    sf = StatsForecast(
        models = [
            SeasonalNaive(season_length=24), # Captures Daily Cycles
            WindowAverage(window_size=12)    # Captures 12h Trend
        ], 
        freq = '1h',
        n_jobs=-1
    )
    
    # Cross Validation (Simulating the past)
    # This will now take seconds, not hours
    cv_df = sf.cross_validation(
        df=df,
        h=4,
        step_size=1,
        n_windows=len(df)-100
    )
    
    cv_df.index = cv_df['ds']
    
    # Calculate predicted returns from these smart baselines
    cv_df['Nixtla_Seasonal_Pred'] = (cv_df['SeasonalNaive'] - cv_df['y']) / cv_df['y']
    cv_df['Nixtla_Trend_Pred'] = (cv_df['WindowAverage'] - cv_df['y']) / cv_df['y']
    
    return cv_df[['Nixtla_Seasonal_Pred', 'Nixtla_Trend_Pred']]

def add_technical_features(df):
    print("Generating Technical features...")
    df['RSI'] = ta.rsi(df['close'], length=14)
    df['ATR'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    df['EMA_50'] = ta.ema(df['close'], length=50)
    df['TREND_SCORE'] = (df['close'] - df['EMA_50']) / df['EMA_50']
    
    # Volatility Squeeze (The Whale Signal)
    bb = ta.bbands(df['close'], length=20, std=2)
    df['BB_WIDTH'] = (bb.iloc[:, 2] - bb.iloc[:, 0]) / bb.iloc[:, 1]
    
    return df

def create_target(df):
    print("Creating Targets...")
    indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=PREDICTION_HORIZON)
    df['future_high'] = df['high'].rolling(window=indexer).max()
    df['required_price'] = df['close'] * (1 + TARGET_PROFIT)
    df['target'] = (df['future_high'] > df['required_price']).astype(int)
    
    df.drop(columns=['future_high', 'required_price', 'unique_id', 'ds', 'y'], inplace=True, errors='ignore')
    df.dropna(inplace=True)
    return df

if __name__ == "__main__":
    print(f"Loading {INPUT_FILE}...")
    try:
        df = pd.read_csv(INPUT_FILE, index_col=0, parse_dates=True)
        df = resample_data(df)
        
        # 1. Nixtla (Fast)
        nixtla_preds = add_nixtla_fast_forecast(df)
        df = df.join(nixtla_preds)
        
        # 2. Tech Indicators
        df = add_technical_features(df)
        
        # 3. Targets
        df = create_target(df)
        
        print(f"\n--- HYBRID DATA READY ---")
        print(df.head())
        df.to_csv(OUTPUT_FILE)
        print(f"Saved to {OUTPUT_FILE}")
        
    except Exception as e:
        print(f"Error: {e}")