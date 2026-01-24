# main_bot.py
import ccxt
import pandas as pd
import pandas_ta as ta
import numpy as np
import joblib
from statsforecast import StatsForecast
from statsforecast.models import SeasonalNaive, WindowAverage
from risk_manager import RiskManager

# --- CONFIGURATION ---
SYMBOL = 'BTC/USDT'
TIMEFRAME = '1h'
MODEL_FILE = 'btc_production_model.pkl'
THRESHOLD = 0.55         # The "Winning" Confidence Level
CLIENT_BALANCE = 1000    # Simulated Wallet Size

def fetch_live_data():
    """
    Fetches the latest 200 hours of data from Binance.
    """
    print(f"Fetching live market data for {SYMBOL}...")
    exchange = ccxt.binance()
    # Fetch 200 candles to ensure indicators have enough history
    candles = exchange.fetch_ohlcv(SYMBOL, TIMEFRAME, limit=200)
    df = pd.DataFrame(candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    return df

def generate_hybrid_features(df):
    """
    Generates the EXACT features used in training (Technical + Nixtla).
    """
    print("Generating AI features...")
    
    # 1. Technical Indicators
    df['RSI'] = ta.rsi(df['close'], length=14)
    df['ATR'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    df['EMA_50'] = ta.ema(df['close'], length=50)
    df['TREND_SCORE'] = (df['close'] - df['EMA_50']) / df['EMA_50']
    
    bb = ta.bbands(df['close'], length=20, std=2)
    df['BB_WIDTH'] = (bb.iloc[:, 2] - bb.iloc[:, 0]) / bb.iloc[:, 1]

    # 2. Nixtla Fast Forecast (The "Smart" Features)
    # We must format data for Nixtla
    nixtla_df = df.reset_index()[['timestamp', 'close']].rename(
        columns={'timestamp': 'ds', 'close': 'y'}
    )
    nixtla_df['unique_id'] = 'BTC'
    
    # Define the models (Must match training)
    models = [
        SeasonalNaive(season_length=24), 
        WindowAverage(window_size=12)
    ]
    
    sf = StatsForecast(models=models, freq='1h', n_jobs=-1)
    
    # Fit on history and predict the NEXT 4 hours
    sf.fit(nixtla_df)
    forecast = sf.predict(h=4)
    
    # We only need the very first prediction (the next hour) to calculate implied return
    next_price_seasonal = forecast['SeasonalNaive'].iloc[0]
    next_price_trend = forecast['WindowAverage'].iloc[0]
    current_price = df['close'].iloc[-1]
    
    # Calculate the "Predicted Return" features
    df['Nixtla_Seasonal_Pred'] = (next_price_seasonal - current_price) / current_price
    df['Nixtla_Trend_Pred'] = (next_price_trend - current_price) / current_price
    
    # Clean up NaNs
    df.dropna(inplace=True)
    
    # Return only the latest row (The Live Candle)
    return df.iloc[[-1]]

def run_bot():
    print("--- 🤖 CRYPTO HYBRID BOT INITIATED ---")
    
    # 1. Load the Brain
    try:
        model = joblib.load(MODEL_FILE)
        print("✅ Brain Loaded: btc_production_model.pkl")
    except FileNotFoundError:
        print("❌ Error: Model file not found. Run save_model.py first!")
        return

    # 2. Get Data & Features
    raw_data = fetch_live_data()
    live_features = generate_hybrid_features(raw_data)
    
    current_price = live_features['close'].values[0]
    timestamp = live_features.index[0]
    
    # 3. Predict
    # IMPORTANT: We strip the 'close', 'open', etc. and keep only the feature columns
    # The model expects specific columns. We rely on the fact that our 
    # generate_hybrid_features creates the same columns as training.
    # We drop non-feature columns if they exist, or just select features if we know names.
    # For safety in this demo, we assume the dataframe has extra columns and the model ignores them
    # OR we just pass it. (RandomForest is usually robust, but cleaner to pass X only).
    
    # Simple fix: Drop OHLCV columns to leave only features
    features_only = live_features.drop(columns=['open', 'high', 'low', 'close', 'volume'], errors='ignore')
    
    confidence = model.predict_proba(features_only)[:, 1][0]
    
    print(f"\n📊 MARKET ANALYSIS [{timestamp}]")
    print(f"Price:      ${current_price:,.2f}")
    print(f"Confidence: {confidence:.2%} (Threshold: {THRESHOLD:.0%})")
    
    # 4. Decision Logic
    if confidence >= THRESHOLD:
        print("\n🚀 SIGNAL: BUY DETECTED")
        
        # Calculate Position Size
        rm = RiskManager(account_balance=CLIENT_BALANCE)
        plan = rm.calculate_position_size()
        
        print(f"--- EXECUTION PLAN ---")
        print(f"Risk Amount:   ${plan['risk_amount']:.2f}")
        print(f"Position Size: ${plan['position_size']:.2f}")
        print(f"Target:        ${current_price * 1.015:.2f} (+1.5%)")
        print(f"Stop Loss:     ${current_price * 0.9925:.2f} (-0.75%)")
        
    else:
        print("\n💤 SIGNAL: HOLD/WAIT")
        print("Market conditions do not meet high-probability criteria.")

if __name__ == "__main__":
    run_bot()