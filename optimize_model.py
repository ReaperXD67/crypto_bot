import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# --- CONFIGURATION ---
INPUT_FILE = 'btc_features.csv'

def optimize():
    print(f"Loading {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE, index_col=0, parse_dates=True)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    # Split Data
    split = int(len(df) * 0.8)
    X = df.drop(columns=['target'])
    y = df['target']
    
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    
    print(f"Training Model on {len(X_train)} rows... (Hold tight)")
    model = RandomForestClassifier(n_estimators=100, min_samples_split=50, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Get Probabilities
    probs = model.predict_proba(X_test)[:, 1]
    
    # --- THE OPTIMIZATION LOOP ---
    print("\n--- FINDING THE BEST THRESHOLD ---")
    print(f"{'Threshold':<10} | {'Trades':<8} | {'Win Rate':<10} | {'Verdict'}")
    print("-" * 45)
    
    best_threshold = 0
    best_win_rate = 0
    
    # Check thresholds from 50% to 80%
    for t in range(50, 85, 5):
        threshold = t / 100.0
        
        # Find trades above this threshold
        # We use a mask for speed
        mask = probs > threshold
        trades = y_test[mask]
        
        if len(trades) > 10:  # Ignore if fewer than 10 trades (not statistically significant)
            win_rate = trades.mean()
            
            status = "❌"
            if win_rate > 0.50: status = "✅ PROFIT"
            if win_rate > 0.60: status = "🔥 SUPER"
            
            print(f"{threshold:.2f}       | {len(trades):<8} | {win_rate:.2%}     | {status}")
            
            if win_rate > best_win_rate:
                best_win_rate = win_rate
                best_threshold = threshold
        else:
            print(f"{threshold:.2f}       | {len(trades):<8} | N/A            | Too few trades")

    print("\n-------------------------------------------")
    print(f"RECOMMENDATION: Set your Threshold to {best_threshold:.2f} ({best_threshold*100}%)")
    print(f"EXPECTED WIN RATE: {best_win_rate:.2%}")

if __name__ == "__main__":
    optimize()