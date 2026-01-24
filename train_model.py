import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report

# --- CONFIGURATION ---
INPUT_FILE = 'btc_hybrid_features.csv'
BET_SIZE = 1000
TAKE_PROFIT_PCT = 0.05
STOP_LOSS_PCT = 0.02

def train_swing_bot():
    print(f"Loading {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE, index_col=0, parse_dates=True)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    # Split
    split = int(len(df) * 0.8)
    X = df.drop(columns=['target'])
    y = df['target']
    
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    print(f"\n--- UPGRADING BRAIN TO GRADIENT BOOSTING ---")
    print(f"Training on {len(X_train)} hours...")

    # Gradient Boosting is better for "Rare Events" like 5% pumps
    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    
    print(f"\n{'Threshold':<10} | {'Trades':<8} | {'Win Rate':<10} | {'Est. Profit'}")
    print("-" * 65)
    
    # Test slightly lower thresholds since this model is stricter
    for t in [0.55, 0.60, 0.65, 0.70]:
        mask = probs > t
        trades = y_test[mask]
        
        if len(trades) > 0:
            win_rate = trades.mean()
            
            # Profit Calc
            wins = len(trades) * win_rate
            losses = len(trades) * (1 - win_rate)
            profit = (wins * (BET_SIZE * TAKE_PROFIT_PCT)) - (losses * (BET_SIZE * STOP_LOSS_PCT))
            
            print(f"{t:.0%}       | {len(trades):<8} | {win_rate:.2%}     | ${profit:.2f}")
        else:
            print(f"{t:.0%}       | 0        | N/A        | $0.00")

if __name__ == "__main__":
    train_swing_bot()